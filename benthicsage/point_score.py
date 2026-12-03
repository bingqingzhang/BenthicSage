# Copyright 2026 The BenthicSage Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Point-labelling scores: CATAMI path answers per point against the reference labels.

A point request's answer must contain a JSON object mapping point numbers to CATAMI paths, such as
{"1": "Biota > Sponges > Crusts > Encrusting"}; "unknown" abstains and a "CATAMI >" prefix is optional. Each point
is projected onto the major and the fine evaluation level; a missing, unparseable or invalid answer is a miss.
``site_tables`` and ``table_metrics`` give the same metrics on per-site count tables, for site resampling.
"""

import json
import re
from collections import Counter, defaultdict

import numpy as np

from benthicsage.labels import normalize, project, split_chain


ERROR = "__error__"  # any answer that does not project onto a class of the evaluation level
FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
STATUSES = ("ok", "abstain", "invalid", "contradictory", "missing", "unparseable")
ERROR_TYPES = ("correct", "too_coarse", "within_major", "cross_major", "invalid")
MIN_REPEAT_POINTS = 5
MIN_COVER_POINTS = 50  # a site enters the group-proportion error only with at least this many scorable points


def parse_output(text):
    """The JSON object in a model answer (fenced or surrounded by prose) and keys given conflicting values."""
    if not isinstance(text, str):
        return None, set()
    fenced = FENCE.search(text)
    body = fenced.group(1) if fenced else text
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end < start:
        return None, set()
    conflicts = set()

    def keep_pairs(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj and obj[key] != value:
                conflicts.add(key)
            obj[key] = value
        return obj

    try:
        obj = json.loads(body[start : end + 1], object_pairs_hook=keep_pairs)
    except json.JSONDecodeError:
        return None, set()
    return (obj, conflicts) if isinstance(obj, dict) else (None, set())


def read_answer(taxonomy, value):
    """(status, code) for one answer: only case and whitespace are normalised, there is no alias table."""
    if not isinstance(value, str):
        return "invalid", None
    if normalize(value) == "unknown":
        return "abstain", None
    names = split_chain(value)
    if names and normalize(names[0]) == "catami":
        names = names[1:]
    node = taxonomy.by_key.get(("catami", *map(normalize, names)))
    return ("ok", node["code"]) if node else ("invalid", None)


def point_records(taxonomy, manifest, predictions):
    """One record per manifest point with the parsed prediction, plus image-level format counts."""
    records, extra_keys, unparseable = [], 0, 0
    for image in manifest:
        row = predictions.get(image["image_id"])
        obj, conflicts = parse_output(row.get("output")) if row else (None, set())
        if row and obj is None:
            unparseable += 1
        if obj is not None:
            extra_keys += len(set(obj) - {str(p["n"]) for p in image["points"]})
        for point in image["points"]:
            key = str(point["n"])
            if row is None:
                status, code = "missing", None
            elif obj is None:
                status, code = "unparseable", None
            elif key in conflicts:
                status, code = "contradictory", None
            elif key not in obj:
                status, code = "missing", None
            else:
                status, code = read_answer(taxonomy, obj[key])
            records.append(
                dict(
                    image_id=image["image_id"],
                    site=image["site"],
                    n=point["n"],
                    point_id=point["point_id"],
                    gold=point["gold"],
                    major=point["major"],
                    fine=point["fine"],
                    pred=code,
                    status=status,
                )
            )
    return records, dict(extra_keys=extra_keys, unparseable_images=unparseable)


def level_pairs(taxonomy, records, key, level):
    """(gold class, predicted class) for points whose gold label reaches the level; misses map to ERROR."""
    pairs = []
    for record in records:
        if record[key]:
            predicted = project(taxonomy, record["pred"], level) if record["pred"] else None
            pairs.append((record[key], predicted or ERROR))
    return pairs


def kappa_from(confusion):
    """Accuracy and Cohen's kappa from a gold x predicted count matrix."""
    total = confusion.sum()
    if not total:
        return None, None
    observed = np.trace(confusion) / total
    expected = (confusion.sum(1) * confusion.sum(0)).sum() / total**2
    if expected >= 1:
        return float(observed), 1.0 if observed >= 1 else 0.0
    return float(observed), float((observed - expected) / (1 - expected))


def agreement(pairs, names, macro=None):
    """Accuracy, kappa, per-class scores and macro-F1.

    Macro-F1 averages the gold classes that are in ``macro`` (the frozen class set of the full test set; all gold
    classes when None). Points of other classes still count, as misses or as false positives of a macro class.
    """
    if not pairs:
        return dict(n=0)
    classes = sorted({g for g, _ in pairs} | {p for _, p in pairs})
    index = {c: i for i, c in enumerate(classes)}
    confusion = np.zeros((len(classes), len(classes)))
    for gold, pred in pairs:
        confusion[index[gold], index[pred]] += 1
    accuracy, kappa = kappa_from(confusion)
    per_class = {}
    for gold in sorted({g for g, _ in pairs}):
        i = index[gold]
        tp, support, predicted = confusion[i, i], confusion[i].sum(), confusion[:, i].sum()
        per_class[names(gold)] = dict(
            n=int(support),
            recall=float(tp / support),
            precision=float(tp / predicted) if predicted else 0.0,
            f1=float(2 * tp / (support + predicted)),
            in_macro=macro is None or gold in macro,
        )
    in_macro = [c["f1"] for c in per_class.values() if c["in_macro"]]
    macro_f1 = float(np.mean(in_macro)) if in_macro else None
    return dict(
        n=len(pairs),
        accuracy=accuracy,
        kappa=kappa,
        macro_f1=macro_f1,
        macro_classes=len(in_macro),
        per_class=per_class,
    )


def by_major(records, pairs_key, taxonomy, level, names):
    groups = defaultdict(list)
    for record in records:
        if record[pairs_key]:
            predicted = project(taxonomy, record["pred"], level) if record["pred"] else None
            groups[record["major"]].append(predicted == record[pairs_key])
    return {
        names(m): dict(n=len(v), accuracy=sum(v) / len(v))
        for m, v in sorted(groups.items(), key=lambda x: names(x[0]))
    }


def hierarchy_terms(taxonomy, record, major):
    """(|P∩G|, |P|, |G|, error type). P is truncated to the gold depth, so answers deeper than the gold count."""
    gold = taxonomy.lineage(record["gold"])
    if record["pred"] is None:
        return 0, 0, len(gold), "invalid"
    pred = taxonomy.lineage(record["pred"])[: len(gold)]
    shared = len(set(pred) & set(gold))
    if pred == gold:
        kind = "correct"
    elif taxonomy.is_ancestor(record["pred"], record["gold"]):
        kind = "too_coarse"
    elif record["major"] and project(taxonomy, record["pred"], major) == record["major"]:
        kind = "within_major"
    else:
        kind = "cross_major"
    return shared, len(pred), len(gold), kind


def h_scores(shared, predicted, gold):
    precision = shared / predicted if predicted else 0.0
    recall = shared / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def hierarchy(taxonomy, records, major):
    terms = [hierarchy_terms(taxonomy, r, major) for r in records]
    shared, predicted, gold = (sum(t[i] for t in terms) for i in range(3))
    precision, recall, f1 = h_scores(shared, predicted, gold)
    kinds = Counter(t[3] for t in terms)
    return dict(
        h_precision=precision,
        h_recall=recall,
        h_f1=f1,
        error_types={k: kinds[k] / len(records) for k in ERROR_TYPES},
    )


def format_diagnostics(records, image_counts, manifest):
    statuses = Counter(r["status"] for r in records)
    answers = defaultdict(list)
    for record in records:
        answers[record["image_id"]].append((record["status"], record["pred"]))
    eligible = [v for k, v in answers.items() if len(v) >= MIN_REPEAT_POINTS]
    repeated = sum(1 for v in eligible if len(set(v)) == 1 and v[0][0] == "ok")
    return dict(
        valid_rate=statuses["ok"] / len(records),
        status_rates={s: statuses[s] / len(records) for s in STATUSES},
        images=len(manifest),
        **image_counts,
        same_label_image_rate=repeated / len(eligible) if eligible else None,
    )


def cover_errors(records, taxonomy, major, names):
    """Mean absolute and mean signed error (percentage points) of each major group's share of scorable points.

    Averaged over sites with at least MIN_COVER_POINTS scorable points; unanswered points count in the denominator
    only. The signed error is model minus expert, so a negative value means the group is underestimated.
    """
    sites = defaultdict(lambda: (Counter(), Counter()))
    for record in records:
        if record["major"]:
            expert, model = sites[record["site"]]
            expert[record["major"]] += 1
            predicted = project(taxonomy, record["pred"], major) if record["pred"] else None
            model[predicted or ERROR] += 1
    eligible = [(e, m) for e, m in sites.values() if sum(e.values()) >= MIN_COVER_POINTS]
    groups = sorted({g for e, m in eligible for g in (*e, *m)} - {ERROR})
    errors, biases = {}, {}
    for group in groups:
        diffs = np.array([(m[group] - e[group]) / sum(e.values()) * 100 for e, m in eligible])
        errors[names(group)] = float(np.mean(np.abs(diffs)))
        biases[names(group)] = float(np.mean(diffs))
    return dict(
        sites=len(eligible), min_points=MIN_COVER_POINTS, mean_abs_error_pp=errors, mean_signed_error_pp=biases
    )


def majority_reference(pairs, names):
    """Scores of always answering the most common gold class of the level."""
    if not pairs:
        return dict(n=0)
    top = Counter(g for g, _ in pairs).most_common(1)[0][0]
    result = agreement([(g, top) for g, _ in pairs], names)
    return {k: v for k, v in result.items() if k != "per_class"} | dict(answer=names(top))


def score(taxonomy, manifest, predictions, levels, macro=None):
    """Records and the full report for one model on one manifest; ``macro`` maps level name to its class set."""
    major, fine = levels["major"], levels[manifest[0]["fine_level"]]

    def names(code):
        return " > ".join(taxonomy.chain(code)[1:]) if code in taxonomy.by_code else code

    records, image_counts = point_records(taxonomy, manifest, predictions)
    report = dict(
        images=len(manifest),
        points=len(records),
        format=format_diagnostics(records, image_counts, manifest),
        levels={},
        by_major={},
        reference_majority={},
        hierarchy=hierarchy(taxonomy, records, major),
    )
    for name, key, level in (("major", "major", major), ("fine", "fine", fine)):
        pairs = level_pairs(taxonomy, records, key, level)
        report["levels"][name] = agreement(pairs, names, (macro or {}).get(name))
        report["reference_majority"][name] = majority_reference(pairs, names)
        report["by_major"][name] = by_major(records, key, taxonomy, level, names)
    report["cover"] = cover_errors(records, taxonomy, major, names)
    return records, report


def site_tables(taxonomy, models, levels_by_name, major):
    """Per-site gold x predicted counts for each model and level, on a class index shared by all models."""
    records = models[0]
    sites = sorted({r["site"] for r in records})
    site_index = {s: i for i, s in enumerate(sites)}
    tables = [dict() for _ in models]
    for name, (key, level) in levels_by_name.items():
        pairs = [level_pairs(taxonomy, m, key, level) for m in models]
        classes = sorted({c for p in pairs for pair in p for c in pair})
        index = {c: i for i, c in enumerate(classes)}
        placed = [r for r in records if r[key]]
        for table, model_pairs in zip(tables, pairs):
            confusion = np.zeros((len(sites), len(classes), len(classes)))
            for record, (gold, pred) in zip(placed, model_pairs):
                confusion[site_index[record["site"]], index[gold], index[pred]] += 1
            table[name] = dict(confusion=confusion, classes=classes)
    for table, model in zip(tables, models):
        sums = np.zeros((len(sites), 3))
        for record in model:
            sums[site_index[record["site"]]] += hierarchy_terms(taxonomy, record, major)[:3]
        table["hierarchy"] = sums
        major_table = table["major"]
        counts = major_table["confusion"]
        size = counts.sum((1, 2))
        signed = (counts.sum(1) - counts.sum(2)) / np.maximum(size, 1)[:, None] * 100  # predicted - expert share
        major_table["cover"] = dict(
            diff=np.abs(signed), signed=signed, eligible=(size >= MIN_COVER_POINTS).astype(float)
        )
    return len(sites), tables


def table_metrics(table, weights, names, macro=None):
    """Metrics of one resample: accuracy, kappa and macro-F1 per level, major-group recall, cover error and bias."""
    out = {}
    for name, value in table.items():
        if name == "hierarchy":
            out["h_f1"] = h_scores(*(weights @ value))[2]
            continue
        confusion = np.tensordot(weights, value["confusion"], axes=1)
        accuracy, kappa = kappa_from(confusion)
        out[f"{name}_accuracy"], out[f"{name}_kappa"] = accuracy, kappa
        support, predicted, hits = confusion.sum(1), confusion.sum(0), np.diag(confusion)
        keep = (macro or {}).get(name)
        f1s = [
            2 * hits[i] / (support[i] + predicted[i])
            for i, c in enumerate(value["classes"])
            if support[i] and c != ERROR and (keep is None or c in keep)
        ]
        out[f"{name}_macro_f1"] = float(np.mean(f1s)) if f1s else None
        if name != "major":
            continue
        eligible = weights * value["cover"]["eligible"]
        for i, c in enumerate(value["classes"]):
            if c == ERROR:
                continue
            out[f"major_recall/{names(c)}"] = hits[i] / support[i] if support[i] else None
            for key, diff in (("cover_error", "diff"), ("cover_bias", "signed")):
                out[f"{key}/{names(c)}"] = (
                    float(eligible @ value["cover"][diff][:, i] / eligible.sum()) if eligible.sum() else None
                )
    return out
