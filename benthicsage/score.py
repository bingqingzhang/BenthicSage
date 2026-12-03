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
"""Score Benthic-VLBench predictions.

A predictions file has one JSON row per request: {"request_id": ..., "output": "<model text>"}. Requests are the
rows of ``tasks/<split>/point_label.json`` (``point:<image>``) and ``grouped.json`` (``group:<image>:<k>``). Point
labelling is scored per point at the major and fine CATAMI levels (``benthicsage.point_score``); the other tasks get
two metrics each. A missing, unparseable or invalid answer counts as wrong.

    python -m benthicsage.score --predictions preds.jsonl --out report.json [--split test]
"""

import argparse
import json
from collections import Counter, defaultdict

from benthicsage import point_score as cs
from benthicsage.common import load_config, read_jsonl, write_json
from benthicsage.labels import load_levels, load_macro, load_taxonomy
from benthicsage.tasks import STATES


ERROR = "ERROR"
GROUPED_TASKS = ("habitat", "presence", "locate_count", "coral_state", "coral_qa")
CATAMI_OUTCOMES = ("exact", "too_coarse", "too_fine", "same_group", "other_group", "invalid_path", "missing")


def read_path(taxonomy, value):
    status, code = cs.read_answer(taxonomy, value)
    return code if status == "ok" else None


def catami_outcome(taxonomy, gold, value):
    """Why a CATAMI path answer is or is not the gold node; only ``exact`` scores as correct."""
    if value is None:
        return "missing"
    pred = read_path(taxonomy, value)
    if pred is None:
        return "invalid_path"
    if pred == gold:
        return "exact"
    if taxonomy.is_ancestor(pred, gold):
        return "too_coarse"
    if taxonomy.is_ancestor(gold, pred):
        return "too_fine"
    # The first-level group: Biota > Sponges, Physical > Substrate and so on.
    return "same_group" if taxonomy.lineage(pred)[:2] == taxonomy.lineage(gold)[:2] else "other_group"


def outcome_rates(outcomes):
    counts = Counter(outcomes)
    return {k: counts[k] / len(outcomes) for k in CATAMI_OUTCOMES} if outcomes else None


def macro_f1(pairs):
    """Macro-F1 over the gold classes of (gold, predicted) pairs; predictions outside them count as misses."""
    golds = sorted({g for g, _ in pairs}, key=str)
    if not golds:
        return None
    scores = []
    for c in golds:
        tp = sum(g == c and p == c for g, p in pairs)
        support, predicted = sum(g == c for g, _ in pairs), sum(p == c for _, p in pairs)
        scores.append(2 * tp / (support + predicted) if support + predicted else 0.0)
    return sum(scores) / len(scores)


def accuracy(pairs):
    return sum(g == p for g, p in pairs) / len(pairs) if pairs else None


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def match_boxes(gold, pred, threshold=0.5):
    """Greedy one-to-one matching by IoU; returns true positives."""
    pairs = sorted(((iou(g, p), i, j) for i, g in enumerate(gold) for j, p in enumerate(pred)), reverse=True)
    used_g, used_p, tp = set(), set(), 0
    for value, i, j in pairs:
        if value < threshold:
            break
        if i not in used_g and j not in used_p:
            used_g.add(i)
            used_p.add(j)
            tp += 1
    return tp


def valid_boxes(value):
    if not isinstance(value, list):
        return []
    boxes = []
    for box in value:
        numeric = isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)
        if numeric and box[2] > box[0] and box[3] > box[1]:
            boxes.append(box)
    return boxes


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().casefold() in ("yes", "true", "no", "false"):
        return value.strip().casefold() in ("yes", "true")
    return None


class Scorer:
    def __init__(self, taxonomy):
        self.tax = taxonomy
        self.stony = taxonomy.code("Biota", "Cnidaria", "Corals", "Stony corals")
        self.items = defaultdict(list)  # task -> (meta, answer object or None)

    def add(self, meta, answer):
        self.items[meta["task"]].append((meta, answer if isinstance(answer, dict) else None))

    def habitat(self):
        pairs, outcomes = [], []
        for meta, a in self.items["habitat"]:
            pred = read_path(self.tax, a.get("catami")) if a else None
            pairs.append((meta["gold"], pred or ERROR))
            outcomes.append(catami_outcome(self.tax, meta["gold"], a.get("catami") if a else None))
        return dict(
            n=len(pairs), accuracy=accuracy(pairs), macro_f1=macro_f1(pairs), catami_outcomes=outcome_rates(outcomes)
        )

    def presence(self):
        pairs, by_query = [], defaultdict(list)
        for meta, a in self.items["presence"]:
            pred = as_bool(a.get("present")) if a else None
            pair = (meta["gold"], ERROR if pred is None else pred)
            pairs.append(pair)
            by_query[meta["query"]].append(pair)
        recalls = [accuracy([p for p in pairs if p[0] is answer]) for answer in (True, False)]
        recalls = [r for r in recalls if r is not None]
        per_query = [macro_f1(q) for q in by_query.values()]
        return dict(
            n=len(pairs),
            balanced_accuracy=sum(recalls) / len(recalls) if recalls else None,
            macro_f1=sum(per_query) / len(per_query) if per_query else None,
            queries=len(by_query),
        )

    def locate_count(self):
        tp = fp = fn = 0
        errors, exact = [], 0
        for meta, a in self.items["locate_count"]:
            gold = meta["gold"]
            count = a.get("count") if a else None
            if meta["kind"] == "boxes":
                boxes = valid_boxes(a.get("boxes")) if a else []
                matched = match_boxes(gold["boxes"], boxes)
                tp, fp, fn = tp + matched, fp + len(boxes) - matched, fn + len(gold["boxes"]) - matched
                if not isinstance(count, int):
                    count = len(boxes) if a else None
            if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                count = 0  # no usable count: scored as zero
            errors.append(abs(count - gold["count"]))
            exact += count == gold["count"]
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        n = len(errors)
        return dict(n=n, f1_iou50=f1, count_mae=sum(errors) / n if n else None, count_exact=exact / n if n else None)

    def coral_state(self):
        """State metrics on every question; the form accuracy only where the gold path is deeper than Stony corals.

        NOAA patches are labelled ``Stony corals`` with no form, so any valid answer to them is right (the
        question-only reference scores 1.0 on them). The gold path, not the source, decides which questions count.
        """
        states, forms, outcomes = [], [], []
        for meta, a in self.items["coral_state"]:
            gold = meta["gold"]
            state = a.get("state") if a else None
            states.append((gold["state"], state if state in STATES else ERROR))
            pred = read_path(self.tax, a.get("catami")) if a else None
            gold_code = read_path(self.tax, gold["catami"])
            if self.tax.is_ancestor(self.stony, gold_code):
                forms.append((gold_code, pred or ERROR))
            outcomes.append(catami_outcome(self.tax, gold_code, a.get("catami") if a else None))
        return dict(
            n=len(states),
            state_macro_f1=macro_f1(states),
            state_accuracy=accuracy(states),
            form_n=len(forms),
            form_accuracy=accuracy(forms),
            catami_outcomes=outcome_rates(outcomes),
        )

    def coral_qa(self):
        pairs, catami, outcomes = [], [], []
        for meta, a in self.items["coral_qa"]:
            gold = meta["gold"]
            genus = a.get("genus") if a else None
            genus = genus.strip().casefold() if isinstance(genus, str) else ERROR
            pairs.append((gold["genus"].casefold(), genus))
            pred = read_path(self.tax, a.get("catami")) if a else None
            gold_code = read_path(self.tax, gold["catami"])
            catami.append((gold_code, pred or ERROR))
            outcomes.append(catami_outcome(self.tax, gold_code, a.get("catami") if a else None))
        return dict(
            n=len(pairs),
            accuracy=accuracy(pairs),
            macro_f1=macro_f1(pairs),
            catami_accuracy=accuracy(catami),
            catami_outcomes=outcome_rates(outcomes),
        )


def question_correct(taxonomy, meta, answer):
    """Whether one grouped answer is right: the Scorer on that question alone gets full marks on its main metrics.

    habitat and coral_qa: the answer is the gold (genus for coral_qa); presence: the right yes/no; locate_count: the
    count is exact and, for box questions, every box matches one gold box at IoU 0.5 with no extra box; coral_state:
    the state is right and, where the form counts (gold deeper than Stony corals), so is the CATAMI path.
    """
    scorer = Scorer(taxonomy)
    scorer.add(meta, answer)
    report = getattr(scorer, meta["task"])()
    if meta["task"] in ("habitat", "coral_qa"):
        return report["accuracy"] == 1
    if meta["task"] == "presence":
        return report["balanced_accuracy"] == 1
    if meta["task"] == "locate_count":
        return report["count_mae"] == 0 and report["f1_iou50"] in (None, 1)
    if meta["task"] == "coral_state":
        return report["state_accuracy"] == 1 and (report["form_n"] == 0 or report["form_accuracy"] == 1)
    raise ValueError(meta["task"])


def point_levels(config):
    """The frozen major and fine evaluation levels and the class sets that macro-F1 averages over."""
    return load_levels(config["levels"]), load_macro(config["macro_classes"])


def point_manifest(config, requests, predictions):
    """The point requests as a point manifest (one entry per image, with its site) and their predictions."""
    records = {}
    # BenthicNet points and the ReefVitals expert point sets (their site is the shooting day or the site).
    for path in [
        config["output_dir"] / "records" / f"{source}.jsonl" for source in ("benthicnet", "coral_health_points")
    ]:
        for record in read_jsonl(path):
            records[record["image_id"]] = record
    manifest, preds = [], {}
    for request in requests:
        image_id = request["meta"]["image_id"]
        record = records[image_id]
        points = [
            dict(n=p["n"], point_id=f"{image_id}#{p['n']}", gold=p["code"], major=p["major"], fine=p["fine"])
            for p in record["points"]
        ]
        manifest.append(dict(image_id=image_id, site=record["scene"], fine_level="benthicnet", points=points))
        row = predictions.get(request["meta"]["request_id"])
        if row is not None:
            preds[image_id] = dict(image_id=image_id, output=row.get("output"))
    return manifest, preds


def point_label(taxonomy, config, requests, predictions):
    """Point-label scores of the point requests at the major and fine levels."""
    levels, macro = point_levels(config)
    manifest, preds = point_manifest(config, requests, predictions)
    _, report = cs.score(taxonomy, manifest, preds, levels, macro=macro)
    keep = ("n", "accuracy", "macro_f1", "macro_classes", "kappa")
    return dict(
        images=report["images"],
        points=report["points"],
        major={k: report["levels"]["major"].get(k) for k in (*keep, "per_class")},
        fine={k: report["levels"]["fine"].get(k) for k in (*keep, "per_class")},
        hierarchy=report["hierarchy"],
        format=report["format"],
    )


def request_files(config, split, kind="main"):
    """(point file, grouped file) of a split; ``single`` and ``pool`` are the supplementary test requests."""
    tasks, supplementary = config["output_dir"] / "tasks" / split, config["output_dir"] / "supplementary"
    if kind in ("single", "pool") and split != "test":
        raise ValueError("The supplementary requests are test requests")
    return dict(
        main=(tasks / "point_label.json", tasks / "grouped.json"),
        single=(None, supplementary / "single.json"),
        pool=(supplementary / "point_label_pool.json", None),
    )[kind]


def load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path else []


def score(config, split, predictions, kind="main"):
    """The report of one model; ``kind`` picks the requests (request_files), and tasks without requests are left out."""
    taxonomy = load_taxonomy(config["taxonomy"])
    point_file, grouped_file = request_files(config, split, kind)
    point_requests, grouped = load(point_file), load(grouped_file)
    scorer, fmt = Scorer(taxonomy), Counter()
    for request in grouped:
        row = predictions.get(request["meta"]["request_id"])
        obj, conflicts = cs.parse_output(row.get("output")) if row else (None, set())
        fmt["missing" if row is None else "unparseable" if obj is None else "parsed"] += 1
        for n, meta in enumerate(request["meta"]["questions"], 1):
            key = str(n)
            answer = obj.get(key) if obj is not None and key not in conflicts else None
            fmt["questions_answered" if isinstance(answer, dict) else "questions_unanswered"] += 1
            scorer.add(meta, answer)
    report = dict(
        split=split,
        requests=dict(kind=kind, point=len(point_requests), grouped=len(grouped), grouped_format=dict(fmt)),
    )
    if point_requests:
        report["point_label"] = point_label(taxonomy, config, point_requests, predictions)
    if grouped:
        for task in GROUPED_TASKS:
            report[task] = getattr(scorer, task)()
    return report


def main_metrics(report):
    """The two headline metrics per task, for the tasks the report holds."""
    metrics = {}
    if "point_label" in report:
        p = report["point_label"]
        metrics["point_label"] = dict(
            major_acc=p["major"]["accuracy"],
            fine_acc=p["fine"]["accuracy"],
            major_macro_f1=p["major"]["macro_f1"],
            fine_macro_f1=p["fine"]["macro_f1"],
        )
    if "habitat" in report:
        metrics |= {
            "habitat": dict(accuracy=report["habitat"]["accuracy"], macro_f1=report["habitat"]["macro_f1"]),
            "presence": dict(
                balanced_accuracy=report["presence"]["balanced_accuracy"], macro_f1=report["presence"]["macro_f1"]
            ),
            "locate_count": dict(
                f1_iou50=report["locate_count"]["f1_iou50"], count_mae=report["locate_count"]["count_mae"]
            ),
            "coral_state": dict(
                state_macro_f1=report["coral_state"]["state_macro_f1"],
                form_accuracy=report["coral_state"]["form_accuracy"],
            ),
            "coral_qa": dict(accuracy=report["coral_qa"]["accuracy"], macro_f1=report["coral_qa"]["macro_f1"]),
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Default: configs/benchmark.yaml")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--requests", default="main", choices=("main", "single", "pool"))
    args = parser.parse_args()
    config = load_config(args.config) if args.config else load_config()
    rows = list(read_jsonl(args.predictions))
    predictions = {row["request_id"]: row for row in rows}
    if len(predictions) != len(rows):
        raise ValueError(f"Duplicate request rows in {args.predictions}")
    report = score(config, args.split, predictions, args.requests)
    report["main"] = main_metrics(report)
    write_json(args.out, report)
    print(json.dumps(report["main"], indent=1))


if __name__ == "__main__":
    main()
