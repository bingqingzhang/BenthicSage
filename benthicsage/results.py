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
"""Benthic-VLBench result tables with paired bootstrap intervals and P values.

Every ``<preds-dir>/<system>/<split>.jsonl`` is scored with ``benthicsage.score``. Intervals are 95% percentile
intervals over ``--reps`` resamples (10,000): point labelling resamples whole sites, the other tasks resample images
(all questions of an image together). Each resample is shared by all systems, so differences are paired.

Pre-specified comparisons (FAMILIES) get a two-sided empirical paired-bootstrap P value,
P = min(1, 2 * min(#{d* <= 0} + 1, #{d* >= 0} + 1) / (B + 1)), Holm-corrected within each family; their verdict
says a lead only when the corrected P < 0.05. Other differences are descriptive and called a lead only when the
interval excludes 0. Leave-one-source-out runs are compared on the questions of the left-out source only
(``subset``), single-task runs on their own task only.

Systems: ``vlb_<m>`` trained; ``z-`` / ``z1-`` / ``z2-vlb_<m>`` zero-shot without / with the label space / with
examples; ``vlb_<m>-<ablation>`` an ablation (``configs/train/ablations/``); closed models are ``z*-vlb_<closed
key>``; a ``-single`` / ``-trainwording`` suffix is a variant run of the same system, and ``-pool`` the point
requests of the whole site-isolated test pool.

Writes into ``--out-dir``: main.csv, differences.csv, catami_outcomes.csv, format.csv, breakdowns.csv,
point_pool.csv, run.json, reports/<system>.json and predictions/<system>.jsonl.gz.

    python -m benthicsage.results --preds-dir predictions --out-dir results/test
"""

import argparse
import csv
import gzip
import itertools
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from benthicsage import point_score as cs
from benthicsage import score as vs
from benthicsage.common import load_config, read_jsonl, write_json
from benthicsage.labels import load_taxonomy


MODELS = {"q35_4b": "Qwen3.5-4B", "q35_9b": "Qwen3.5-9B", "ivl35_8b": "InternVL3.5-8B", "q38_27b": "Qwen3.8-27B"}
# Ablation runs of the trained models (configs/train/ablations/vlb_<model>-<ablation>.yaml).
ABLATIONS = {
    "q35_4b": {"frac10", "frac25", "frac50", "seed43", "seed44", "loso_coralscapes", "loso_deepfish", "loso_noaa"}
    | {f"st_{task}" for task in ("point_label", "habitat", "presence", "locate_count", "coral_state", "coral_qa")},
    "q35_9b": {"frac10", "frac25", "frac50", "loso_coralscapes", "loso_deepfish", "loso_noaa"},
    "ivl35_8b": {"frac10", "frac25", "frac50"},
    "q38_27b": {"loso_coralscapes", "loso_deepfish", "loso_noaa"},
}
BASELINES = {"baseline-random": "Random", "baseline-question-only": "Question only"}
CLOSED = {"gemini4_hydrogen": "Gemini 4 Hydrogen", "gpt62_sol": "GPT-6.2 Sol", "sonnet55": "Claude Sonnet 5.5"}
ZERO_SHOT = {"z-": "zero-shot", "z1-": "zero-shot+labels", "z2-": "zero-shot+examples"}
SETTING_ORDER = {"trained": 0, "zero-shot": 1, "zero-shot+labels": 2, "zero-shot+examples": 3, "reference": 4}
# Pre-specified comparison families; Holm correction runs within each family.
FAMILIES = ("training", "image_use", "labels", "loso", "single_task", "family_scale", "closed_vs_trained")
GROUPED_TASKS = ("habitat", "presence", "locate_count", "coral_state", "coral_qa")
LOWER_IS_BETTER = {"count_mae"}
# Variant runs of a system, read from <system>/<split><suffix>.jsonl: suffix -> (setting note, requests).
VARIANTS = {
    "-trainwording": ("training wording", "main"),  # val check of trained models (benthicsage.infer)
    "-single": ("one question per request", "single"),  # supplementary: one question per request
}
POOL = "-pool"  # supplementary: point labels on the whole site-isolated test pool
SEED = 20261014


def describe(system):
    """(model, setting) of a system (module docstring); an ablation and a VARIANTS suffix add notes to the setting."""
    if system in BASELINES:
        return BASELINES[system], "reference"
    notes = []
    for suffix, (note, _) in VARIANTS.items():
        if system.endswith(suffix):
            system = system.removesuffix(suffix)
            notes.append(note)
    prefix = next((p for p in ZERO_SHOT if system.startswith(p)), "")
    setting = ZERO_SHOT.get(prefix, "trained")
    base = system.removeprefix(prefix)
    model, _, ablation = base.partition("-")
    key = model.removeprefix("vlb_")
    name = CLOSED[key] if key in CLOSED else MODELS[key]
    if ablation:
        assert ablation in ABLATIONS.get(key, ()), f"unknown ablation run {base}"
        notes.insert(0, ablation)
    return name, ", ".join([setting, *notes])


def ablation_of(system):
    """The ablation of a trained system (``frac10``, ``st_habitat``, ``loso_noaa``...), or None."""
    for suffix in VARIANTS:
        system = system.removesuffix(suffix)
    base = next((system.removeprefix(p) for p in ZERO_SHOT if system.startswith(p)), system)
    return base.partition("-")[2] or None


def grouped_items(grouped, predictions):
    """Per image, the (meta, answer) of each of its questions, parsed exactly as the scorer parses them."""
    items = defaultdict(list)
    for request in grouped:
        row = predictions.get(request["meta"]["request_id"])
        obj, conflicts = cs.parse_output(row.get("output")) if row else (None, set())
        for n, meta in enumerate(request["meta"]["questions"], 1):
            answer = obj.get(str(n)) if obj is not None and str(n) not in conflicts else None
            items[request["meta"]["image_id"]].append((meta, answer))
    return items


def kind_of(system):
    return next((kind for suffix, (_, kind) in VARIANTS.items() if system.endswith(suffix)), "main")


def grouped_metrics(taxonomy, items, images, weights):
    """The headline metrics of the grouped tasks with each image counted ``weights[i]`` times."""
    scorer = vs.Scorer(taxonomy)
    for image, weight in zip(images, weights):
        for meta, answer in items[image] * int(weight):
            scorer.add(meta, answer)
    main = vs.main_metrics({task: getattr(scorer, task)() for task in GROUPED_TASKS})
    return {(task, metric): value for task in GROUPED_TASKS for metric, value in main[task].items()}


def point_metrics(table, weights, names, macro):
    m = cs.table_metrics(table, weights, names, macro)
    return {
        ("point_label", "major_acc"): m["major_accuracy"],
        ("point_label", "fine_acc"): m["fine_accuracy"],
        ("point_label", "major_macro_f1"): m["major_macro_f1"],
        ("point_label", "fine_macro_f1"): m["fine_macro_f1"],
    }


def interval(values):
    values = np.asarray(values, dtype=float)
    if np.isnan(values).all():
        return None, None
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def verdict(metric, low, high, difference=None, p_holm=None):
    """A lead from the Holm-corrected P value when there is one (pre-specified), else from the interval."""
    if p_holm is not None:
        if p_holm >= 0.05 or not difference:
            return "similar"
        better = (difference > 0) != (metric in LOWER_IS_BETTER)
        return "A better" if better else "B better"
    if low is None or low <= 0 <= high:
        return "similar"
    better = (low > 0) != (metric in LOWER_IS_BETTER)
    return "A better" if better else "B better"


def comparisons(systems, settings):
    """(A, B, family, subset) to compare; family is "" for descriptive comparisons, subset a source or None.

    Pre-specified: trained vs its Z0 (training); trained vs the question-only reference (image_use); Z2 vs trained
    and Z2 vs Z0 (labels); left-out-source run vs the full run on that source (loso); full multi-task vs single-task
    run, both on one question per request (single_task); trained models with each other (family_scale); each closed
    model's Z2 against every trained model (closed_vs_trained, a supplementary family: closed models have no trained
    run of their own). Descriptive: each closed model's Z0 against every trained model; every other system against
    both references, Z1 vs Z0, each run against its variant runs, other ablations (data share, seed) against the full
    run, and left-out-source runs against Z2 on that source.
    """
    by_model = defaultdict(dict)
    for system in systems:
        by_model[settings[system][0]][settings[system][1]] = system
    pairs = []
    for runs in by_model.values():
        trained, z0, z1, z2 = (runs.get(k) for k in ("trained", "zero-shot", "zero-shot+labels", "zero-shot+examples"))
        if trained and z0:
            pairs.append((trained, z0, "training", None))
        if z2 and trained:
            pairs.append((z2, trained, "labels", None))
        if z2 and z0:
            pairs.append((z2, z0, "labels", None))
        if z1 and z0:
            pairs.append((z1, z0, "", None))
    main_trained = [s for s in systems if settings[s][1] == "trained"]
    pairs += [(a, b, "family_scale", None) for a, b in itertools.combinations(main_trained, 2)]
    closed = set(CLOSED.values())
    for s in systems:
        if settings[s][0] in closed and settings[s][1] in ("zero-shot", "zero-shot+examples") and s.startswith("z"):
            family = "closed_vs_trained" if settings[s][1] == "zero-shot+examples" else ""
            pairs += [(s, t, family, None) for t in main_trained]
    references = [s for s in systems if settings[s][1] == "reference"]
    for s in systems:
        if settings[s][1] == "reference":
            continue
        for r in references:
            family = "image_use" if s in main_trained and r == "baseline-question-only" else ""
            pairs.append((s, r, family, None))
    pairs += [(s, s + suffix, "", None) for s in systems for suffix in VARIANTS if s + suffix in systems]
    for s in systems:
        ablation = ablation_of(s)
        if not ablation or not s.startswith("vlb_"):
            continue
        full = s.split("-", 1)[0] + ("-single" if s.endswith("-single") else "")
        if full not in systems:
            continue
        if ablation.startswith("loso_"):
            source = ablation.removeprefix("loso_")
            pairs.append((s, full, "loso", source))
            z2 = "z2-" + full
            if z2 in systems:
                pairs.append((s, z2, "", source))
        elif ablation.startswith("st_"):
            pairs.append((full, s, "single_task", None))
        else:
            pairs.append((s, full, "", None))
    return pairs


def single_task_of(system):
    """The task a single-task system is scored on, or None."""
    ablation = ablation_of(system) or ""
    return ablation.removeprefix("st_") if ablation.startswith("st_") else None


def p_value(differences):
    """Two-sided empirical paired-bootstrap P value; NaN draws are left out."""
    d = np.asarray(differences, dtype=float)
    d = d[~np.isnan(d)]
    if not len(d):
        return None
    return min(1.0, 2 * min((d <= 0).sum() + 1, (d >= 0).sum() + 1) / (len(d) + 1))


def holm(p_values):
    """Holm step-down adjusted P values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [None] * len(p_values), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def breakdowns(system, settings, report, items, taxonomy, major_level):
    """Descriptive splits without intervals.

    Every grouped task by source, presence by the level and the class of the queried node, and point-label classes.
    """
    model, setting = settings[system]
    rows = []

    def add(kind, group, task, metrics, n):
        for metric, value in metrics.items():
            rows.append(
                dict(
                    system=system,
                    model=model,
                    setting=setting,
                    split_by=kind,
                    group=group,
                    task=task,
                    metric=metric,
                    value=rounded(value),
                    n=n,
                )
            )

    def scored(pairs):
        scorer = vs.Scorer(taxonomy)
        for meta, answer in pairs:
            scorer.add(meta, answer)
        return vs.main_metrics({task: getattr(scorer, task)() for task in GROUPED_TASKS})

    questions = [pair for pairs in items.values() for pair in pairs]
    for source in sorted({meta["source"] for meta, _ in questions}):
        subset = [(m, a) for m, a in questions if m["source"] == source]
        for task, metrics in scored(subset).items():
            n = sum(m["task"] == task for m, _ in subset)
            if n:
                add("source", source, task, metrics, n)
    presence = [(m, a) for m, a in questions if m["task"] == "presence"]
    for level, keep in (("major group", True), ("finer node", False)):
        subset = [(m, a) for m, a in presence if (m["query"] in major_level) == keep]
        if subset:
            add("presence_query_level", level, "presence", scored(subset)["presence"], len(subset))
    for query in sorted({m["query"] for m, _ in presence}):
        subset = [(m, a) for m, a in presence if m["query"] == query]
        name = " > ".join(taxonomy.chain(query)[1:])
        add("presence_query", name, "presence", scored(subset)["presence"], len(subset))
    for level in ("major", "fine"):
        for name, scores in (report.get("point_label", {}).get(level, {}).get("per_class") or {}).items():
            add(
                f"point_{level}_class",
                name,
                "point_label",
                dict(f1=scores["f1"], recall=scores["recall"]),
                scores["n"],
            )
    return rows


def point_pool(args, config, taxonomy, out, names, level_spec, macro, settings, point):
    """Point labels on the whole site-isolated test pool next to the test subset, each with its site interval."""
    if args.split != "test":
        return []
    pool_requests = vs.load(vs.request_files(config, "test", "pool")[0])
    rows = []
    for path in sorted(Path(args.preds_dir).glob(f"*/test{POOL}.jsonl")):
        system = path.parent.name
        predictions = {row["request_id"]: row for row in read_jsonl(path)}
        report = vs.score(config, "test", predictions, "pool")
        report["main"] = vs.main_metrics(report)
        write_json(out / "reports" / f"{system}{POOL}.json", report)
        archive(path, out / "predictions" / f"{system}{POOL}.jsonl.gz")
        manifest, preds = vs.point_manifest(config, pool_requests, predictions)
        records = cs.point_records(taxonomy, manifest, preds)[0]
        n_sites, (table,) = cs.site_tables(taxonomy, [records], level_spec, level_spec["major"][1])
        rng = np.random.default_rng(SEED)
        draws = defaultdict(list)
        for _ in range(args.reps):
            weights = np.bincount(rng.integers(0, n_sites, n_sites), minlength=n_sites).astype(float)
            for key, value in point_metrics(table, weights, names, macro).items():
                draws[key].append(np.nan if value is None else value)
        for (task, metric), value in point_metrics(table, np.ones(n_sites), names, macro).items():
            low, high = interval(draws[task, metric])
            rows.append(
                dict(
                    system=system,
                    model=settings[system][0] if system in settings else describe(system)[0],
                    setting=settings[system][1] if system in settings else describe(system)[1],
                    metric=metric,
                    subset_estimate=rounded(point.get(system, {}).get((task, metric))),
                    pool_estimate=rounded(value),
                    pool_ci_low=rounded(low),
                    pool_ci_high=rounded(high),
                    pool_images=len(manifest),
                    pool_sites=n_sites,
                )
            )
    return rows


def archive(path, target):
    """Gzip a predictions file without a timestamp, so an unchanged run writes the same bytes."""
    with path.open("rb") as src, target.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as dst:
        shutil.copyfileobj(src, dst)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rounded_p(value):
    """P values keep two significant digits (the smallest possible is 1 / (reps + 1))."""
    return None if value is None else float(f"{value:.2g}")


def point_by_source(system, settings, config, split, point_requests, predictions):
    """Point-label metrics per source (ReefVitals expert points next to BenthicNet); descriptive, with n points."""
    sources = sorted({r["meta"]["source"] for r in point_requests})
    if len(sources) < 2:
        return []
    taxonomy = load_taxonomy(config["taxonomy"])
    model, setting = settings[system]
    rows = []
    for source in sources:
        subset = [r for r in point_requests if r["meta"]["source"] == source]
        report = vs.point_label(taxonomy, config, subset, predictions)
        for level in ("major", "fine"):
            for metric, key in (("acc", "accuracy"), ("macro_f1", "macro_f1")):
                rows.append(
                    dict(
                        system=system,
                        model=model,
                        setting=setting,
                        split_by="source",
                        group=source,
                        task="point_label",
                        metric=f"{level}_{metric}",
                        value=rounded(report[level][key]),
                        n=report[level]["n"],
                    )
                )
    return rows


def rounded(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else round(float(value), 4)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Default: configs/benchmark.yaml")
    parser.add_argument("--preds-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--reps", type=int, default=10000)
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    taxonomy = load_taxonomy(config["taxonomy"])
    out = Path(args.out_dir)
    requests = {}
    for kind in ("main", *{kind for _, kind in VARIANTS.values()}):
        if kind == "main" or args.split == "test":
            requests[kind] = [vs.load(f) for f in vs.request_files(config, args.split, kind)]

    files = {p.parent.name: p for p in Path(args.preds_dir).glob(f"*/{args.split}.jsonl")}
    for suffix in VARIANTS:
        files |= {p.parent.name + suffix: p for p in Path(args.preds_dir).glob(f"*/{args.split}{suffix}.jsonl")}
    systems = list(files)
    settings = {s: describe(s) for s in systems}
    systems.sort(key=lambda s: (SETTING_ORDER[settings[s][1].split(",")[0]], settings[s][0], s))

    reports, items, point_records, formats, outcome_rows, breakdown_rows = {}, {}, {}, [], [], []
    levels, macro = vs.point_levels(config)
    for sub in ("reports", "predictions"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for system in systems:
        path = files[system]
        rows = list(read_jsonl(path))
        predictions = {row["request_id"]: row for row in rows}
        if len(predictions) != len(rows):
            raise ValueError(f"Duplicate request rows in {path}")
        kind = kind_of(system)
        point_requests, grouped = requests[kind]
        report = vs.score(config, args.split, predictions, kind)
        report["main"] = vs.main_metrics(report)
        reports[system] = report
        write_json(out / "reports" / f"{system}.json", report)
        archive(path, out / "predictions" / f"{system}.jsonl.gz")
        items[system] = grouped_items(grouped, predictions)
        if kind == "main":
            breakdown_rows += breakdowns(system, settings, report, items[system], taxonomy, levels["major"])
            breakdown_rows += point_by_source(system, settings, config, args.split, point_requests, predictions)
        if point_requests:
            manifest, preds = vs.point_manifest(config, point_requests, predictions)
            point_records[system] = cs.point_records(taxonomy, manifest, preds)[0]

        model, setting = settings[system]
        point_format = report["point_label"]["format"] if point_requests else {}
        grouped_format = report["requests"]["grouped_format"]
        formats.append(
            dict(
                system=system,
                model=model,
                setting=setting,
                point_valid_rate=rounded(point_format.get("valid_rate")),
                point_unparseable_images=point_format.get("unparseable_images"),
                grouped_requests=report["requests"]["grouped"],
                grouped_unparseable=grouped_format.get("unparseable", 0),
                grouped_missing=grouped_format.get("missing", 0),
                questions_unanswered=grouped_format.get("questions_unanswered", 0),
                truncated_outputs=sum(r.get("finish_reason") == "length" for r in rows),
            )
        )
        for task in ("habitat", "coral_state", "coral_qa"):
            for outcome, rate in report[task]["catami_outcomes"].items():
                outcome_rows.append(
                    dict(system=system, model=model, setting=setting, task=task, outcome=outcome, rate=rounded(rate))
                )
        hierarchy = report["point_label"]["hierarchy"]["error_types"] if point_requests else {}
        for outcome, rate in hierarchy.items():
            outcome_rows.append(
                dict(
                    system=system,
                    model=model,
                    setting=setting,
                    task="point_label_fine",
                    outcome=outcome,
                    rate=rounded(rate),
                )
            )

    # Point estimates and paired resamples.
    def names(code):
        return " > ".join(taxonomy.chain(code)[1:]) if code in taxonomy.by_code else code

    level_spec = {"major": ("major", levels["major"]), "fine": ("fine", levels["benthicnet"])}
    with_points = [s for s in systems if s in point_records]
    n_sites, site_tables = cs.site_tables(
        taxonomy, [point_records[s] for s in with_points], level_spec, levels["major"]
    )
    tables = dict(zip(with_points, site_tables))
    images = sorted(items[systems[0]])
    if any(sorted(items[s]) != images for s in systems):
        raise ValueError("Systems answered questions about different images")

    pairs = comparisons(systems, settings)
    # Left-out-source comparisons score only the questions of that source (images keep their resample weight).
    subset_items = {}
    for a, b, _, source in pairs:
        for s in (a, b):
            if source and (s, source) not in subset_items:
                subset_items[s, source] = {
                    image: [(m, x) for m, x in questions if m["source"] == source]
                    for image, questions in items[s].items()
                }

    def metrics_of(s, site_weights, image_weights, source=None):
        if source:
            return grouped_metrics(taxonomy, subset_items[s, source], images, image_weights)
        found = point_metrics(tables[s], site_weights, names, macro) if s in tables else {}
        found |= grouped_metrics(taxonomy, items[s], images, image_weights)
        task = single_task_of(s)
        return {k: v for k, v in found.items() if k[0] == task} if task else found  # other tasks: not applicable

    keys_of = [(s, None) for s in systems] + list(subset_items)
    point = {k: metrics_of(k[0], np.ones(n_sites), np.ones(len(images)), k[1]) for k in keys_of}
    for s in systems:  # the resampling code must reproduce the scorer exactly
        for (task, metric), value in point[s, None].items():
            expected = reports[s]["main"][task][metric]
            if not (value is None and expected is None) and abs(value - expected) > 1e-9:
                raise AssertionError(f"{s} {task} {metric}: {value} != {expected}")

    rng = np.random.default_rng(SEED)
    draws = {k: defaultdict(list) for k in keys_of}
    for _ in range(args.reps):
        site_weights = np.bincount(rng.integers(0, n_sites, n_sites), minlength=n_sites).astype(float)
        image_weights = np.bincount(rng.integers(0, len(images), len(images)), minlength=len(images))
        for k in keys_of:
            for key, value in metrics_of(k[0], site_weights, image_weights, k[1]).items():
                draws[k][key].append(np.nan if value is None else value)

    keys = list(dict.fromkeys(key for k in keys_of for key in point[k]))
    main_rows = []
    for s in systems:
        model, setting = settings[s]
        for task, metric in keys:
            if (task, metric) not in point[s, None]:
                continue
            low, high = interval(draws[s, None][task, metric])
            main_rows.append(
                dict(
                    system=s,
                    model=model,
                    setting=setting,
                    task=task,
                    metric=metric,
                    estimate=rounded(point[s, None][task, metric]),
                    ci_low=rounded(low),
                    ci_high=rounded(high),
                )
            )
    diff_rows = []
    for a, b, family, source in pairs:
        pa, pb = point[a, source], point[b, source]
        for task, metric in keys:
            if pa.get((task, metric)) is None or pb.get((task, metric)) is None:
                continue
            d = np.array(draws[a, source][task, metric]) - np.array(draws[b, source][task, metric])
            low, high = interval(d)
            diff_rows.append(
                dict(
                    a=a,
                    a_name=" ".join(settings[a]),
                    b=b,
                    b_name=" ".join(settings[b]),
                    task=task,
                    metric=metric,
                    difference=pa[task, metric] - pb[task, metric],
                    ci_low=rounded(low),
                    ci_high=rounded(high),
                    p_value=p_value(d) if family else None,
                    family=family,
                    subset=source or "",
                )
            )
    for family in FAMILIES:  # Holm within each pre-specified family
        rows = [r for r in diff_rows if r["family"] == family and r["p_value"] is not None]
        for row, adjusted in zip(rows, holm([r["p_value"] for r in rows])):
            row["p_holm"] = adjusted
    for row in diff_rows:
        p_holm = row.get("p_holm")
        row["verdict"] = verdict(row["metric"], row["ci_low"], row["ci_high"], row["difference"], p_holm)
        row["difference"] = rounded(row["difference"])
        row["p_value"], row["p_holm"] = rounded_p(row["p_value"]), rounded_p(p_holm)
    columns = ["a", "a_name", "b", "b_name", "task", "metric", "difference", "ci_low", "ci_high", "verdict"]
    diff_rows = [{c: r[c] for c in [*columns, "p_value", "family", "p_holm", "subset"]} for r in diff_rows]
    pool_rows = point_pool(
        args, config, taxonomy, out, names, level_spec, macro, settings, {s: point[s, None] for s in systems}
    )
    if pool_rows:
        write_csv(out / "point_pool.csv", pool_rows)
    write_csv(out / "main.csv", main_rows)
    write_csv(out / "differences.csv", diff_rows)
    write_csv(out / "catami_outcomes.csv", outcome_rows)
    write_csv(out / "format.csv", formats)
    write_csv(out / "breakdowns.csv", breakdown_rows)
    write_json(
        out / "run.json",
        dict(
            split=args.split,
            reps=args.reps,
            seed=SEED,
            p_value="two-sided empirical paired bootstrap, Holm within each family",
            families=list(FAMILIES),
            sites=n_sites,
            images=len(images),
            coral_state_form_n=reports[systems[0]]["coral_state"]["form_n"],
            systems=systems,
        ),
    )
    print(f"{len(systems)} systems, {args.reps} resamples ({n_sites} sites, {len(images)} images) -> {out}")


if __name__ == "__main__":
    main()
