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
"""Fine-grained analyses of the Benthic-VLBench test predictions. No GPU.

Reads every ``<preds-dir>/<system>/test.jsonl`` (main requests) and writes into ``<out-dir>/analysis/``:

- ``locate_count_bins.csv``: F1@IoU0.5 and count MAE by reference count (COUNT_BINS) and, for box questions with
  individuals, by the mean box area as a share of the image (tertiles of the test gold boxes, SIZE_BINS); each also
  by source. Bin edges are fixed in advance.
- ``coral_state_confusion.csv``: gold x predicted state per prompt kind, and skeletal eroding band vs brown band
  disease on branching corals only (all brown band disease photos are branching, so this checks whether the form
  gives the state away).
- ``coral_qa_genus.csv``: accuracy per gold genus and the genus confusion.
- ``expert_points.csv``: point-label accuracy and macro-F1 per source (ReefVitals expert points next to
  BenthicNet), intervals from resampling images.

Every grouped cell reports n; cells with n < MIN_N are marked descriptive.

    python -m benthicsage.analysis --preds-dir predictions --out-dir results/test
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benthicsage import point_score as cs
from benthicsage import score as vs
from benthicsage.common import load_config, read_jsonl, write_json
from benthicsage.labels import load_taxonomy
from benthicsage.results import describe, grouped_items
from benthicsage.tasks import STATES


SEED = 20261123
MIN_N = 10
COUNT_BINS = ((0, 0, "0"), (1, 1, "1"), (2, 3, "2-3"), (4, 6, "4-6"), (7, 10**9, ">=7"))
SIZE_BINS = ("small", "medium", "large")  # tertiles of the mean gold box area share, test box questions with n > 0


def r4(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else round(float(value), 4)


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def box_share(gold):
    return float(np.mean([(b[2] - b[0]) * (b[3] - b[1]) / 1e6 for b in gold["boxes"]]))


def size_edges(grouped):
    """Tertile edges of the mean gold box share over the test box questions with individuals (gold only)."""
    shares = [
        box_share(q["gold"])
        for r in grouped
        for q in r["meta"]["questions"]
        if q["task"] == "locate_count" and q["kind"] == "boxes" and q["gold"]["count"] > 0
    ]
    return tuple(np.quantile(shares, [1 / 3, 2 / 3]))


def locate_rows(system, setting, questions, edges, taxonomy):
    pairs = [(m, a) for m, a in questions if m["task"] == "locate_count"]
    rows = []

    def add(split_by, group, source, subset):
        scorer = vs.Scorer(taxonomy)
        for m, a in subset:
            scorer.add(m, a)
        found = scorer.locate_count()
        rows.append(
            dict(
                system=system,
                setting=setting,
                split_by=split_by,
                group=group,
                source=source,
                n=found["n"],
                f1_iou50=r4(found["f1_iou50"]),
                count_mae=r4(found["count_mae"]),
                descriptive_only=found["n"] < MIN_N,
            )
        )

    for source in ("all", *sorted({m["source"] for m, _ in pairs})):
        mine = [(m, a) for m, a in pairs if source == "all" or m["source"] == source]
        for low, high, name in COUNT_BINS:
            subset = [(m, a) for m, a in mine if low <= m["gold"]["count"] <= high]
            if subset:
                add("reference_count", name, source, subset)
        sized = [(m, a) for m, a in mine if m["kind"] == "boxes" and m["gold"]["count"] > 0]
        for k, name in enumerate(SIZE_BINS):
            subset = [
                (m, a)
                for m, a in sized
                if (k == 0 or box_share(m["gold"]) > edges[k - 1]) and (k == 2 or box_share(m["gold"]) <= edges[k])
            ]
            if subset:
                add("box_size", name, source, subset)
    return rows


def state_rows(system, setting, questions):
    rows = []
    pairs = [(m, a) for m, a in questions if m["task"] == "coral_state"]

    def predicted(a):
        state = a.get("state") if isinstance(a, dict) else None
        return state if state in STATES else "invalid or missing"

    views = defaultdict(list)
    for m, a in pairs:
        views[m["prompt"]].append((m, a))
        if m["prompt"] == "disease_closeup" and m["gold"]["catami"].endswith("> Branching"):
            views["disease_closeup, branching only"].append((m, a))
    for view, subset in sorted(views.items()):
        counts = Counter((m["gold"]["state"], predicted(a)) for m, a in subset)
        for (gold, pred), n in sorted(counts.items()):
            rows.append(dict(system=system, setting=setting, view=view, gold=gold, predicted=pred, n=n))
    return rows


def genus_rows(system, setting, questions):
    rows = []
    pairs = [(m, a) for m, a in questions if m["task"] == "coral_qa"]

    def predicted(a):
        genus = a.get("genus") if isinstance(a, dict) else None
        return genus.strip().casefold() if isinstance(genus, str) else "invalid or missing"

    by_gold = defaultdict(list)
    for m, a in pairs:
        by_gold[m["gold"]["genus"].casefold()].append(predicted(a))
    for gold, preds in sorted(by_gold.items()):
        for pred, n in sorted(Counter(preds).items()):
            rows.append(
                dict(
                    system=system,
                    setting=setting,
                    gold=gold,
                    predicted=pred,
                    n=n,
                    gold_n=len(preds),
                    gold_accuracy=r4(preds.count(gold) / len(preds)),
                )
            )
    return rows


def expert_rows(system, setting, config, point_requests, predictions, taxonomy, reps):
    """Point labels per source with intervals from resampling images (the expert set has few images)."""
    levels, macro = vs.point_levels(config)
    level_spec = {"major": ("major", levels["major"]), "fine": ("fine", levels["benthicnet"])}
    rows = []

    def names(code):
        return " > ".join(taxonomy.chain(code)[1:]) if code in taxonomy.by_code else code

    for source in sorted({r["meta"]["source"] for r in point_requests}):
        subset = [r for r in point_requests if r["meta"]["source"] == source]
        manifest, preds = vs.point_manifest(config, subset, predictions)
        for image in manifest:
            image["site"] = image["image_id"]  # resample images
        records = cs.point_records(taxonomy, manifest, preds)[0]
        n_images, (table,) = cs.site_tables(taxonomy, [records], level_spec, levels["major"])
        estimate = cs.table_metrics(table, np.ones(n_images), names, macro)
        draws = np.random.default_rng(SEED).integers(0, n_images, (reps, n_images))
        boots = defaultdict(list)
        for d in draws:
            m = cs.table_metrics(table, np.bincount(d, minlength=n_images).astype(float), names, macro)
            for metric in ("major_accuracy", "fine_accuracy", "major_macro_f1", "fine_macro_f1"):
                boots[metric].append(np.nan if m[metric] is None else m[metric])
        for metric, values in boots.items():
            low, high = np.nanpercentile(values, [2.5, 97.5])
            rows.append(
                dict(
                    system=system,
                    setting=setting,
                    source=source,
                    images=n_images,
                    points=len(records),
                    metric=metric,
                    estimate=r4(estimate[metric]),
                    ci_low=r4(low),
                    ci_high=r4(high),
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Default: configs/benchmark.yaml")
    parser.add_argument("--preds-dir", required=True)
    parser.add_argument("--out-dir", required=True, help="results/test (writes into its analysis/)")
    parser.add_argument("--reps", type=int, default=10000)
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    taxonomy = load_taxonomy(config["taxonomy"])
    point_requests, grouped = (vs.load(f) for f in vs.request_files(config, "test", "main"))
    edges = size_edges(grouped)
    out = Path(args.out_dir) / "analysis"
    tables = defaultdict(list)
    for path in sorted(Path(args.preds_dir).glob("*/test.jsonl")):
        system = path.parent.name
        setting = " ".join(describe(system))
        predictions = {row["request_id"]: row for row in read_jsonl(path)}
        items = grouped_items(grouped, predictions)
        questions = [pair for pairs in items.values() for pair in pairs]
        tables["locate_count_bins"] += locate_rows(system, setting, questions, edges, taxonomy)
        tables["coral_state_confusion"] += state_rows(system, setting, questions)
        tables["coral_qa_genus"] += genus_rows(system, setting, questions)
        tables["expert_points"] += expert_rows(
            system, setting, config, point_requests, predictions, taxonomy, args.reps
        )
        print(system, flush=True)
    for name, rows in tables.items():
        write_csv(out / f"{name}.csv", rows)
    write_json(
        out / "analysis_run.json",
        dict(
            reps=args.reps,
            seed=SEED,
            min_n=MIN_N,
            count_bins=[b[2] for b in COUNT_BINS],
            box_size_tertile_edges=[round(e, 6) for e in edges],
        ),
    )


if __name__ == "__main__":
    main()
