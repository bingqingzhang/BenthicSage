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
"""Site cover, and point labels by region and by seen / unseen survey, on the whole site-isolated test pool.

Reads ``<preds-dir>/<system>/test-pool.jsonl`` (point requests for every usable image of the site-isolated BenthicNet
test, supplementary/point_label_pool.json). No GPU.

Cover: for each site and class, cover = points labelled with the class / all points of the site, from the reference
labels and from the predictions (missing or invalid answers count for no class, so they stay in the denominator).
Per class across sites: Pearson r, mean absolute error and mean bias in percentage points, each with a 95% interval
from resampling sites; the "same everywhere" reference predicts each site with the mean training-site cover. Major
groups are all reported (present in fewer than MIN_SITES sites: descriptive only); fine classes only when they hold
at least FINE_MIN_POINTS reference points in at least FINE_MIN_SITES sites. The references are the surveys' own labels, not an expert re-labelling.

Regions: point-label accuracy and macro-F1 (frozen class sets) per region and for surveys seen / not seen in
training, with site-resampled intervals; groups with fewer than MIN_SITES sites are marked descriptive. Regions come
from the survey's mean coordinates by REGION_RULE, fixed in advance and listed in ``configs/survey_regions.csv``.

Writes into ``--out-dir`` (results/test): site_cover.csv, cover_summary.csv, analysis/by_region.csv,
analysis/by_survey_seen.csv.

    python -m benthicsage.cover --preds-dir predictions --out-dir results/test
"""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from benthicsage import point_score as cs
from benthicsage import score as vs
from benthicsage.common import load_config, read_jsonl
from benthicsage.labels import load_taxonomy


SEED = 20261123
FINE_MIN_POINTS, FINE_MIN_SITES = 100, 10
MIN_SITES = 5
# The rule that assigned each survey in configs/survey_regions.csv to a region.
REGION_RULE = (
    "lon 110-160 and lat <= -10: Temperate Australia if lat < -28 else Tropical Australia; lon 40-100: Indian Ocean; "
    "lon -100 to 40: Atlantic and Central America; lat > 45: Temperate NE Pacific; else Tropical Pacific islands"
)


def region(lat, lon):
    """REGION_RULE (by coordinates only; survey names are not used, e.g. Samoa_2017 lies in the Marianas)."""
    if 110 <= lon <= 160 and lat <= -10:
        return "Temperate Australia" if lat < -28 else "Tropical Australia"
    if 40 <= lon < 100:
        return "Indian Ocean"
    if -100 < lon < 40:
        return "Atlantic and Central America"
    if lat > 45:
        return "Temperate NE Pacific"
    return "Tropical Pacific islands"


def survey_of(scene):
    return scene.split("/")[0]


def read_regions(path):
    """Survey -> its row in survey_regions.csv (mean lat, mean lon over its images, and region by REGION_RULE)."""
    with Path(path).open(encoding="utf-8") as stream:
        lines = [line for line in stream if not line.startswith("#")]
    return {r["survey"]: r for r in csv.DictReader(lines)}


def cover_shares(table):
    """(reference, predicted) cover per site and class of one level table, and the class list."""
    confusion = table["confusion"]  # site x gold x predicted
    size = np.maximum(confusion.sum((1, 2)), 1)[:, None]
    return confusion.sum(2) / size, confusion.sum(1) / size, table["classes"]


def class_stats(ref, pred, draws):
    """Pearson r, MAE and bias (percentage points) over sites, with intervals over site resamples ``draws``."""

    def compute(r, p):
        d = (p - r) * 100
        rc, pc = r - r.mean(-1, keepdims=True), p - p.mean(-1, keepdims=True)
        denom = np.sqrt((rc**2).sum(-1) * (pc**2).sum(-1))
        with np.errstate(invalid="ignore", divide="ignore"):
            corr = np.where(denom > 0, (rc * pc).sum(-1) / denom, np.nan)
        return corr, np.abs(d).mean(-1), d.mean(-1)

    point = compute(ref, pred)
    boot = compute(ref[draws], pred[draws])
    out = {}
    for name, value, values in zip(("r", "mae_pp", "bias_pp"), point, boot):
        low, high = np.nanpercentile(values, [2.5, 97.5]) if not np.isnan(values).all() else (np.nan, np.nan)
        out |= {name: value, f"{name}_low": low, f"{name}_high": high}
    return out


def r4(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else round(float(value), 4)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Default: configs/benchmark.yaml")
    parser.add_argument("--preds-dir", required=True)
    parser.add_argument("--out-dir", required=True, help="results/test")
    parser.add_argument("--reps", type=int, default=10000)
    args = parser.parse_args()

    config = load_config(args.config) if args.config else load_config()
    taxonomy = load_taxonomy(config["taxonomy"])
    levels, macro = vs.point_levels(config)
    level_spec = {"major": ("major", levels["major"]), "fine": ("fine", levels["benthicnet"])}
    records = list(read_jsonl(config["output_dir"] / "records" / "benthicnet.jsonl"))
    regions = read_regions(config["survey_regions"])
    seen = {survey_of(r["scene"]) for r in records if r["split"] == "train"}

    def names(code):
        return " > ".join(taxonomy.chain(code)[1:]) if code in taxonomy.by_code else code

    # "Same everywhere" reference: mean training-site cover of each class.
    train_cover = {}
    for name, (key, _level) in level_spec.items():
        sites = defaultdict(Counter)
        for r in records:
            if r["split"] == "train":
                for p in r["points"]:
                    sites[r["scene"]]["_n"] += 1
                    if p[key]:
                        sites[r["scene"]][p[key]] += 1
        train_cover[name] = {
            c: np.mean([s[c] / s["_n"] for s in sites.values()]) for c in {c for s in sites.values() for c in s}
        }

    pool = vs.load(vs.request_files(config, "test", "pool")[0])
    out = Path(args.out_dir)
    site_rows, summary_rows, region_rows, seen_rows = [], [], [], []
    for path in sorted(Path(args.preds_dir).glob("*/test-pool.jsonl")):
        system = path.parent.name
        predictions = {row["request_id"]: row for row in read_jsonl(path)}
        manifest, preds = vs.point_manifest(config, pool, predictions)
        points = cs.point_records(taxonomy, manifest, preds)[0]
        n_sites, (table,) = cs.site_tables(taxonomy, [points], level_spec, levels["major"])
        site_names = sorted({p["site"] for p in points})
        points_per_site = Counter(p["site"] for p in points)
        rng = np.random.default_rng(SEED)
        draws = rng.integers(0, n_sites, (args.reps, n_sites))

        # Cover
        for name in ("major", "fine"):
            ref, pred, classes = cover_shares(table[name])
            for i, c in enumerate(classes):
                if c == cs.ERROR:
                    continue
                if name == "fine":
                    gold_points = table[name]["confusion"][:, i, :].sum(1)
                    if gold_points.sum() < FINE_MIN_POINTS or (gold_points > 0).sum() < FINE_MIN_SITES:
                        continue
                for k, site in enumerate(site_names):
                    site_rows.append(
                        dict(
                            system=system,
                            level=name,
                            site=site,
                            survey=survey_of(site),
                            points=points_per_site[site],
                            catami=names(c),
                            reference=r4(ref[k, i]),
                            predicted=r4(pred[k, i]),
                        )
                    )
                found = class_stats(ref[:, i], pred[:, i], draws)
                baseline = train_cover[name].get(c, 0.0)
                summary_rows.append(
                    dict(
                        system=system,
                        level=name,
                        catami=names(c),
                        sites=n_sites,
                        sites_present=int((ref[:, i] > 0).sum()),
                        mean_reference_pp=r4(ref[:, i].mean() * 100),
                        **{k: r4(v) for k, v in found.items()},
                        same_everywhere_mae_pp=r4(np.abs(baseline - ref[:, i]).mean() * 100),
                        descriptive_only=bool((ref[:, i] > 0).sum() < MIN_SITES),
                    )
                )

        # Regions and seen / unseen surveys
        for group_by, key_of, rows in (
            ("region", lambda site: regions[survey_of(site)]["region"], region_rows),
            ("survey_seen", lambda site: "seen" if survey_of(site) in seen else "not seen", seen_rows),
        ):
            for group in sorted({key_of(s) for s in site_names}):
                subset = [p for p in points if key_of(p["site"]) == group]
                k_sites, (sub,) = cs.site_tables(taxonomy, [subset], level_spec, levels["major"])
                estimate = cs.table_metrics(sub, np.ones(k_sites), names, macro)
                sub_draws = np.random.default_rng(SEED).integers(0, k_sites, (args.reps, k_sites))
                boots = defaultdict(list)
                for d in sub_draws:
                    m = cs.table_metrics(sub, np.bincount(d, minlength=k_sites).astype(float), names, macro)
                    for metric in ("major_accuracy", "fine_accuracy", "major_macro_f1", "fine_macro_f1"):
                        boots[metric].append(np.nan if m[metric] is None else m[metric])
                for metric in ("major_accuracy", "fine_accuracy", "major_macro_f1", "fine_macro_f1"):
                    values = np.array(boots[metric])
                    low, high = np.nanpercentile(values, [2.5, 97.5]) if not np.isnan(values).all() else (None, None)
                    rows.append(
                        dict(
                            system=system,
                            group_by=group_by,
                            group=group,
                            sites=k_sites,
                            images=len({p["image_id"] for p in subset}),
                            points=len(subset),
                            metric=metric,
                            estimate=r4(estimate[metric]),
                            ci_low=r4(low),
                            ci_high=r4(high),
                            descriptive_only=k_sites < MIN_SITES,
                        )
                    )
        print(system, f"{n_sites} sites, {len(points)} points", flush=True)

    write_csv(out / "site_cover.csv", site_rows)
    write_csv(out / "cover_summary.csv", summary_rows)
    write_csv(out / "analysis" / "by_region.csv", region_rows)
    write_csv(out / "analysis" / "by_survey_seen.csv", seen_rows)


if __name__ == "__main__":
    main()
