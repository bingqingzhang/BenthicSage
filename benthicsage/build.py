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
"""Build Benthic-VLBench.

    python -m benthicsage.build <command> [--config configs/benchmark.yaml]

``records``: clean every source, convert its labels to CATAMI with the label maps, give every image one split and
write one record per image to ``<output_dir>/records/<source>.jsonl`` (needs the original source datasets; the
released dataset already contains the records). ``tasks``: turn the records into the six tasks with per-class caps
and write ``<output_dir>/tasks/<split>/<task>.json``. ``supplementary``, ``prompts``, ``single-task``, ``subsample``
and ``loso`` derive the request and training-set variants from the tasks (``benthicsage.variants``). ``verify``
checks every built file against the frozen sha256 in ``configs/frozen_build.json``; ``freeze`` rewrites that file.

Coordinates in records are normalized to 0-1000 (points ``[x, y]``, boxes ``[x1, y1, x2, y2]``).
"""

import argparse
import csv
import glob
import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from benthicsage.common import load_config, read_jsonl, sha256, write_json
from benthicsage.labels import load_taxonomy, split_chain


# coral_health_points must come after benthicnet and cots: its records reuse their images and splits.
SOURCES = ("benthicnet", "coralvqa", "coralscapes", "cots", "deepfish", "noaa", "coral_disease", "coral_health_points")
SPLITS = ("train", "val", "test")
STONY = ("Biota", "Cnidaria", "Corals", "Stony corals")


def stable_fraction(*parts):
    """A number in [0, 1) fixed by the text of ``parts``; used to split scene units reproducibly."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()
    return int(digest[:12], 16) / 16**12


def split_by_unit(unit, fractions, seed):
    value = stable_fraction(seed, unit)
    return "train" if value < fractions[0] else "val" if value < fractions[0] + fractions[1] else "test"


def norm_box(x1, y1, x2, y2, width, height):
    box = [round(1000 * x1 / width), round(1000 * y1 / height), round(1000 * x2 / width), round(1000 * y2 / height)]
    return [min(max(v, 0), 1000) for v in box]


class LabelMaps:
    """Source label -> (CATAMI code, state, role, countable) from ``label_maps/<source>.csv``."""

    def __init__(self, directory, taxonomy):
        self.taxonomy = taxonomy
        self.maps = {}
        for path in sorted(Path(directory).glob("*.csv")):
            with path.open(encoding="utf-8") as stream:
                self.maps[path.stem] = list(csv.DictReader(stream))

    def code(self, chain_text):
        return self.taxonomy.code(*split_chain(chain_text)) if chain_text else None

    def table(self, source):
        table = {}
        for row in self.maps[source]:
            table[row["source_label"]] = dict(
                code=self.code(row["catami"]),
                state=row.get("state") or None,
                role=row.get("role", "label"),
                countable=row.get("countable") == "yes",
            )
        return table

    def coralvqa(self):
        genus, alias, form = {}, {}, {}
        for row in self.maps["coralvqa"]:
            if row["kind"] == "genus":
                genus[row["source_label"]] = self.code(row["catami"])
            elif row["kind"] == "genus_alias":
                alias[row["source_label"]] = row["catami"]
            elif row["kind"] == "form":
                form[row["source_label"].casefold()] = self.code(row["catami"])
        return genus, alias, form


# --------------------------------------------------------------------------------------------------------------
# Sources. Each returns (records, summary). A record is one image.
# --------------------------------------------------------------------------------------------------------------


def benthicnet_licences(config):
    with open(config["sources"]["benthicnet"]["license_table"], encoding="latin-1") as stream:
        return {r["Dataset"].strip(): r["License"].strip() for r in csv.DictReader(stream)}


def benthicnet_states(config, taxonomy):
    """Point ids of stony-coral points that are bleached or dead, read from the raw BenthicNet annotations.

    Only labels that say "bleach" count as bleached (some Tasmanian sponge colours also carry the flag).
    """
    from benthicsage.labels import point_xy

    stony = taxonomy.code(*STONY)
    root = config["sources"]["benthicnet"]["root"]
    bleached, dead = set(), set()
    for split in SPLITS:
        for record in read_jsonl(root / f"annotations/{split}.jsonl"):
            for annotation in record.get("point_annotations", []):
                biota = (annotation.get("catami") or {}).get("biota") or ""
                if "Stony corals" not in biota:
                    continue
                xy = point_xy(annotation)
                if xy is None:
                    continue
                pid = f"{record['record_id']}@{xy[0]:.6f},{xy[1]:.6f}"
                if "bleach" in (annotation.get("original_label") or "").casefold():
                    bleached.add(pid)
                if annotation.get("dead"):
                    dead.add(pid)
    return bleached, dead, stony


def benthicnet_records(config, taxonomy):
    """BenthicNet images with their CATAMI point labels, from the point manifests (train, val and site-isolated test).

    A manifest image lists its points with reading-order number ``n``, 0-1000 coordinates, the CATAMI code ``gold``
    and its major and fine evaluation classes. Only datasets with a redistributable licence are kept.
    """
    cfg = config["sources"]["benthicnet"]
    licences = benthicnet_licences(config)
    bleached, dead, stony = benthicnet_states(config, taxonomy)
    records, summary = [], Counter()
    for split, key in (("train", "train_manifest"), ("val", "val_manifest"), ("test", "test_manifest")):
        for image in read_jsonl(cfg[key]):
            licence = licences.get(image["dataset"])
            if licence not in cfg["redistributable"]:
                summary[f"{split}_dropped_licence"] += 1
                continue
            points = []
            for p in image["points"]:
                state = None
                if taxonomy.is_ancestor(stony, p["gold"]) or p["gold"] == stony:
                    state = "bleached" if p["point_id"] in bleached else "dead" if p["point_id"] in dead else "alive"
                points.append(
                    dict(n=p["n"], x=p["x"], y=p["y"], code=p["gold"], major=p["major"], fine=p["fine"], state=state)
                )
            records.append(
                dict(
                    image_id=f"benthicnet:{image['image_id']}",
                    source="benthicnet",
                    image=f"benthicnet_pure/{image['image_path']}",
                    width=image["width"],
                    height=image["height"],
                    split=split,
                    scene=image["site"],
                    licence=licence,
                    points=points,
                )
            )
            summary[f"{split}_images"] += 1
            summary[f"{split}_points"] += len(points)
            summary[f"{split}_bleached_points"] += sum(p["state"] == "bleached" for p in points)
    return records, dict(summary)


def benthicnet_split_of_seaview(config):
    """Seaview quadrat id -> BenthicNet split (site-isolated), and Seaview site prefix -> splits."""
    from benthicsage.labels import site_split

    root = config["sources"]["benthicnet"]["root"]
    with (root / "annotations/index.csv").open(encoding="utf-8") as stream:
        index = list(csv.DictReader(stream))
    split_of = site_split(index)
    rename = dict(train="train", val="val", test_site_disjoint="test", test_shared="drop")
    by_image, by_site = {}, defaultdict(set)
    for row in index:
        if not row["dataset"].startswith("CatlinSeaview"):
            continue
        split = rename[split_of[row["record_id"]]]
        quadrat = Path(row["image_name"]).stem
        by_image[quadrat] = split
        by_site[quadrat[:5]].add(split)
    return by_image, by_site


REGION_V = (("top", r"upper|top"), ("bottom", r"bottom|lower"))
REGION_H = (("left", r"left"), ("right", r"right"))


def question_region(question):
    """(vertical, horizontal) part named by a CoralVQA position question; "mid" when it names none."""
    q = question.casefold()
    vertical = next((name for name, pattern in REGION_V if re.search(pattern, q)), "mid")
    horizontal = next((name for name, pattern in REGION_H if re.search(pattern, q)), "mid")
    return vertical, horizontal


def in_region(fx, fy, region):
    """Halves for top / bottom / left / right; the central 60% for mid."""
    vertical, horizontal = region
    ok_v = {"top": fy < 0.5, "bottom": fy >= 0.5, "mid": 0.2 <= fy <= 0.8}[vertical]
    ok_h = {"left": fx < 0.5, "right": fx >= 0.5, "mid": 0.2 <= fx <= 0.8}[horizontal]
    return ok_v and ok_h


def coralvqa_points(root):
    """Seaview point labels per CoralVQA image, as (x, y) in pixels and the label name."""
    points = defaultdict(list)
    for path in sorted((Path(root) / "annotations").glob("*.csv")):
        with path.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                points[row["quadratid"]].append((int(row["x"]), int(row["y"]), row["label_name"].casefold()))
    return points


def coralvqa_records(config, taxonomy, maps):
    cfg = config["sources"]["coralvqa"]
    genus_code, alias, form_code = maps.coralvqa()
    by_image, by_site = benthicnet_split_of_seaview(config)
    from PIL import Image

    data = json.loads((Path(cfg["root"]) / "CoralVQA.json").read_text(encoding="utf-8"))
    points, sizes = coralvqa_points(cfg["root"]), {}
    kept, summary = defaultdict(list), Counter()
    for row in data:
        if row["type"] not in cfg["types"]:
            continue
        answer = row["ground_truth"].strip().rstrip(".")
        question = row["question"].strip()
        if row["type"] == "coral position":
            answer = alias.get(answer, answer)
            if answer not in genus_code:
                summary["position_dropped_answer"] += 1
                continue
            if any(name.casefold() in question.casefold() for name in [*genus_code, *alias]):
                # e.g. "What is the position of the Pocillopora ...": the question gives the answer away.
                summary["position_dropped_genus_in_question"] += 1
                continue
            # Keep only answers backed by a Seaview point of that genus in the region the question names.
            image_points = points.get(row["image_id"])
            if not image_points:
                summary["position_dropped_no_points"] += 1
                continue
            if row["image_id"] not in sizes:
                with Image.open(Path(cfg["root"]) / "images" / row["image_id"]) as im:
                    sizes[row["image_id"]] = im.size
            width, height = sizes[row["image_id"]]
            region = question_region(question)
            if not any(
                answer.casefold() in label and in_region(x / width, y / height, region) for x, y, label in image_points
            ):
                summary["position_dropped_unsupported"] += 1
                continue
            item = dict(type="genus", question=question, genus=answer, code=genus_code[answer])
        else:
            code = form_code.get(answer.casefold())
            if code is None:
                summary["shape_dropped_answer"] += 1
                continue
            item = dict(type="form", question=question, code=code)
        kept[row["image_id"]].append(item)
    records = []
    for image_id, items in sorted(kept.items()):
        quadrat = Path(image_id).stem
        split = by_image.get(quadrat)
        if split is None:
            sites = by_site.get(quadrat[:5], set()) - {"drop"}
            split = (
                next(iter(sites)) if len(sites) == 1 else split_by_unit(quadrat[:5], (0.8, 0.1, 0.1), config["seed"])
            )
            summary["images_not_in_benthicnet"] += 1
        if split == "drop":
            summary["images_dropped_shared_test_site"] += 1
            continue
        path = Path(cfg["root"]) / "images" / image_id
        records.append(
            dict(
                image_id=f"coralvqa:{quadrat}",
                source="coralvqa",
                image=path.relative_to(config["media_root"]).as_posix(),
                split=split,
                scene=f"seaview:{quadrat[:5]}",
                licence=cfg["license"],
                vqa=items,
            )
        )
        summary[f"{split}_images"] += 1
        summary[f"{split}_questions"] += len(items)
    return records, dict(summary)


def components(mask, min_px):
    from scipy import ndimage

    labelled, n = ndimage.label(mask, structure=[[1, 1, 1], [1, 1, 1], [1, 1, 1]])
    if n == 0:
        return []
    sizes = ndimage.sum(mask, labelled, range(1, n + 1))
    boxes = ndimage.find_objects(labelled)
    return [(int(size), box) for size, box in zip(sizes, boxes) if size >= min_px]


def coralscapes_records(config, taxonomy, maps):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    cfg = config["sources"]["coralscapes"]
    root = Path(cfg["root"])
    id2label = {int(k): v for k, v in json.loads((root / "id2label.json").read_text()).items()}
    table = maps.table("coralscapes")
    image_dir = config["output_dir"] / "images/coralscapes"
    image_dir.mkdir(parents=True, exist_ok=True)
    rename = dict(train="train", validation="val", test="test")
    records, summary = [], Counter()
    for official, split in rename.items():
        for file in sorted(root.glob(f"data/{official}-*.parquet")):
            for k, row in enumerate(pq.read_table(file).to_pylist()):
                stem = f"{official}_{file.stem.split('-')[1]}_{k:04d}"
                raw = row["image"]["bytes"]
                suffix = Path(row["image"].get("path") or "x.png").suffix or ".png"
                path = image_dir / f"{stem}{suffix}"
                if not path.exists():
                    path.write_bytes(raw)
                label = np.array(Image.open(io.BytesIO(row["label"]["bytes"])))
                if label.ndim == 3:
                    label = label[..., 0]
                height, width = label.shape
                total = label.size
                values, counts = np.unique(label, return_counts=True)
                cover, ambiguous, unlabelled = Counter(), set(), 0
                regions = []
                for value, count in zip(values.tolist(), counts.tolist()):
                    name = id2label.get(value)
                    entry = table.get(name) if name else None
                    if entry is None or entry["role"] == "ignore":
                        unlabelled += count
                        continue
                    if entry["role"] == "ambiguous":
                        ambiguous.add(entry["code"])
                        continue
                    cover[entry["code"]] += count / total
                    countable, coral = entry["countable"], entry["state"] is not None
                    if not (countable or coral):
                        continue
                    min_px = cfg["min_component_px"] if countable else cfg["min_coral_px"]
                    for size, (rows, cols) in components(label == value, min_px):
                        regions.append(
                            dict(
                                box=norm_box(cols.start, rows.start, cols.stop, rows.stop, width, height),
                                code=entry["code"],
                                state=entry["state"],
                                countable=countable,
                                source_label=name,
                                px=size,
                            )
                        )
                records.append(
                    dict(
                        image_id=f"coralscapes:{stem}",
                        source="coralscapes",
                        image=path.relative_to(config["media_root"]).as_posix(),
                        width=width,
                        height=height,
                        split=split,
                        scene=f"coralscapes:{official}",
                        licence=cfg["license"],
                        cover={c: round(v, 5) for c, v in cover.items()},
                        ambiguous=sorted(a for a in ambiguous if a),
                        unlabelled=round(unlabelled / total, 4),
                        exhaustive=unlabelled / total <= cfg["max_unlabelled_frac"],
                        regions=regions,
                    )
                )
                summary[f"{split}_images"] += 1
                summary[f"{split}_regions"] += len(regions)
    return records, dict(summary)


def cots_video(split, stem):
    """Video group of a COTS frame name. The official splits share sequences, so frames are regrouped and re-split.

    Frame and time-of-day suffixes are dropped; GoPro files (GX010007) and dated captures group by file or day;
    "NNNN_outNNNNNNN" frames only carry a per-split folder number, so they group within their source split.
    """
    out = re.match(r"^(\d{4})_out\d+$", stem)
    if out:
        return f"out:{split}:{out[1]}"
    name = re.sub(r"^\d{4}_", "", stem)
    name = re.sub(r"_\d+$", "", name)
    name = re.sub(r"_\d{6}_\d{3}$", "", name)
    return re.sub(r"(\d{8})\d{6}_\d+$", r"\1", name)


def thin(frames, gap, cap, seed):
    """Frames of one clip at least ``gap`` source frames apart, at most ``cap`` of them, spread over the clip."""
    kept, last = [], None
    for frame in sorted(frames, key=lambda f: f["frame"]):
        if last is None or frame["frame"] - last >= gap:
            kept.append(frame)
            last = frame["frame"]
    if len(kept) > cap:
        step = len(kept) / cap
        kept = [kept[int(i * step)] for i in range(cap)]
    return kept


def spread(frames, cap):
    """At most ``cap`` frames, evenly spaced over the frames sorted by name (source frame order)."""
    frames = sorted(frames, key=lambda f: f["path"].name)
    if len(frames) <= cap:
        return frames
    step = len(frames) / cap
    return [frames[int(i * step)] for i in range(cap)]


def cots_frames(root, split):
    """Labelled frames of one COTS split as dicts with boxes in 0-1000; YOLO class 0 = COTS, 1 = SCAR."""
    names = {0: "COTS", 1: "SCAR"}
    frames = []
    if split == "test":
        coco = json.loads((root / "test/annotations/instances_test.json").read_text())
        categories = {c["id"]: c["name"] for c in coco["categories"]}
        boxes = defaultdict(list)
        for a in coco["annotations"]:
            boxes[a["image_id"]].append(a)
        for image in coco["images"]:
            stem = Path(image["file_name"]).stem
            w, h = image["width"], image["height"]
            found = sorted(glob.glob(str(root / "test/videos/*" / image["file_name"])))
            path = Path(found[0]) if found else root / "test/images" / image["file_name"]
            items = [
                dict(
                    label=categories[a["category_id"]],
                    box=norm_box(
                        a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3], w, h
                    ),
                )
                for a in boxes[image["id"]]
            ]
            frames.append(dict(path=path, video=cots_video(split, stem), width=w, height=h, boxes=items))
        return frames
    for label_file in sorted((root / split / "labels").glob("*.txt")):
        stem = label_file.stem
        image = root / split / "images" / f"{stem}.jpg"
        if not image.exists():
            continue
        items = []
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
            box = [round(1000 * v) for v in (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)]
            box = [min(max(v, 0), 1000) for v in box]
            if box[2] > box[0] and box[3] > box[1]:
                items.append(dict(label=names[c], box=box))
        frames.append(dict(path=image, video=cots_video(split, stem), boxes=items))
    return frames


def copy_resized(source, target, max_side, exif=False):
    """Copy an image into the dataset folder with its long side at most ``max_side``; returns the new size.

    ``exif``: turn the image upright by its EXIF orientation first (photos; video frames have none). The copy is
    saved without metadata.
    """
    from PIL import Image, ImageOps

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with Image.open(target) as im:
            return im.size
    with Image.open(source) as im:
        im.draft("RGB", (max_side, max_side))  # JPEG: decode at reduced scale, much faster for large frames
        if exif:
            im = ImageOps.exif_transpose(im)
        im = im.convert("RGB")
        im.info.clear()  # no EXIF / XMP (camera serial numbers, edit history) in the copy
        scale = max_side / max(im.size)
        if scale < 1:
            im = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
        im.save(target, quality=92)
        return im.size


def cots_split(video, config):
    """Split of a COTS video group; ``split_overrides`` moves named groups (two shooting days go to test)."""
    return config["sources"]["cots"].get("split_overrides", {}).get(video) or split_by_unit(
        video, (0.8, 0.1, 0.1), config["seed"]
    )


def cots_records(config, taxonomy, maps):
    cfg = config["sources"]["cots"]
    root = Path(cfg["root"])
    table = maps.table("cots")
    by_video = defaultdict(list)
    for official in SPLITS:
        for frame in cots_frames(root, official):
            by_video[frame["video"]].append(frame)
    records, summary = [], Counter(videos=len(by_video))
    for video, frames in sorted(by_video.items()):
        split = cots_split(video, config)
        boxed = [f for f in frames if f["boxes"]]
        kept = spread(boxed, cfg["max_frames_per_video"]) + spread(
            [f for f in frames if not f["boxes"]], cfg["empty_frames_per_video"]
        )
        summary[f"{split}_videos"] += 1
        summary[f"{split}_frames_seen"] += len(frames)
        for frame in kept:
            stem = frame["path"].stem
            copy = config["output_dir"] / "images/cots" / f"{stem}.jpg"
            width, height = copy_resized(frame["path"], copy, cfg["max_side"])
            regions = [
                dict(
                    box=b["box"],
                    code=table[b["label"]]["code"],
                    state=table[b["label"]]["state"],
                    countable=table[b["label"]]["countable"],
                    source_label=b["label"],
                )
                for b in frame["boxes"]
            ]
            records.append(
                dict(
                    image_id=f"cots:{stem}",
                    source="cots",
                    image=copy.relative_to(config["media_root"]).as_posix(),
                    width=width,
                    height=height,
                    split=split,
                    scene=f"cots:{video}",
                    licence=cfg["license"],
                    regions=regions,
                    exhaustive_codes=[table["COTS"]["code"]],
                )
            )
            summary[f"{split}_frames_kept"] += 1
            summary[f"{split}_cots_boxes"] += sum(r["source_label"] == "COTS" for r in regions)
            summary[f"{split}_scar_boxes"] += sum(r["source_label"] == "SCAR" for r in regions)
    return records, dict(summary)


def coral_disease_splits(rows, cfg, seed):
    """Shooting day -> split. Burst shots and the same colony share a day, so the day is the unit.

    Days in a seeded order: a day goes to test when every state it holds is still below ``test_min_share`` of that
    state's images (so a day does not add a state test already has enough of), then to val in the same way with
    ``val_min_share``; the rest train. Days in ``train_only_days`` stay in train.
    """
    by_day = defaultdict(Counter)
    for row in rows:
        by_day[row["shot_date"]][row["state"]] += 1
    total = Counter(row["state"] for row in rows)
    order = sorted(by_day, key=lambda day: stable_fraction(seed, "coral_disease", day))
    splits = {}
    skip = set(cfg["train_only_days"])
    for split, share in (("test", cfg["test_min_share"]), ("val", cfg["val_min_share"])):
        held = Counter()
        for day in order:
            if day in splits or day in skip:
                continue
            short = {s for s in total if held[s] < share * total[s]}
            if not short:
                break
            if set(by_day[day]) <= short:
                splits[day] = split
                held.update(by_day[day])
    return {day: splits.get(day, "train") for day in by_day}


def coral_disease_records(config, taxonomy, maps):
    """ReefVitals coral-disease close-ups: one colony each, with a CATAMI form and its disease state."""
    cfg = config["sources"]["coral_disease"]
    table = maps.table("coral_disease")
    rows = [row for row in read_jsonl(cfg["manifest"]) if row["keep"]]
    for row in rows:
        row["state"] = table[row["condition_id"]]["state"]
    split_of = coral_disease_splits(rows, cfg, config["seed"])
    records, summary = [], Counter()
    for row in rows:
        stem = row["image_id"].split(":", 1)[1]
        copy = config["output_dir"] / "images/coral_disease" / f"{stem}.jpg"
        width, height = copy_resized(config["media_root"] / row["image"], copy, cfg["max_side"], exif=True)
        split = split_of[row["shot_date"]]
        records.append(
            dict(
                image_id=row["image_id"],
                source="coral_disease",
                image=copy.relative_to(config["media_root"]).as_posix(),
                width=width,
                height=height,
                split=split,
                scene=f"coral_disease:{row['shot_date']}",
                licence=cfg["license"],
                patch=dict(code=row["catami_code"], state=row["state"]),
                shot_date=row["shot_date"],
                camera=row["camera"],
                location="unknown",
                photographer="unknown",
            )
        )
        summary[f"{split}_images"] += 1
        summary[f"{split}_{row['state']}"] += 1
    summary["shooting_days"] = len(split_of)
    return records, dict(summary)


def annotator_ids(rows):
    """Anonymous annotator ids (expert_01, expert_02, ...) in sorted order of the manifest's annotator field."""
    return {name: f"expert_{i:02d}" for i, name in enumerate(sorted({row["annotator"] for row in rows}), 1)}


def coral_health_points_records(config, taxonomy, maps):
    """ReefVitals expert points with coral states, on COTS frames and BenthicNet images.

    Each image is one record ``coral_health_points:<benchmark image id>``. Images already in Benthic-VLBench keep their
    image file (``same_image_as``); the expert points stay a separate point set. The split follows the image's group:
    the COTS shooting day (cots_video, with the overrides) or the BenthicNet site of the existing build. Images with
    more than ``max_points`` points keep a seeded sample of them, renumbered in their original order. Annotators are
    written as anonymous ids.
    """
    import random

    cfg = config["sources"]["coral_health_points"]
    existing, site_splits = {}, defaultdict(set)
    for source in ("benthicnet", "cots"):
        for record in read_jsonl(config["output_dir"] / "records" / f"{source}.jsonl"):
            existing[record["image_id"]] = record
            if source == "benthicnet":
                site_splits[record["scene"]].add(record["split"])
    rows = list(read_jsonl(cfg["manifest"]))
    anonymous = annotator_ids(rows)
    records, summary = [], Counter()
    for row in rows:
        bench_id = row["image_id"]
        if row["source"] == "cots":
            stem = bench_id.split(":", 1)[1]
            video = cots_video(row["source_record_id"].split("/")[0], stem)
            scene, split = f"cots:{video}", cots_split(video, config)
            name = stem
        else:
            scene = row["source_group_id"].removeprefix("benthicnet/")
            (split,) = site_splits[scene]  # the site must already be in the build, in one split
            name = bench_id.split(":", 1)[1].replace("/", "__")
        same = existing.get(bench_id)
        if same:
            assert same["split"] == split, f"{bench_id}: split {split} differs from the existing record"
            image, width, height = same["image"], same["width"], same["height"]
        else:
            copy = config["output_dir"] / "images/coral_health_points" / f"{name}.jpg"
            width, height = copy_resized(row["image"], copy, cfg["max_side"])
            image = copy.relative_to(config["media_root"]).as_posix()
        points = row["points"]
        if len(points) > cfg["max_points"]:
            keep = set(
                random.Random(f"{config['seed']}:coral_health_points:{bench_id}").sample(
                    range(len(points)), cfg["max_points"]
                )
            )
            points = [p for i, p in enumerate(points) if i in keep]
            summary["images_sampled_to_max_points"] += 1
        records.append(
            dict(
                image_id=f"coral_health_points:{bench_id}",
                source="coral_health_points",
                image=image,
                width=width,
                height=height,
                split=split,
                scene=scene,
                licence=cfg["license"] if row["source"] == "cots" else existing_licence(existing, scene, cfg),
                same_image_as=bench_id if same else None,
                annotator=anonymous[row["annotator"]],
                shot_date=row["shot_date"],
                location=row["location"],
                points=[
                    dict(
                        n=n,
                        x=p["x"],
                        y=p["y"],
                        code=p["code"],
                        major=p["major"],
                        fine=p["fine"],
                        state=p["state"],
                        state_code=p["state_catami"],
                    )
                    for n, p in enumerate(points, 1)
                ],
            )
        )
        summary[f"{split}_images"] += 1
        summary[f"{split}_points"] += len(points)
        for p in points:
            if p["state"]:
                summary[f"{split}_{p['state']}_points"] += 1
    summary["images_reusing_benchmark_image"] = sum(r["same_image_as"] is not None for r in records)
    return records, dict(summary)


def existing_licence(existing, scene, cfg):
    """BenthicNet images keep the licence of their dataset in the build (Catlin Seaview: CC BY 3.0)."""
    licences = {r["licence"] for r in existing.values() if r["source"] == "benthicnet" and r["scene"] == scene}
    return licences.pop() if len(licences) == 1 else cfg["license"]


def deepfish_records(config, taxonomy, maps):
    """Localization frames (fish counts) and segmentation frames (fish boxes), thinned within each clip."""
    import numpy as np
    from PIL import Image

    cfg = config["sources"]["deepfish"]
    root = Path(cfg["root"])
    fish = maps.table("deepfish")["fish"]["code"]
    rename = dict(train="train", val="val", test="test")
    records, summary = [], Counter()
    split_of_habitat = {}
    manifest = json.loads((root / cfg["split_manifest"]).read_text())
    for split, info in manifest["splits"].items():
        for habitat in info["habitats"]:
            split_of_habitat[habitat] = rename[split]
    # Counts: localization frames.
    by_clip = defaultdict(list)
    for split in SPLITS:
        with (root / cfg["localization_dir"] / f"{split}.csv").open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                frame = (
                    int(re.search(r"_f(\d+)$", row["source_frame"])[1])
                    if re.search(r"_f(\d+)$", row["source_frame"])
                    else 0
                )
                by_clip[row["parent_group_id"]].append(dict(row=row, frame=frame, split=split))
    for frames in by_clip.values():
        for f in thin(frames, cfg["min_frame_gap"], cfg["max_frames_per_clip"], config["seed"]):
            row = f["row"]
            path = root / row["image_path"]
            with Image.open(path) as im:
                width, height = im.size
            records.append(
                dict(
                    image_id=f"deepfish:{row['asset_id'].split(':')[1][:16]}",
                    source="deepfish",
                    image=path.relative_to(config["media_root"]).as_posix(),
                    width=width,
                    height=height,
                    split=f["split"],
                    scene=f"deepfish:{row['habitat_id']}",
                    licence=cfg["license"],
                    counts={fish: int(row["count"])},
                )
            )
            summary[f"{f['split']}_count_frames"] += 1
    # Boxes: segmentation frames, split by habitat as the localization frames are.
    seg_clips = defaultdict(list)
    with (root / "Segmentation/segmentation.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            habitat = str(row["habitats"])
            split = split_of_habitat.get(habitat)
            if split is None:
                summary["seg_unknown_habitat"] += 1
                continue
            match = re.match(r"^(?P<clip>.+)_f(?P<frame>\d+)$", row["frames"])
            seg_clips[match["clip"]].append(dict(row=row, frame=int(match["frame"]), split=split))
    for frames in seg_clips.values():
        for f in thin(frames, cfg["min_frame_gap"], cfg["max_frames_per_clip"], config["seed"]):
            row = f["row"]
            folder, name = row["ID"].split("/")
            path = root / "Segmentation/images" / folder / f"{name}.jpg"
            mask_path = root / "Segmentation/masks" / folder / f"{name}.png"
            if not path.exists() or not mask_path.exists():
                summary["seg_missing_files"] += 1
                continue
            mask = np.array(Image.open(mask_path))
            if mask.ndim == 3:
                mask = mask[..., 0]
            height, width = mask.shape
            regions = [
                dict(
                    box=norm_box(c.start, r.start, c.stop, r.stop, width, height),
                    code=fish,
                    state=None,
                    countable=True,
                    source_label="fish",
                    px=size,
                )
                for size, (r, c) in components(mask > 0, 200)
            ]
            records.append(
                dict(
                    image_id=f"deepfish:seg:{name}",
                    source="deepfish",
                    image=path.relative_to(config["media_root"]).as_posix(),
                    width=width,
                    height=height,
                    split=f["split"],
                    scene=f"deepfish:{row['habitats']}",
                    licence=cfg["license"],
                    regions=regions,
                    exhaustive_codes=[fish],
                )
            )
            summary[f"{f['split']}_seg_frames"] += 1
    return records, dict(summary)


NOAA_SITE = re.compile(r"^([A-Z]{3}-[A-Z]?\d+_\d{4})")


def noaa_site(name):
    match = NOAA_SITE.match(name)
    if match:
        return match[1]
    return re.split(r"IMG|_", name)[0] or name


def noaa_records(config, taxonomy, maps):
    from PIL import Image

    cfg = config["sources"]["noaa"]
    root = Path(cfg["root"])
    table = maps.table("noaa")
    records, summary = [], Counter()
    for official in SPLITS:
        for label in ("CORAL", "CORAL_BL"):
            for path in sorted((root / official / label).glob("*")):
                site = noaa_site(path.name)
                split = split_by_unit(site, cfg["split_fractions"], config["seed"])
                with Image.open(path) as im:
                    width, height = im.size
                records.append(
                    dict(
                        image_id=f"noaa:{path.stem}",
                        source="noaa",
                        image=path.relative_to(config["media_root"]).as_posix(),
                        width=width,
                        height=height,
                        split=split,
                        scene=f"noaa:{site}",
                        licence=cfg["license"],
                        patch=dict(code=table[label]["code"], state=table[label]["state"]),
                    )
                )
                summary[f"{split}_{label}"] += 1
    summary["sites"] = len({r["scene"] for r in records})
    return records, dict(summary)


def luminance(path):
    """Mean grey level (0-255) of an image, from a 256-pixel thumbnail."""
    from PIL import Image, ImageStat

    with Image.open(path) as im:
        im = im.convert("L")
        im.thumbnail((256, 256))
        return round(ImageStat.Stat(im).mean[0], 1)


def add_luminance(config, sources):
    """Write each image's mean grey level into its record; tasks leave out images too dark to see."""
    from concurrent.futures import ProcessPoolExecutor

    for source in sources:
        path = config["output_dir"] / "records" / f"{source}.jsonl"
        records = list(read_jsonl(path))
        todo = [r for r in records if "luminance" not in r]
        with ProcessPoolExecutor(16) as pool:
            values = pool.map(luminance, [config["media_root"] / r["image"] for r in todo], chunksize=64)
            for record, value in zip(todo, values):
                record["luminance"] = value
        with path.open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        dark = sum(r["luminance"] < config["tasks"]["min_luminance"] for r in records)
        print(source, f"luminance measured for {len(todo)}; {dark} below the limit", flush=True)


def build_records(config):
    taxonomy = load_taxonomy(config["taxonomy"])
    maps = LabelMaps(config["label_maps"], taxonomy)
    out = config["output_dir"] / "records"
    out.mkdir(parents=True, exist_ok=True)
    builders = dict(
        benthicnet=lambda: benthicnet_records(config, taxonomy),
        coralvqa=lambda: coralvqa_records(config, taxonomy, maps),
        coralscapes=lambda: coralscapes_records(config, taxonomy, maps),
        cots=lambda: cots_records(config, taxonomy, maps),
        deepfish=lambda: deepfish_records(config, taxonomy, maps),
        noaa=lambda: noaa_records(config, taxonomy, maps),
        coral_disease=lambda: coral_disease_records(config, taxonomy, maps),
        coral_health_points=lambda: coral_health_points_records(config, taxonomy, maps),
    )
    summary = {}
    sources = [s for s in SOURCES if s in (config.get("only") or SOURCES)]  # build order matters (SOURCES)
    for source in sources:
        records, summary[source] = builders[source]()
        check_scene_splits(records, summary[source])
        with (out / f"{source}.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(source, json.dumps(summary[source]), flush=True)
    add_luminance(config, sources)
    path = config["output_dir"] / "records_summary.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    write_json(path, {**previous, **summary})


def check_scene_splits(records, summary):
    """Every scene unit sits in one split (BenthicNet: its site; Coralscapes: the official split)."""
    splits = defaultdict(set)
    for record in records:
        splits[record["scene"]].add(record["split"])
    summary["scenes"] = len(splits)
    summary["scenes_in_several_splits"] = sum(len(s) > 1 for s in splits.values())


def built_files(config):
    """Relative name -> path of every frozen file: records, task files, supplementary requests and label maps."""
    out = config["output_dir"]
    return {
        **{f"records/{p.name}": p for p in sorted((out / "records").glob("*.jsonl"))},
        **{p.relative_to(out).as_posix(): p for p in sorted((out / "tasks").rglob("*.json*"))},
        **{p.relative_to(out).as_posix(): p for p in sorted((out / "supplementary").glob("*.json"))},
        **{f"label_maps/{p.name}": p for p in sorted(config["label_maps"].glob("*.csv"))},
    }


def freeze(config):
    """Write the sha256 of every built file and the build summaries to ``configs/frozen_build.json``."""
    out = config["output_dir"]
    frozen = dict(
        sha256={name: sha256(path) for name, path in built_files(config).items()},
        records=json.loads((out / "records_summary.json").read_text()),
        tasks=json.loads((out / "tasks_summary.json").read_text()),
    )
    write_json(config["frozen"], frozen)
    print(f"froze {len(frozen['sha256'])} files into {config['frozen']}")


def verify(config):
    """Check the built files against the frozen sha256; raises on any missing or different file."""
    frozen = json.loads(config["frozen"].read_text(encoding="utf-8"))["sha256"]
    files = built_files(config)
    missing = sorted(set(frozen) - set(files))
    different = sorted(name for name in frozen if name in files and sha256(files[name]) != frozen[name])
    if missing or different:
        raise ValueError(f"Not the frozen build: missing {missing}, different {different}")
    print(f"all {len(frozen)} frozen files match")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "command",
        choices=(
            "records",
            "luminance",
            "tasks",
            "supplementary",
            "prompts",
            "single-task",
            "subsample",
            "loso",
            "verify",
            "freeze",
        ),
    )
    parser.add_argument("--config", default=None, help="Default: configs/benchmark.yaml")
    parser.add_argument("--only", nargs="*", choices=SOURCES, help="records: rebuild only these sources")
    args = parser.parse_args()
    config = load_config(args.config) if args.config else load_config()
    config["only"] = args.only
    if args.command == "records":
        build_records(config)
    elif args.command == "luminance":
        add_luminance(config, args.only or SOURCES)
    elif args.command == "verify":
        verify(config)
    elif args.command == "freeze":
        freeze(config)
    elif args.command in ("prompts", "single-task", "subsample", "loso"):
        from benthicsage.variants import build_all

        build_all(config, args.command)
    elif args.command == "supplementary":
        from benthicsage.tasks import build_supplementary

        build_supplementary(config)
    else:
        from benthicsage.tasks import build_tasks

        build_tasks(config)


if __name__ == "__main__":
    main()
