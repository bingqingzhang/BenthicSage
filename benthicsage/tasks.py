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
"""Benthic-VLBench tasks from the image records.

Every candidate question carries a class key; ``balanced`` keeps at most ``cap`` questions per key in each split,
so common classes are cut down and rare ones are kept whole (class balance as far as the data allows). Each
output sample is sharegpt (``conversations`` + ``images``) plus a ``meta`` block that the scorer reads.

The test and val sets are kept small so that closed models can be evaluated at modest cost: when they are drawn,
images already chosen for another task, and images that can serve many tasks, go first, so one image carries several
questions. ``grouped.json`` then asks all questions about one image in a single request.
"""

import json
import random
from collections import Counter, defaultdict

from benthicsage import prompt as cp
from benthicsage.common import read_jsonl, write_json
from benthicsage.labels import load_taxonomy, major_level


TASKS = ("point_label", "habitat", "presence", "locate_count", "coral_state", "coral_qa")
SPLITS = ("train", "val", "test")
IMAGE = cp.IMAGE_PLACEHOLDER
COORDS = cp.COORDINATES
# Coral states: a separate field next to the CATAMI path, not part of CATAMI. Skeletal eroding band and brown band
# disease come only from the ReefVitals disease close-ups; predation only from ReefVitals (COTS feeding scars and
# expert points), and only in train.
STATES = ("alive", "bleached", "dead", "skeletal eroding band", "brown band disease", "predation")
STONY = ("Biota", "Cnidaria", "Corals", "Stony corals")


def sample(conversation_user, answer, image, meta):
    return dict(
        conversations=[
            {"from": "human", "value": IMAGE + conversation_user},
            {"from": "gpt", "value": json.dumps(answer, ensure_ascii=False)},
        ],
        images=[image],
        meta=meta,
    )


def ordered(items, seed, prefer=None):
    """Seeded random order; with ``prefer`` (item -> sort key), preferred items first and random within ties."""
    order = list(items)
    random.Random(seed).shuffle(order)
    return sorted(order, key=prefer) if prefer else order


def balanced(items, cap, seed, per_image=None, prefer=None):
    """At most ``cap`` items per class key, and at most ``per_image`` items per image, in a seeded random order."""
    order = ordered(items, seed, prefer)
    kept, per_class, per_img = [], Counter(), Counter()
    for item in order:
        key, image_id = item["meta"]["class"], item["meta"]["image_id"]
        if per_class[key] >= cap or (per_image and per_img[image_id] >= per_image):
            continue
        per_class[key] += 1
        per_img[image_id] += 1
        kept.append(item)
    return kept


def box_frac(box):
    return (box[2] - box[0]) * (box[3] - box[1]) / 1e6


def min_side(box):
    return min(box[2] - box[0], box[3] - box[1])


def paired(items, cap, seed, per_image=None, prefer=None):
    """Presence: for each queried class, as many "no" as "yes" (at most ``cap`` each); classes lacking either are dropped."""
    by_query = defaultdict(lambda: defaultdict(list))
    # The per-image limit goes first, so that pairing is the last step and "yes" and "no" stay equal.
    for item in balanced(items, 10**9, f"{seed}:image", per_image, prefer):
        by_query[item["meta"]["query"]][item["meta"]["gold"]].append(item)
    kept = []
    for query, answers in sorted(by_query.items()):
        k = min(cap, len(answers[True]), len(answers[False]))
        for answer in (True, False):
            kept.extend(ordered(answers[answer], f"{seed}:{query}:{answer}", prefer)[:k])
    return kept


def prompt_kind(item):
    """Coral condition prompt kind, used to balance states within each kind.

    A point (BenthicNet), a box (Coralscapes, COTS), the whole patch (NOAA), a disease close-up (ReefVitals) or an
    expert point (ReefVitals); the last two reuse the patch and point wording.
    """
    return item["meta"]["prompt"]


def round_robin(items, cap, seed, prefer=None):
    """Coral condition: ``cap`` items per state, taken from its sources in turn so that no source dominates a state."""
    by_state = defaultdict(lambda: defaultdict(list))
    for item in items:
        by_state[item["meta"]["gold"]["state"]][item["meta"]["source"]].append(item)
    kept = []
    for state, sources in sorted(by_state.items()):
        pools = []
        for source, pool in sorted(sources.items()):
            pools.append(ordered(pool, f"{seed}:{state}:{source}", prefer)[::-1])  # pop() takes from the end
        taken = 0
        while taken < cap and any(pools):
            for pool in pools:
                if pool and taken < cap:
                    kept.append(pool.pop())
                    taken += 1
    return kept


class Builder:
    def __init__(self, config):
        self.config = config
        self.cfg = config["tasks"]
        self.seed = config["seed"]
        self.tax = load_taxonomy(config["taxonomy"])
        self.majors = major_level(self.tax)
        self.records = defaultdict(list)
        for path in sorted((config["output_dir"] / "records").glob("*.jsonl")):
            for record in read_jsonl(path):
                # Images too dark to see are left out of every task.
                if record.get("luminance", 255) >= config["tasks"]["min_luminance"]:
                    self.records[record["source"]].append(record)
        self.reach = {r["image_id"]: self.tasks_served(r) for rs in self.records.values() for r in rs}
        self.chosen = defaultdict(set)  # split -> image ids already holding a question

    def tasks_served(self, record):
        """How many of the non-point tasks an image can serve; images serving many are drawn first for test and val."""
        source = record["source"]
        served = dict(
            benthicnet=1
            + (len(record.get("points", [])) >= 10)
            + any(p.get("state") for p in record.get("points", [])),
            coralscapes=4,
            cots=1 + any(r["state"] for r in record.get("regions", [])),
            deepfish=1,
            noaa=1,
            coralvqa=1,
            coral_disease=1,
            coral_health_points=1,
        )
        return served[source]

    def prefer(self, split):
        """Sort key for the small splits: images already chosen, then images serving more tasks; None for train."""
        if split == "train":
            return None
        chosen = self.chosen[split]
        return lambda item: (item["meta"]["image_id"] not in chosen, -self.reach[item["meta"]["image_id"]])

    def remember(self, result):
        for split, items in result.items():
            self.chosen[split].update(i["meta"]["image_id"] for i in items)
        return result

    def path(self, code):
        return cp.path_text(self.tax, code)

    def major_of(self, code):
        hits = [c for c in self.tax.lineage(code) if c in self.majors]
        return hits[0] if hits else None

    def meta(self, record, task, cls, gold, **extra):
        base = dict(task=task, source=record["source"], image_id=record["image_id"], split=record["split"])
        return {**base, "class": cls, "gold": gold, **extra}

    # ---------------------------------------------------------------- recognition

    def point_label(self):
        """Point requests on BenthicNet images; training images balanced by the rarest major group they hold."""
        freq = Counter(p["major"] for r in self.records["benthicnet"] if r["split"] == "train" for p in r["points"])
        freq.pop(None, None)
        out = defaultdict(list)
        for r in self.records["benthicnet"]:
            if not r["points"]:
                continue
            majors = {p["major"] for p in r["points"]} - {None}
            rarest = min(majors, key=lambda m: (freq[m], m)) if majors else None
            gold = {str(p["n"]): self.path(p["code"]) for p in r["points"]}
            item = dict(
                conversations=[
                    {"from": "human", "value": IMAGE + cp.user_text(r["points"])},
                    {"from": "gpt", "value": cp.answer_text(r["points"], lambda p: self.path(p["code"]))},
                ],
                images=[r["image"]],
                meta=self.meta(r, "point_label", rarest, gold),
            )
            out[r["split"]].append(item)
        cfg = self.cfg["point_label"]
        out["train"] = balanced(out["train"], cfg["train_images_per_class"], f"{self.seed}:point_label")
        # Test: a subset of the site-isolated BenthicNet test, drawn by the rarest fine class in each image so that
        # fine classes are covered, at most a few images per site (the whole pool is the supplementary point pool).
        # Val keeps all 1,000 val images.
        site_of = {r["image_id"]: r["scene"] for r in self.records["benthicnet"]}
        points_of = {r["image_id"]: r["points"] for r in self.records["benthicnet"] if r["split"] == "test"}
        fine_freq = Counter(p["fine"] or p["major"] for points in points_of.values() for p in points)
        for item in out["test"]:
            labels = {p["fine"] or p["major"] for p in points_of[item["meta"]["image_id"]]} - {None}
            item["meta"]["class"] = min(labels, key=lambda c: (fine_freq[c], c)) if labels else None
        self.point_test_pool = list(out["test"])  # every usable test image, for the supplementary point pool
        per_site, kept = Counter(), []
        for item in balanced(out["test"], cfg["test_images_per_class"], f"{self.seed}:point_label:test"):
            site = site_of[item["meta"]["image_id"]]
            if per_site[site] < cfg["test_images_per_site"]:
                per_site[site] += 1
                kept.append(item)
        out["test"] = kept
        # ReefVitals expert points: the expert point set of each image as one more request in the same format, every
        # image of every split (the expert test is small, so there is no per-group cap).
        for r in self.records["coral_health_points"]:
            gold = {str(p["n"]): self.path(p["code"]) for p in r["points"]}
            out[r["split"]].append(
                dict(
                    conversations=[
                        {"from": "human", "value": IMAGE + cp.user_text(r["points"])},
                        {"from": "gpt", "value": cp.answer_text(r["points"], lambda p: self.path(p["code"]))},
                    ],
                    images=[r["image"]],
                    meta=self.meta(r, "point_label", None, gold),
                )
            )
        return out

    def habitat(self):
        cfg = self.cfg["habitat"]
        out = defaultdict(list)
        prompt = (
            "Which CATAMI major group covers most of the seabed in this image? Choose a first-level Biota group, "
            "or hard or soft substrate. "
            'Return JSON {"catami": "<label path>"}.'
        )
        for r in self.records["benthicnet"]:
            if len(r["points"]) < cfg["min_points"]:
                continue
            share = Counter(p["major"] for p in r["points"])
            major, n = share.most_common(1)[0]
            if major is None:
                continue
            if n / len(r["points"]) >= cfg["min_share"]:
                out[r["split"]].append(
                    sample(prompt, {"catami": self.path(major)}, r["image"], self.meta(r, "habitat", major, major))
                )
        for r in self.records["coralscapes"]:
            share = Counter()
            for code, frac in r["cover"].items():
                major = self.major_of(code)
                if major:
                    share[major] += frac
            total = sum(share.values())
            if not total or 1 - r["unlabelled"] < 0.5:
                continue
            major, value = share.most_common(1)[0]
            if value / total >= cfg["min_share"]:
                out[r["split"]].append(
                    sample(prompt, {"catami": self.path(major)}, r["image"], self.meta(r, "habitat", major, major))
                )
        # Classes too rare to learn or to score are left out.
        train, test = (
            Counter(i["meta"]["class"] for i in out["train"]),
            Counter(i["meta"]["class"] for i in out["test"]),
        )
        keep = {c for c in train if train[c] >= cfg["min_train"] and test[c] >= cfg["min_test"]}
        return self.remember(
            {
                s: balanced(
                    [i for i in out[s] if i["meta"]["class"] in keep],
                    cfg["cap"][s],
                    f"{self.seed}:habitat:{s}",
                    prefer=self.prefer(s),
                )
                for s in SPLITS
            }
        )

    # ---------------------------------------------------------------- presence and localisation

    def query_nodes(self, code):
        """The node and its ancestors down to the major level: the levels a CATAMI-aware question may use."""
        lineage = self.tax.lineage(code)
        major = self.major_of(code)
        return lineage[lineage.index(major) :] if major else ()

    def presence(self):
        cfg = self.cfg["presence"]
        out = defaultdict(list)

        def ask(record, code, present):
            prompt = (
                f'Is there any CATAMI "{self.path(code)}" in this image, including every class below it? '
                'Return JSON {"present": true} or {"present": false}.'
            )
            return sample(
                prompt,
                {"present": present},
                record["image"],
                self.meta(record, "presence", f"{code}:{present}", present, query=code),
            )

        for r in self.records["benthicnet"]:
            count = Counter(p["major"] for p in r["points"])
            for major in sorted(self.majors):
                if count[major] >= cfg["min_points_present"]:
                    out[r["split"]].append(ask(r, major, True))
                elif count[major] == 0 and len(r["points"]) >= cfg["min_points_for_absence"]:
                    out[r["split"]].append(ask(r, major, False))
        frac = self.config["sources"]["coralscapes"]["min_present_frac"]
        nodes = {q for r in self.records["coralscapes"] for c in r["cover"] for q in self.query_nodes(c)}
        for r in self.records["coralscapes"]:
            present = {q for c, f in r["cover"].items() if f >= frac for q in self.query_nodes(c)}
            touched = {q for c in r["cover"] for q in self.tax.lineage(c)}
            for q in sorted(present):
                out[r["split"]].append(ask(r, q, True))
            if not r["exhaustive"]:
                continue
            for q in sorted(nodes - touched):
                # A coarse label in the image (such as "other animal" -> Biota) may hide the queried class.
                blocked = any(c == q or self.tax.is_ancestor(c, q) for c in [*r["cover"], *r["ambiguous"]])
                if not blocked:
                    out[r["split"]].append(ask(r, q, False))
        per_image = cfg["max_per_image"]
        return self.remember(
            {s: paired(out[s], cfg["cap"][s], f"{self.seed}:presence:{s}", per_image, self.prefer(s)) for s in SPLITS}
        )

    def locate_count(self):
        cfg = self.cfg["locate_count"]
        out = defaultdict(list)

        def boxes_prompt(code):
            return (
                f'Find every individual of CATAMI "{self.path(code)}" in this image. {COORDS} '
                'Return JSON {"count": <n>, "boxes": [[x1, y1, x2, y2], ...]}, boxes ordered left to right; '
                'if there is none, return {"count": 0, "boxes": []}.'
            )

        def count_prompt(code):
            return f'Count every individual of CATAMI "{self.path(code)}" in this image. Return JSON {{"count": <n>}}.'

        def add(record, code, boxes):
            boxes = sorted(boxes)
            zero = "zero" if not boxes else "some"
            answer = {"count": len(boxes), "boxes": boxes}
            meta = self.meta(record, "locate_count", f"{code}:{zero}", answer, query=code, kind="boxes")
            out[record["split"]].append(sample(boxes_prompt(code), answer, record["image"], meta))

        countable = defaultdict(set)
        for source in ("coralscapes", "cots", "deepfish"):
            for r in self.records[source]:
                for region in r.get("regions", []):
                    if region["countable"]:
                        countable[source].add(region["code"])
        for source in ("coralscapes", "cots", "deepfish"):
            for r in self.records[source]:
                if "regions" not in r:
                    continue
                if any(r_["countable"] and min_side(r_["box"]) < cfg["min_box_side"] for r_ in r["regions"]):
                    continue  # a tiny individual makes the count unreliable, so the image is not asked about at all
                by_code = defaultdict(list)
                for region in r["regions"]:
                    if region["countable"]:
                        by_code[region["code"]].append(region["box"])
                for code, boxes in by_code.items():
                    add(r, code, boxes)
                if source == "coralscapes":
                    if not r["exhaustive"]:
                        continue
                    absent = [
                        c
                        for c in sorted(countable[source] - set(by_code))
                        if c not in r["cover"]
                        and not any(a == c or self.tax.is_ancestor(a, c) for a in r["ambiguous"])
                    ]
                else:
                    absent = [c for c in r.get("exhaustive_codes", []) if c not in by_code]
                for code in absent:
                    add(r, code, [])
        for r in self.records["deepfish"]:
            for code, n in r.get("counts", {}).items():
                zero = "zero" if n == 0 else "some"
                meta = self.meta(r, "locate_count", f"{code}:{zero}:count", {"count": n}, query=code, kind="count")
                out[r["split"]].append(sample(count_prompt(code), {"count": n}, r["image"], meta))
        result = {}
        for s in SPLITS:
            cap = cfg["cap"][s]
            some = [i for i in out[s] if ":zero" not in i["meta"]["class"]]
            zero = [i for i in out[s] if ":zero" in i["meta"]["class"]]
            prefer = self.prefer(s)
            result[s] = balanced(some, cap, f"{self.seed}:locate:{s}", cfg["max_per_image"], prefer) + balanced(
                zero, max(1, round(cap * cfg["zero_share"])), f"{self.seed}:locate0:{s}", 1, prefer
            )
        return self.remember(result)

    # ---------------------------------------------------------------- condition and attributes

    def coral_state(self):
        cfg = self.cfg["coral_state"]
        out = defaultdict(list)
        ask = (
            f"Give its CATAMI label and its condition ({', '.join(STATES[:-1])} or {STATES[-1]}). "
            f'Return JSON {{"catami": "<label path>", "state": "<{"|".join(STATES)}>"}}.'
        )
        stony = self.tax.code(*STONY)
        train_only = set(cfg["train_only_prompts"])

        def add(record, prompt, code, state, kind):
            if kind in train_only and record["split"] != "train":
                return
            answer = {"catami": self.path(code), "state": state}
            meta = self.meta(record, "coral_state", f"{state}:{record['source']}", answer, prompt=kind)
            out[record["split"]].append(sample(prompt, answer, record["image"], meta))

        for r in self.records["benthicnet"]:
            for p in r["points"]:
                # BenthicNet "dead" coral is mostly algal matrix on old skeleton, so only alive and bleached are used.
                if p.get("state") in ("alive", "bleached"):
                    point = f"Look at the coral at point ({p['x']}, {p['y']}). {COORDS} {ask}"
                    add(r, point, p["code"], p["state"], "point")
        min_frac = cfg["min_region_frac"]
        for source in ("coralscapes", "cots"):
            for r in self.records[source]:
                for region in r.get("regions", []):
                    # Small boxes show a fragment of a colony or a scar too blurred to judge.
                    # COTS feeding scars (predation) are too few for val and test, so train only.
                    if region["state"] == "predation" and r["split"] != "train":
                        continue
                    if region["state"] and box_frac(region["box"]) >= min_frac:
                        box = ", ".join(map(str, region["box"]))
                        add(
                            r,
                            f"Look at the coral inside the box [{box}]. {COORDS} {ask}",
                            region["code"],
                            region["state"],
                            "box",
                        )
        for r in self.records["noaa"]:
            add(r, f"This image is a close-up of a coral. {ask}", r["patch"]["code"], r["patch"]["state"], "patch")
        for r in self.records["coral_disease"]:
            prompt = f"This image is a close-up of a coral. {ask}"
            add(r, prompt, r["patch"]["code"], r["patch"]["state"], "disease_closeup")
        for r in self.records["coral_health_points"]:
            for p in r["points"]:
                # Stony corals only, as for BenthicNet: no other source asks about soft corals or hydrocorals.
                code = p["state_code"]
                if p["state"] and (code == stony or self.tax.is_ancestor(stony, code)):
                    point = f"Look at the coral at point ({p['x']}, {p['y']}). {COORDS} {ask}"
                    add(r, point, code, p["state"], "expert_point")
        result = {}
        for s in SPLITS:
            prefer = self.prefer(s)
            pool = balanced(out[s], 10**9, f"{self.seed}:state:{s}", cfg["max_per_image"], prefer)
            # States are balanced within each prompt kind, so that the kind of prompt does not give the state away
            # ("dead" only ever comes with a box). Test and val: every state of a kind as large as its smallest.
            result[s] = []
            for kind in sorted({prompt_kind(i) for i in pool}):
                items = [i for i in pool if prompt_kind(i) == kind]
                sizes = Counter(i["meta"]["gold"]["state"] for i in items)
                cap = cfg["cap"]["train"] if s == "train" else min(cfg["cap"][s], *sizes.values())
                result[s] += round_robin(items, cap, f"{self.seed}:state:{s}:{kind}", prefer)
        return self.remember(result)

    def coral_qa(self):
        cfg = self.cfg["coral_qa"]
        out = defaultdict(list)
        for r in self.records["coralvqa"]:
            seen = set()
            for q in r["vqa"]:
                if q["type"] == "genus":
                    answer = {"genus": q["genus"], "catami": self.path(q["code"])}
                    prompt = q["question"] + ' Return JSON {"genus": "<genus>", "catami": "<label path>"}.'
                    cls = f"genus:{q['genus']}"
                else:
                    answer = {"catami": self.path(q["code"])}
                    prompt = (
                        q["question"] + ' Answer with the CATAMI growth form. Return JSON {"catami": "<label path>"}.'
                    )
                    cls = f"form:{q['code']}"
                if (cls, q["question"]) in seen:
                    continue
                seen.add((cls, q["question"]))
                out[r["split"]].append(
                    sample(prompt, answer, r["image"], self.meta(r, "coral_qa", cls, answer, qtype=q["type"]))
                )
        train, test = (
            Counter(i["meta"]["class"] for i in out["train"]),
            Counter(i["meta"]["class"] for i in out["test"]),
        )
        frequent = {k for k in train if train[k] >= cfg["min_answer_count"] and test[k] >= cfg["min_test"]}
        result = {}
        for s in SPLITS:
            items = [i for i in out[s] if i["meta"]["class"] in frequent]
            result[s] = balanced(items, cfg["cap"][s], f"{self.seed}:qa:{s}", 2, self.prefer(s))
        return self.remember(result)


GROUP_HEAD = "Answer every numbered question about this image. " + COORDS
GROUP_TAIL = (
    "Return one JSON object that maps each question number to that question's JSON answer, "
    'for example {"1": {...}, "2": {...}}.'
)


def question_text(item):
    """The question of a single-question sample, without the image placeholder and the coordinate sentence."""
    text = item["conversations"][0]["value"].removeprefix(IMAGE)
    return " ".join(text.replace(COORDS, " ").split())


def grouped(items, max_questions, seed):
    """One sample per image (several when it has more than ``max_questions``): numbered questions, one JSON answer.

    Point labelling is left out: it already asks about many points of one image in one request.
    """
    by_image = defaultdict(list)
    for item in items:
        by_image[(item["images"][0], item["meta"]["image_id"])].append(item)
    rng = random.Random(seed)
    samples = []
    for (image, image_id), questions in sorted(by_image.items()):
        rng.shuffle(questions)
        for k, start in enumerate(range(0, len(questions), max_questions)):
            chunk = questions[start : start + max_questions]
            listing = "\n".join(f"{n}. {question_text(q)}" for n, q in enumerate(chunk, 1))
            answer = {str(n): json.loads(q["conversations"][1]["value"]) for n, q in enumerate(chunk, 1)}
            samples.append(
                dict(
                    conversations=[
                        {"from": "human", "value": f"{IMAGE}{GROUP_HEAD}\n{listing}\n{GROUP_TAIL}"},
                        {"from": "gpt", "value": json.dumps(answer, ensure_ascii=False)},
                    ],
                    images=[image],
                    meta=dict(
                        request_id=f"group:{image_id}:{k}", image_id=image_id, questions=[q["meta"] for q in chunk]
                    ),
                )
            )
    return samples


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False) + "\n", encoding="utf-8")


def build_tasks(config):
    builder = Builder(config)
    out = config["output_dir"] / "tasks"
    summary, by_split = {}, defaultdict(dict)
    for task in TASKS:
        splits = getattr(builder, task)()
        summary[task] = {}
        for split in SPLITS:
            rows = splits.get(split, [])
            if task == "point_label":
                for row in rows:
                    row["meta"]["request_id"] = f"point:{row['meta']['image_id']}"
            by_split[split][task] = rows
            write(out / split / f"{task}.json", rows)
            classes = Counter(r["meta"]["class"] for r in rows)
            summary[task][split] = dict(
                questions=len(rows),
                images=len({r["meta"]["image_id"] for r in rows}),
                sources=dict(Counter(r["meta"]["source"] for r in rows)),
                classes=len(classes),
                largest_class=classes.most_common(1)[0][1] if classes else 0,
                smallest_class=min(classes.values()) if classes else 0,
            )
        print(task, json.dumps(summary[task]), flush=True)
    max_questions = config["tasks"]["max_questions_per_request"]
    for split in SPLITS:
        other = [r for task in TASKS if task != "point_label" for r in by_split[split][task]]
        groups = grouped(other, max_questions, f"{config['seed']}:group:{split}")
        write(out / split / "grouped.json", groups)
        summary[f"grouped_{split}"] = dict(
            requests=len(groups),
            point_label_requests=len(by_split[split]["point_label"]),
            questions=len(other),
            questions_per_request=round(len(other) / max(len(groups), 1), 2),
        )
    # Training and val (for val loss) mix the point requests with the grouped requests, the two formats the test
    # uses. LlamaFactory loads these files with Arrow, which cannot hold the mixed-type meta blocks; they go to a
    # sidecar in the same order. The _imgnl copies add the newline InternVL's chat template puts after the image.
    for split in ("train", "val"):
        rows = by_split[split]["point_label"] + json.loads((out / split / "grouped.json").read_text())
        random.Random(f"{config['seed']}:mix" + ("" if split == "train" else f":{split}")).shuffle(rows)
        plain = [dict(conversations=r["conversations"], images=r["images"]) for r in rows]
        write(out / split / "all.json", plain)
        write(out / split / "all_imgnl.json", [cp.with_image_newline(r) for r in plain])
        with (out / split / "all_meta.jsonl").open("w", encoding="utf-8") as stream:
            for r in rows:
                stream.write(json.dumps(r["meta"], ensure_ascii=False) + "\n")
        if split == "train":
            train = rows
    summary["train_all"] = len(train)
    write_json(config["output_dir"] / "tasks_summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k.startswith(("grouped", "train_all"))}), flush=True)


def build_supplementary(config):
    """Request files of the supplementary experiments, next to the tasks.

    - ``single.json``: the test questions of the grouped tasks, one per request, in the grouped format.
    - ``point_label_pool.json``: point requests for every usable image of the site-isolated BenthicNet test, of
      which ``tasks/test/point_label.json`` is a subset with the same request ids.
    """
    tasks = config["output_dir"] / "tasks" / "test"
    out = config["output_dir"] / "supplementary"
    questions = [
        r for task in TASKS if task != "point_label" for r in json.loads((tasks / f"{task}.json").read_text())
    ]
    single = grouped(questions, 1, f"{config['seed']}:single:test")
    write(out / "single.json", single)
    builder = Builder(config)
    builder.point_label()
    pool = builder.point_test_pool
    for row in pool:
        row["meta"]["request_id"] = f"point:{row['meta']['image_id']}"
    # The pool is BenthicNet only; the ReefVitals expert test requests are not part of it.
    subset = {
        r["meta"]["request_id"]
        for r in json.loads((tasks / "point_label.json").read_text())
        if r["meta"]["source"] == "benthicnet"
    }
    if not subset <= {r["meta"]["request_id"] for r in pool}:
        raise ValueError("The test point requests are not a subset of the pool")
    write(out / "point_label_pool.json", pool)
    print(f"single: {len(single)} requests; point pool: {len(pool)} images ({len(subset)} in the test subset)")
