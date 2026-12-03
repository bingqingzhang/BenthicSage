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
"""Request and training-set variants of the Benthic-VLBench tasks, for the ablations.

Run through ``python -m benthicsage.build <command>``; every output is derived from the task files, so it is
deterministic and checked by the frozen sha256.

- ``prompts``: ``tasks/<val|test>/prompts/{z1,z2}.json``. Z1 adds the label space of each task a request asks about
  (the CATAMI paths a gold answer can take, defined by the task, not collected from test answers) and the answer
  format; Z2 adds one text-only training example per task. ``prefix()`` builds the text that goes before the
  request text (``benthicsage.infer --prompt-variant``).
- ``single-task``: ``tasks/<train|val>/single_task/<task>.json``, one task's questions only, grouped per image in the
  same request format.
- ``subsample``: ``tasks/train/frac<10|25|50>/all.json`` (+ ``all_imgnl.json``): the training mix restricted to a
  share of the training images, nested (10 within 25 within 50), so every task keeps its share.
- ``loso``: ``tasks/<train|val>/loso_<source>/all.json``: the mixes without one source.
"""

import json
import random

from benthicsage import prompt as cp
from benthicsage.build import stable_fraction
from benthicsage.common import read_jsonl
from benthicsage.labels import load_levels, load_taxonomy
from benthicsage.tasks import STATES, TASKS, grouped, question_text, write


FRACTIONS = (10, 25, 50)
LOSO_SOURCES = ("coralscapes", "noaa", "deepfish")  # each task keeps another source
STONY = ("Biota", "Cnidaria", "Corals", "Stony corals")
INTRO = "Reference for this request: the CATAMI label paths that the answers may use, written in full from the top."
# What each task's section of the reference says before its list (and its example in Z2).
HEADINGS = dict(
    point_label="Questions about numbered points: label each point with one of these CATAMI paths.",
    habitat="Questions about the major group covering most of the seabed: answer with one of these CATAMI paths.",
    presence="Questions asking whether a CATAMI class is present: these are the classes that may be asked about.",
    locate_count="Questions asking to find or count individuals: these are the classes that may be asked about.",
    coral_state=f"Questions about one coral: give one of these CATAMI paths and one condition ({', '.join(STATES)}).",
    coral_qa="Questions about the coral genus at a position: answer with one of these genera and CATAMI paths.",
)


def task_rows(config, split, task):
    return json.loads((config["output_dir"] / "tasks" / split / f"{task}.json").read_text(encoding="utf-8"))


def plain(rows):
    return [dict(conversations=r["conversations"], images=r["images"]) for r in rows]


# ------------------------------------------------------------------------------------------- prompt variants


def label_spaces(config):
    """Task -> sorted CATAMI paths (coral_qa: genera, then paths). Defined by the levels and the training questions."""
    tax = load_taxonomy(config["taxonomy"])
    levels = load_levels(config["levels"])

    def path(code):
        return cp.path_text(tax, code)

    stony = tax.code(*STONY)
    corals = tax.by_code[stony]["parent"]
    coral_nodes = {corals, stony} | {n["code"] for n in tax.nodes if tax.is_ancestor(stony, n["code"])}
    train = {task: task_rows(config, "train", task) for task in TASKS}
    genera = sorted({r["meta"]["gold"]["genus"] for r in train["coral_qa"]})
    return dict(
        # Point labels are scored at the major and the fine level, so these two layers are the label space.
        point_label=sorted(path(c) for c in levels["major"] | levels["benthicnet"]),
        habitat=sorted(path(c) for c in levels["major"]),
        presence=sorted({path(r["meta"]["query"]) for r in train["presence"]}),
        locate_count=sorted({path(r["meta"]["query"]) for r in train["locate_count"]}),
        coral_state=sorted(path(c) for c in coral_nodes),
        coral_qa=genera + sorted({r["meta"]["gold"]["catami"] for r in train["coral_qa"]}),
    )


def example(config, task):
    """One training question of the task and its answer, text only (no image), the same for every model."""
    rows = task_rows(config, "train", task)
    if task == "point_label":
        rows = [r for r in rows if len(r["meta"]["gold"]) <= 4]
    row = random.Random(f"{config['seed']}:prompt_example:{task}").choice(rows)
    text = row["conversations"][0]["value"].removeprefix(cp.IMAGE_PLACEHOLDER)
    question = text if task == "point_label" else question_text(row)
    return question, row["conversations"][1]["value"]


def build_prompts(config):
    spaces = label_spaces(config)
    sections = {}
    for task in TASKS:
        if task == "coral_qa":
            genera = [g for g in spaces[task] if " > " not in g]
            paths = [p for p in spaces[task] if " > " in p]
            body = "Genera: " + ", ".join(genera) + "\n" + "\n".join(f"- {p}" for p in paths)
        else:
            body = "\n".join(f"- {p}" for p in spaces[task])
        sections[task] = f"{HEADINGS[task]}\n{body}"
    z1 = dict(variant="z1", intro=INTRO, sections=sections, label_spaces=spaces)
    examples = {}
    for task in TASKS:
        question, answer = example(config, task)
        examples[task] = f"Example without the image. Question: {question}\nAnswer: {answer}"
    z2 = dict(z1, variant="z2", examples=examples)
    for split in ("val", "test"):
        for prompt in (z1, z2):
            write(config["output_dir"] / "tasks" / split / "prompts" / f"{prompt['variant']}.json", prompt)
    print(json.dumps({task: len(paths) for task, paths in spaces.items()}))


def request_tasks(record):
    """The tasks a request asks about, in TASKS order."""
    meta = record["meta"]
    asked = {q["task"] for q in meta["questions"]} if "questions" in meta else {meta["task"]}
    return [task for task in TASKS if task in asked]


def prefix(prompt, record):
    """The reference text placed before the request text: only the sections of the tasks the request asks about."""
    parts = [prompt["intro"]]
    for task in request_tasks(record):
        parts.append(prompt["sections"][task])
        if prompt["variant"] == "z2":
            parts.append(prompt["examples"][task])
    return "\n\n".join(parts) + "\n\n"


# ------------------------------------------------------------------------------------------------ single task


def build_single_task(config):
    max_questions = config["tasks"]["max_questions_per_request"]
    for split in ("train", "val"):
        for task in TASKS:
            rows = task_rows(config, split, task)
            if task != "point_label":
                rows = grouped(rows, max_questions, f"{config['seed']}:single_task:{task}:{split}")
            random.Random(f"{config['seed']}:single_task_mix:{task}:{split}").shuffle(rows)
            write(config["output_dir"] / "tasks" / split / "single_task" / f"{task}.json", plain(rows))
            print(split, task, len(rows), "requests", flush=True)


# ------------------------------------------------------------------------------- data share, left-out source


def mix(config, split):
    """The frozen training or val mix with its meta sidecar, row for row."""
    tasks = config["output_dir"] / "tasks" / split
    rows = json.loads((tasks / "all.json").read_text(encoding="utf-8"))
    metas = list(read_jsonl(tasks / "all_meta.jsonl"))
    assert len(rows) == len(metas), f"{split}: all.json and all_meta.jsonl differ in length"
    return rows, metas


def build_subsample(config):
    """Training images kept when their seeded fraction is below the share: nested shares, the same for every model."""
    rows, _ = mix(config, "train")
    images = sorted({r["images"][0] for r in rows})
    for frac in FRACTIONS:
        keep = {i for i in images if stable_fraction(config["seed"], "subsample", i) < frac / 100}
        kept = [r for r in rows if r["images"][0] in keep]
        out = config["output_dir"] / "tasks" / "train" / f"frac{frac}"
        write(out / "all.json", kept)
        write(out / "all_imgnl.json", [cp.with_image_newline(r) for r in kept])
        print(f"frac{frac}: {len(keep)} of {len(images)} images, {len(kept)} of {len(rows)} requests", flush=True)


def source_of(meta):
    sources = {q["source"] for q in meta["questions"]} if "questions" in meta else {meta["source"]}
    (source,) = sources  # a request is about one image, so about one source
    return source


def build_loso(config):
    for split in ("train", "val"):
        rows, metas = mix(config, split)
        for source in LOSO_SOURCES:
            kept = [r for r, m in zip(rows, metas) if source_of(m) != source]
            write(config["output_dir"] / "tasks" / split / f"loso_{source}" / "all.json", kept)
            print(f"{split} loso_{source}: {len(kept)} of {len(rows)} requests", flush=True)


def build_all(config, command):
    dict(prompts=build_prompts, **{"single-task": build_single_task}, subsample=build_subsample, loso=build_loso)[
        command
    ](config)
