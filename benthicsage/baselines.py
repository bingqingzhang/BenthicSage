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
"""Reference predictions for Benthic-VLBench: random and question-only.

Both are built from the training split only and written as ordinary prediction files, so they are scored and
resampled exactly like the models.

- ``random``: every answer drawn uniformly from the answers of that task (and field) seen in training; presence is a
  coin flip. Boxes are never guessed, so its box F1 is 0.
- ``question-only``: the most common training answer for what the question text reveals without the image: the
  queried class for presence, the queried class and question kind for counting, the prompt kind (patch, point or
  box) for coral condition, the question wording for coral genus, and nothing for point labels and habitat (one
  wording each). Boxes are never guessed. Ties go to the first answer in sorted order.

    python -m benthicsage.baselines --out-dir predictions [--split test]
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from benthicsage.common import load_config
from benthicsage.labels import load_taxonomy


SEED = 20261014
QUESTION = re.compile(r"^(\d+)\. (.*?)(?: Return JSON .*)?$")


def questions(record):
    """(question meta, question text without its answer format) for each numbered question of a grouped request."""
    texts = {}
    for line in record["conversations"][0]["value"].split("\n"):
        match = QUESTION.match(line)
        if match:
            texts[int(match.group(1))] = match.group(2)
    return [(meta, texts[n]) for n, meta in enumerate(record["meta"]["questions"], 1)]


def mode(counter):
    return min(counter.items(), key=lambda kv: (-kv[1], json.dumps(kv[0])))[0]


def feature(meta, text):
    """What the question reveals without the image."""
    task = meta["task"]
    if task == "presence":
        return meta["query"]
    if task == "locate_count":
        return meta["query"], meta["kind"]
    if task == "coral_state":
        return meta["prompt"]
    if task == "coral_qa":
        return text
    return None


def answer_fields(meta):
    """The fields a question is answered with, as (field, gold value)."""
    gold, task = meta["gold"], meta["task"]
    if task == "habitat":
        return [("catami", gold)]
    if task == "presence":
        return [("present", gold)]
    if task == "locate_count":
        return [("count", gold["count"])]
    return [(k, gold[k]) for k in ("genus", "state", "catami") if k in gold]


class Train:
    def __init__(self, tasks_dir, taxonomy_paths):
        self.points = Counter()
        for record in json.loads((tasks_dir / "point_label.json").read_text(encoding="utf-8")):
            self.points.update(record["meta"]["gold"].values())
        self.answers = defaultdict(Counter)  # (task, field) -> answers
        self.by_feature = defaultdict(Counter)  # (task, field, feature) -> answers
        for record in json.loads((tasks_dir / "grouped.json").read_text(encoding="utf-8")):
            for meta, text in questions(record):
                for field, value in answer_fields(meta):
                    value = taxonomy_paths.get(value, value) if field == "catami" else value
                    self.answers[meta["task"], field][json.dumps(value)] += 1
                    self.by_feature[meta["task"], field, json.dumps(feature(meta, text))][json.dumps(value)] += 1


def random_answer(train, rng, meta, text):
    task = meta["task"]
    if task == "presence":
        return {"present": rng.random() < 0.5}
    answer = {f: json.loads(rng.choice(sorted(train.answers[task, f]))) for f, _ in answer_fields(meta)}
    if task == "locate_count" and meta["kind"] == "boxes":
        answer["boxes"] = []
    return answer


def question_only_answer(train, rng, meta, text):
    answer = {}
    for field, _ in answer_fields(meta):
        seen = train.by_feature.get((meta["task"], field, json.dumps(feature(meta, text))))
        answer[field] = json.loads(mode(seen or train.answers[meta["task"], field]))
    if meta["task"] == "locate_count" and meta["kind"] == "boxes":
        answer["boxes"] = []
    return answer


def predictions(train, tasks_dir, guess, point_guess, rng):
    rows = []
    for record in json.loads((tasks_dir / "point_label.json").read_text(encoding="utf-8")):
        output = {n: point_guess(rng) for n in record["meta"]["gold"]}
        rows.append(dict(request_id=record["meta"]["request_id"], output=json.dumps(output, ensure_ascii=False)))
    for record in json.loads((tasks_dir / "grouped.json").read_text(encoding="utf-8")):
        output = {str(n): guess(train, rng, meta, text) for n, (meta, text) in enumerate(questions(record), 1)}
        rows.append(dict(request_id=record["meta"]["request_id"], output=json.dumps(output, ensure_ascii=False)))
    return rows


def habitat_paths(config):
    """Habitat gold answers are codes; the baselines answer with their paths, as the models do."""
    taxonomy = load_taxonomy(config["taxonomy"])
    return {n["code"]: " > ".join(n["chain"][1:]) for n in taxonomy.nodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=None, help="Default: configs/benchmark.yaml")
    parser.add_argument("--out-dir", required=True, help="Writes <out-dir>/baseline-<name>/<split>.jsonl")
    parser.add_argument("--split", default="test", choices=("val", "test"))
    args = parser.parse_args()
    config = load_config(args.config) if args.config else load_config()
    tasks = config["output_dir"] / "tasks"
    train = Train(tasks / "train", habitat_paths(config))
    point_labels = sorted(train.points)
    point_mode = mode(train.points)
    for name, guess, point_guess in (
        ("random", random_answer, lambda rng: rng.choice(point_labels)),
        ("question-only", question_only_answer, lambda rng: point_mode),
    ):
        rows = predictions(train, tasks / args.split, guess, point_guess, random.Random(SEED))
        out = Path(args.out_dir) / f"baseline-{name}" / f"{args.split}.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{name}: {len(rows)} requests -> {out}")


if __name__ == "__main__":
    main()
