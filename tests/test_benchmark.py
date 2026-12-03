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
"""Unit tests; the tests on the built benchmark run when BENTHIC_VLBENCH_ROOT points at the dataset."""

import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest

from benthicsage import build, labels, tasks
from benthicsage import score as score
from benthicsage.common import load_config


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def config():
    if not os.environ.get("BENTHIC_VLBENCH_ROOT"):
        pytest.skip("BENTHIC_VLBENCH_ROOT not set")
    return load_config()


@pytest.fixture(scope="module")
def taxonomy():
    return labels.load_taxonomy(CONFIGS / "catami/catami_v1_4_taxonomy.json")


def test_label_maps_resolve(taxonomy):
    maps = build.LabelMaps(CONFIGS / "label_maps", taxonomy)
    for source in ("coralscapes", "cots", "noaa", "deepfish"):
        for name, entry in maps.table(source).items():
            assert entry["role"] in ("label", "ambiguous", "ignore"), name
            assert (entry["code"] is None) == (entry["role"] == "ignore"), name
            assert entry["state"] in (None, *tasks.STATES), name
    for name, entry in maps.table("coral_disease").items():  # the form comes from each image, the map gives the state
        assert entry["code"] is None and entry["state"] in ("skeletal eroding band", "brown band disease"), name
    assert maps.table("cots")["SCAR"]["state"] == "predation"
    genus, alias, form = maps.coralvqa()
    assert set(alias.values()) <= set(genus)
    stony = taxonomy.code(*build.STONY)
    assert all(code == stony or taxonomy.is_ancestor(stony, code) for code in form.values())


def test_states_only_on_corals(taxonomy):
    maps = build.LabelMaps(CONFIGS / "label_maps", taxonomy)
    corals = taxonomy.code("Biota", "Cnidaria", "Corals")
    for source in ("coralscapes", "cots", "noaa"):
        for name, entry in maps.table(source).items():
            if entry["state"]:
                assert entry["code"] == corals or taxonomy.is_ancestor(corals, entry["code"]), name


def item(cls, image_id):
    return dict(meta={"class": cls, "image_id": image_id})


def test_balanced_caps_classes_and_images():
    items = [item("common", f"i{k}") for k in range(100)] + [item("rare", f"r{k}") for k in range(3)]
    items += [item("shared", "same") for _ in range(5)]
    kept = tasks.balanced(items, cap=10, seed=1, per_image=2)
    count = Counter(i["meta"]["class"] for i in kept)
    assert count == {"common": 10, "rare": 3, "shared": 2}
    assert kept == tasks.balanced(items, cap=10, seed=1, per_image=2)


@pytest.mark.parametrize(
    ("split", "stem", "video"),
    [
        ("train", "0000_GX010005_00267", "GX010005"),
        ("val", "0003_GX010005_01219", "GX010005"),
        ("train", "0000_out0012216", "out:train:0000"),
        ("train", "20230331_041323_948_1233", "20230331"),
        ("test", "20230328_234031_514_0223", "20230328"),
        ("train", "REEFSCAN_DEEP_02_cam1_20240912_015654_845_1717", "REEFSCAN_DEEP_02_cam1_20240912"),
        ("train", "0002_image_20220328015719_000019885_0007701", "image_20220328"),
        ("train", "0019_fitzroy_frontfacing_20220324_GX030001_03719", "fitzroy_frontfacing_20220324_GX030001"),
    ],
)
def test_cots_video(split, stem, video):
    assert build.cots_video(split, stem) == video


def test_noaa_site():
    assert build.noaa_site("FFS-B009_2019_27_263.PNG") == "FFS-B009_2019"
    assert build.noaa_site("LaehouShallow2015IMG_2715_3.png") == "LaehouShallow2015"


def test_split_by_unit_is_stable():
    assert build.split_by_unit("site-a", (0.8, 0.1, 0.1), 7) == build.split_by_unit("site-a", (0.8, 0.1, 0.1), 7)
    splits = Counter(build.split_by_unit(f"s{k}", (0.8, 0.1, 0.1), 7) for k in range(2000))
    assert 1500 < splits["train"] < 1700 and splits["val"] > 120 and splits["test"] > 120


def built_records():
    directory = config()["output_dir"] / "records"
    if not directory.exists():
        pytest.skip("records not built")
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def test_records_do_not_leak_across_splits():
    scene_splits, image_splits = defaultdict(set), defaultdict(set)
    for record in built_records():
        scene_splits[record["scene"]].add(record["split"])
        image_splits[record["image"]].add(record["split"])
    assert not [s for s, v in scene_splits.items() if len(v) > 1]
    assert not [i for i, v in image_splits.items() if len(v) > 1]


def test_coralvqa_follows_benthicnet_split():
    """CoralVQA and BenthicNet share Catlin Seaview quadrats; a quadrat must sit in one split in both."""
    seaview, coralvqa = {}, {}
    for record in built_records():
        quadrat = Path(record["image_id"]).name
        if record["source"] == "benthicnet" and "CatlinSeaview" in record["image_id"]:
            seaview[quadrat] = record["split"]
        elif record["source"] == "coralvqa":
            coralvqa[record["image_id"].split(":", 1)[1]] = record["split"]
    shared = set(seaview) & set(coralvqa)
    assert [q for q in shared if seaview[q] != coralvqa[q]] == []


def question(image_id, text, answer):
    return dict(
        conversations=[
            {"from": "human", "value": tasks.IMAGE + text + " " + tasks.COORDS},
            {"from": "gpt", "value": json.dumps(answer)},
        ],
        images=[f"{image_id}.jpg"],
        meta={"image_id": image_id, "class": "c"},
    )


def test_grouped_asks_all_questions_of_an_image_once():
    items = [question("a", f"Q{k}?", {"k": k}) for k in range(5)] + [question("b", "Only?", {"present": True})]
    groups = tasks.grouped(items, max_questions=4, seed=1)
    assert [len(g["meta"]["questions"]) for g in groups] == [4, 1, 1]
    for g in groups:
        text, answer = g["conversations"][0]["value"], json.loads(g["conversations"][1]["value"])
        assert text.count(tasks.COORDS) == 1  # said once in the header, removed from every question
        assert list(answer) == [str(n) for n in range(1, len(g["meta"]["questions"]) + 1)]
    asked = sorted(json.dumps(v) for g in groups for v in json.loads(g["conversations"][1]["value"]).values())
    assert asked == sorted(json.dumps(json.loads(i["conversations"][1]["value"])) for i in items)


def test_box_matching_is_one_to_one():
    gold = [[0, 0, 100, 100], [200, 200, 300, 300]]
    assert score.match_boxes(gold, [[0, 0, 100, 100], [0, 0, 100, 100]]) == 1
    assert score.match_boxes(gold, [[10, 10, 110, 110], [200, 200, 300, 300]]) == 2
    assert score.match_boxes(gold, [[0, 0, 40, 40]]) == 0
    assert score.valid_boxes([[0, 0, 10, 10], [5, 5, 1, 1], "x", [1, 2, 3]]) == [[0, 0, 10, 10]]


def test_presence_answers_and_macro_f1():
    assert [score.as_bool(v) for v in (True, "Yes", "false", "maybe", 1)] == [True, True, False, None, None]
    assert score.macro_f1([("a", "a"), ("b", "b")]) == 1.0
    assert score.macro_f1([("a", "ERROR"), ("b", "b")]) == 0.5


def test_catami_outcomes_are_strict(taxonomy):
    gold = taxonomy.code("Biota", "Cnidaria", "Corals", "Stony corals")
    outcome = lambda value: score.catami_outcome(taxonomy, gold, value)
    assert outcome("biota > cnidaria >  corals > Stony corals") == "exact"  # case and spaces only
    assert outcome("CATAMI > Biota > Cnidaria > Corals > Stony corals") == "exact"
    assert outcome("Biota > Cnidaria > Corals") == "too_coarse"
    assert outcome("Biota > Cnidaria > Corals > Stony corals > Massive") == "too_fine"
    assert outcome("Biota > Cnidaria > Corals > Black & Octocorals") == "same_group"
    assert outcome("Biota > Sponges") == "other_group"
    assert outcome("Stony corals") == "invalid_path"  # no partial chains or aliases
    assert outcome("Biota > Cnidaria > Corals > Stony coral") == "invalid_path"
    assert outcome(None) == "missing"


def test_coral_form_accuracy_only_counts_forms_deeper_than_stony_corals(taxonomy):
    stony = ("Biota", "Cnidaria", "Corals", "Stony corals")
    path = lambda *names: " > ".join(("Biota", "Cnidaria", "Corals", "Stony corals", *names))
    meta = lambda gold: dict(task="coral_state", gold=dict(catami=gold, state="alive"))
    scorer = score.Scorer(taxonomy)
    scorer.add(meta(" > ".join(stony)), dict(catami="not a path", state="dead"))  # patch: gold is Stony corals itself
    scorer.add(meta(path("Branching")), dict(catami=path("Branching"), state="alive"))
    scorer.add(meta(path("Massive")), dict(catami=path("Branching"), state="alive"))
    scorer.add(meta(path("Massive")), None)
    result = scorer.coral_state()
    assert (result["n"], result["form_n"], result["form_accuracy"]) == (4, 3, 1 / 3)
    assert result["catami_outcomes"]["invalid_path"] == 0.25  # the outcome rates still cover every question
    assert score.Scorer(taxonomy).coral_state()["form_accuracy"] is None


def built_tasks(split, task):
    path = config()["output_dir"] / "tasks" / split / f"{task}.json"
    if not path.exists():
        pytest.skip("tasks not built")
    return json.loads(path.read_text(encoding="utf-8"))


def test_reefvitals_splits_and_states(taxonomy):
    """ReefVitals: day / group splits, the two moved COTS days, dead points and train-only predation."""
    stony = taxonomy.code(*build.STONY)
    records = [r for r in built_records() if r["source"] in ("coral_disease", "coral_health_points", "cots")]
    disease = [r for r in records if r["source"] == "coral_disease"]
    assert disease and {r["patch"]["state"] for r in disease} == {"skeletal eroding band", "brown band disease"}
    assert all(taxonomy.is_ancestor(stony, r["patch"]["code"]) for r in disease)  # every form is below Stony corals
    days = defaultdict(set)
    for r in disease:
        days[r["shot_date"]].add(r["split"])
    assert all(len(v) == 1 for v in days.values()) and days["2023-09-26"] == {"train"}
    for day in ("cots:20211013", "cots:20211010"):
        assert {r["split"] for r in records if r["scene"] == day} == {"test"}
    points = [r for r in records if r["source"] == "coral_health_points"]
    assert Counter(r["split"] for r in points) == {"train": 35, "val": 3, "test": 18}
    assert all(len(r["points"]) <= 200 for r in points)
    for r in points:
        for p in r["points"]:
            if p["state"] == "dead" and p["code"] != p["state_code"]:
                assert p["state_code"] == stony  # dead-coral substrate points: the state question says Stony corals
    scars = [g for r in records if r["source"] == "cots" for g in r["regions"] if g["source_label"] == "SCAR"]
    assert scars and all(g["state"] == "predation" for g in scars)
    for split in ("val", "test"):
        items = built_tasks(split, "coral_state")
        assert not [i for i in items if i["meta"]["gold"]["state"] == "predation"]
        assert not [i for i in items if i["meta"]["prompt"] == "expert_point"]
    expert = [i for i in built_tasks("train", "coral_state") if i["meta"]["prompt"] == "expert_point"]
    codes = [score.read_path(taxonomy, i["meta"]["gold"]["catami"]) for i in expert]
    assert expert and all(c == stony or taxonomy.is_ancestor(stony, c) for c in codes)  # stony corals only


def test_prompt_variants_cover_test_answers_and_leave_z0_unchanged(taxonomy):
    """The z1 / z2 label spaces hold every test gold answer; examples are training questions; z0 is unchanged.

    Point labels count after projection to the scored layers (major and fine).
    """
    from benthicsage import infer, variants

    cfg = config()
    prompts = cfg["output_dir"] / "tasks" / "test" / "prompts"
    if not prompts.exists():
        pytest.skip("prompts not built")
    z1 = json.loads((prompts / "z1.json").read_text())
    z2 = json.loads((prompts / "z2.json").read_text())
    spaces = {task: set(paths) for task, paths in z1["label_spaces"].items()}
    levels = labels.load_levels(cfg["levels"])

    def path(code):
        return " > ".join(taxonomy.chain(code)[1:])

    for r in built_tasks("test", "point_label"):
        for gold in r["meta"]["gold"].values():
            code = score.read_path(taxonomy, gold)
            for layer in (levels["major"], levels["benthicnet"]):
                hit = labels.project(taxonomy, code, layer)
                assert hit is None or path(hit) in spaces["point_label"], gold
    assert {path(r["meta"]["gold"]) for r in built_tasks("test", "habitat")} <= spaces["habitat"]
    assert {path(r["meta"]["query"]) for r in built_tasks("test", "presence")} <= spaces["presence"]
    assert {path(r["meta"]["query"]) for r in built_tasks("test", "locate_count")} <= spaces["locate_count"]
    assert {r["meta"]["gold"]["catami"] for r in built_tasks("test", "coral_state")} <= spaces["coral_state"]
    qa = built_tasks("test", "coral_qa")
    assert {r["meta"]["gold"]["genus"] for r in qa} | {r["meta"]["gold"]["catami"] for r in qa} <= spaces["coral_qa"]
    for task, text in z2["examples"].items():
        question = text.split("Question: ", 1)[1].split("\nAnswer: ", 1)[0]
        if task == "point_label":
            assert any(r["conversations"][0]["value"].endswith(question) for r in built_tasks("train", task))
        else:  # stored as in a grouped request, without the coordinate sentence
            assert any(tasks.question_text(r) == question for r in built_tasks("train", task)), task
    record = built_tasks("test", "grouped")[0]
    assert infer.user_text(record) == infer.user_text(record, prompt=None)
    with_prompt = infer.user_text(record, prompt=z1)
    assert with_prompt.endswith(infer.user_text(record)) and with_prompt.startswith(z1["intro"])
    assert set(variants.request_tasks(record)) == {q["task"] for q in record["meta"]["questions"]}


def test_ablation_training_sets():
    """Single-task sets hold one task; subsamples are nested by image; leave-one-source-out sets drop the source."""
    from benthicsage import variants

    cfg = config()
    tasks_dir = cfg["output_dir"] / "tasks"
    if not (tasks_dir / "train" / "frac10").exists():
        pytest.skip("variants not built")
    images = [
        {r["images"][0] for r in json.loads((tasks_dir / "train" / f"frac{f}" / "all.json").read_text())}
        for f in variants.FRACTIONS
    ]
    assert images[0] < images[1] < images[2]
    for split in ("train", "val"):
        _, metas = variants.mix(cfg, split)
        for source in variants.LOSO_SOURCES:
            kept = json.loads((tasks_dir / split / f"loso_{source}" / "all.json").read_text())
            assert len(kept) == sum(variants.source_of(m) != source for m in metas) > 0
    coral_qa = json.loads((tasks_dir / "train" / "single_task" / "coral_qa.json").read_text())
    assert all('"genus"' in r["conversations"][1]["value"] for r in coral_qa)
    assert sum(json.loads(r["conversations"][1]["value"]).__len__() for r in coral_qa) == len(
        built_tasks("train", "coral_qa")
    )


def test_p_value_and_holm():
    """Two-sided empirical paired-bootstrap P value and Holm step-down correction."""
    from benthicsage import results

    assert results.p_value([1.0] * 999) == 2 / 1000  # every draw favours A: the smallest P for B = 999
    assert results.p_value([-1.0, 1.0] * 500) == 1.0
    assert results.p_value([0.1, 0.2, -0.1, 0.3]) == min(1.0, 2 * min(1 + 1, 3 + 1) / 5)
    assert results.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert results.verdict("accuracy", 0.01, 0.2, 0.1, p_holm=0.2) == "similar"  # P decides, not the interval
    assert results.verdict("count_mae", -0.5, -0.1, -0.3, p_holm=0.01) == "A better"


def test_system_names():
    from benthicsage import results

    assert results.describe("z2-vlb_q35_9b") == ("Qwen3.5-9B", "zero-shot+examples")
    assert results.describe("z-vlb_gpt62_sol") == ("GPT-6.2 Sol", "zero-shot")
    assert results.describe("vlb_q38_27b-loso_noaa") == ("Qwen3.8-27B", "trained, loso_noaa")
    assert results.describe("vlb_q35_4b-st_habitat-single") == (
        "Qwen3.5-4B",
        "trained, st_habitat, one question per request",
    )
    assert results.single_task_of("vlb_q35_4b-st_habitat-single") == "habitat"
    systems = ["vlb_q35_4b", "z-vlb_q35_4b", "z2-vlb_q35_4b", "vlb_q35_4b-loso_noaa", "baseline-question-only"]
    systems += ["vlb_q35_4b-single", "vlb_q35_4b-st_habitat-single"]
    settings = {s: results.describe(s) for s in systems}
    pairs = {(a, b): (f, src) for a, b, f, src in results.comparisons(systems, settings)}
    assert pairs["vlb_q35_4b", "z-vlb_q35_4b"] == ("training", None)
    assert pairs["z2-vlb_q35_4b", "vlb_q35_4b"] == ("labels", None)
    assert pairs["vlb_q35_4b-loso_noaa", "vlb_q35_4b"] == ("loso", "noaa")
    assert pairs["vlb_q35_4b", "baseline-question-only"] == ("image_use", None)
    assert pairs["vlb_q35_4b-single", "vlb_q35_4b-st_habitat-single"] == ("single_task", None)
    closed = ["z-vlb_sonnet55", "z2-vlb_sonnet55", "z2-vlb_sonnet55-single", "vlb_q35_9b"]
    settings.update({s: results.describe(s) for s in closed})
    pairs = {(a, b): (f, src) for a, b, f, src in results.comparisons(systems + closed, settings)}
    assert pairs["z2-vlb_sonnet55", "vlb_q35_4b"] == ("closed_vs_trained", None)
    assert pairs["z2-vlb_sonnet55", "vlb_q35_9b"] == ("closed_vs_trained", None)
    assert pairs["z-vlb_sonnet55", "vlb_q35_4b"] == ("", None)
    assert ("z2-vlb_sonnet55-single", "vlb_q35_4b") not in pairs  # variant runs are not crossed with trained models
    assert ("z2-vlb_q35_4b", "vlb_q35_9b") not in pairs  # open Z2 is compared with its own trained run only


def test_cover_stats_and_regions():
    """Cover: gold-as-prediction gives r = 1 and zero error; regions: the rule by coordinates."""
    from benthicsage import cover

    rng = np.random.default_rng(0)
    ref = rng.random(50)
    draws = rng.integers(0, 50, (200, 50))
    same = cover.class_stats(ref, ref.copy(), draws)
    assert same["r"] == pytest.approx(1.0) and same["mae_pp"] == 0 and same["bias_pp"] == 0
    shifted = cover.class_stats(ref, ref + 0.1, draws)
    assert shifted["bias_pp"] == pytest.approx(10.0) and shifted["mae_pp"] == pytest.approx(10.0)
    assert cover.region(-38.3, 144.6) == "Temperate Australia"
    assert cover.region(-14.9, 145.5) == "Tropical Australia"
    assert cover.region(17.6, 145.5) == "Tropical Pacific islands"  # Samoa_2017 lies in the Marianas
    assert cover.region(16.8, -88.1) == "Atlantic and Central America"
    assert cover.region(4.0, 73.2) == "Indian Ocean"


def test_annotators_are_anonymous_and_licences_explicit():
    """Released records name no annotator and give every image an explicit licence."""
    allowed = {"CC-BY-4.0", "CC-BY-3.0", "CC-BY-NC-4.0", "Apache-2.0", "U.S. Public Domain"}
    for record in built_records():
        if "annotator" in record:
            assert re.fullmatch(r"expert_\d{2}", record["annotator"]), record["image_id"]
        assert record["licence"] in allowed or record["licence"].startswith("NOAA ESD"), record["licence"]


def test_annotator_ids():
    rows = [dict(annotator=name) for name in ("b", "a", "b")]
    assert build.annotator_ids(rows) == {"a": "expert_01", "b": "expert_02"}
