# BenthicSage and Benthic-VLBench

<p>
<a href="https://arxiv.org/abs/2612.23650"><img src="https://img.shields.io/badge/arXiv-2612.23650-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://bingqingzhang.github.io/BenthicSage/"><img src="https://img.shields.io/badge/Project-Page-1f6fa3?logo=googlechrome&logoColor=white" alt="Project page"></a>
<a href="https://github.com/bingqingzhang/BenthicSage"><img src="https://img.shields.io/badge/GitHub-Code-1f2328?logo=github&logoColor=white" alt="GitHub code"></a>
<a href="https://huggingface.co/datasets/CSIRO-PhysicalAI/Benthic-VLBench"><img src="https://img.shields.io/badge/Dataset-Benthic--VLBench-ffcc4d?logo=huggingface&logoColor=black" alt="Hugging Face dataset"></a>
<a href="https://huggingface.co/collections/CSIRO-PhysicalAI/benthicsage-6b1f75e509012bdd9f60c03d"><img src="https://img.shields.io/badge/Models-BenthicSage-ffcc4d?logo=huggingface&logoColor=black" alt="Hugging Face models"></a>
</p>

**Benthic-VLBench** is a CATAMI-aligned benchmark for benthic image analysis. It unites five public datasets and the
expert-annotated ReefVitals imagery under the [CATAMI](https://catami.org/) v1.4 classification scheme, across six
monitoring tasks and 38,146 site-isolated images. The imagery is predominantly Australian and spans tropical coral
reefs, temperate reefs and associated fish. **BenthicSage** is a family of open-weight vision-language foundation
models trained on it.

This repository builds the benchmark, trains and serves the models, scores predictions, and reproduces the result
tables of the paper with paired bootstrap intervals and Holm-corrected P values.

Paper: [*CATAMI-aligned benchmark and vision-language foundation models for benthic image analysis*](https://arxiv.org/abs/2612.23650) (arXiv:2612.23650)

Project page: https://bingqingzhang.github.io/BenthicSage/

![Overview of Benthic-VLBench and BenthicSage](assets/benthic_vlbench_overview.png)

*Benthic-VLBench and BenthicSage. **a**, the six monitoring tasks, grouped into three themes, with one example question and CATAMI answer each. **b**, test questions by source, questions per split and CATAMI depth of the answers. **c**, multi-task LoRA training, and one answer before and after training. **d**, test scores of the four BenthicSage models and their zero-shot base models.*

## Tasks

| Theme | Task | Question | Metrics | Task file |
|---|---|---|---|---|
| Seabed cover | Habitat identification | CATAMI major group covering most of the seabed | accuracy, macro-F1 | `habitat` |
| Seabed cover | Benthic cover | CATAMI label path at each numbered point | accuracy and macro-F1, major and fine level | `point_label` |
| Occurrence and abundance | Organism occurrence | Is a CATAMI class, with every class below it, present? | balanced accuracy, macro-F1 | `presence` |
| Occurrence and abundance | Fauna detection | Box and count every individual of a CATAMI animal class | F1 at IoU 0.5, count MAE | `locate_count` |
| Coral status | Coral health | CATAMI path and health state of a coral at a point, in a box or in a close-up | health-state macro-F1, form accuracy | `coral_state` |
| Coral status | Coral identification | Genus of the coral at a named position | accuracy, macro-F1 | `coral_qa` |

Splits are isolated by scene (survey site, video or sampling day): no scene appears in more than one split.

## Release

| Item | Where |
|---|---|
| Code | this repository (Apache-2.0) |
| Dataset: records, task files, splits, images, raw predictions | [CSIRO-PhysicalAI/Benthic-VLBench](https://huggingface.co/datasets/CSIRO-PhysicalAI/Benthic-VLBench) |
| BenthicSage Qwen3.5-9B, merged bf16 weights | [CSIRO-PhysicalAI/BenthicSage-Qwen3.5-9B](https://huggingface.co/CSIRO-PhysicalAI/BenthicSage-Qwen3.5-9B) |
| BenthicSage Qwen3.5-4B, LoRA adapter | [CSIRO-PhysicalAI/BenthicSage-Qwen3.5-4B-LoRA](https://huggingface.co/CSIRO-PhysicalAI/BenthicSage-Qwen3.5-4B-LoRA) |
| BenthicSage Qwen3.5-9B, LoRA adapter | [CSIRO-PhysicalAI/BenthicSage-Qwen3.5-9B-LoRA](https://huggingface.co/CSIRO-PhysicalAI/BenthicSage-Qwen3.5-9B-LoRA) |
| BenthicSage InternVL3.5-8B, LoRA adapter | [CSIRO-PhysicalAI/BenthicSage-InternVL3.5-8B-LoRA](https://huggingface.co/CSIRO-PhysicalAI/BenthicSage-InternVL3.5-8B-LoRA) |
| BenthicSage Qwen3.8-27B, LoRA adapter | [CSIRO-PhysicalAI/BenthicSage-Qwen3.8-27B-LoRA](https://huggingface.co/CSIRO-PhysicalAI/BenthicSage-Qwen3.8-27B-LoRA) |

## Installation

```bash
git clone https://github.com/bingqingzhang/BenthicSage.git && cd BenthicSage
pip install -e .                 # benchmark build, scoring, statistics, inference client (Python >= 3.11)
```

Training and serving used different library versions; install each in its own environment:

```bash
pip install -e ".[train]"        # LLaMA-Factory (pinned commit), torch 2.6.0, transformers 5.6.0, peft 0.18.1
pip install -e ".[serve]"        # vLLM 0.27.1
```

## Data

Download the dataset to `data/benthic_vlbench` (or anywhere, and point `BENTHIC_VLBENCH_ROOT` at it). The NOAA
coral-bleaching patches are not redistributed; the script fetches them from NOAA's own release and checks each one:

```bash
hf download CSIRO-PhysicalAI/Benthic-VLBench --repo-type dataset --local-dir data/benthic_vlbench
export BENTHIC_VLBENCH_ROOT=$PWD/data/benthic_vlbench
python scripts/download_noaa.py       # NOAA patches, each checked against its sha256
python -m benthicsage.build verify    # sha256 of every record, task and request file against configs/frozen_build.json
```

The dataset holds the images used by the task files; all image paths are relative to `BENTHIC_VLBENCH_ROOT`:

```
benthic_vlbench/
  catami_vlbench/
    records/<source>.jsonl     one record per image: split, scene, licence, labels
    tasks/<split>/             point_label.json, grouped.json (evaluation requests), all.json (training mix), ...
    supplementary/             single.json (one question per request), point_label_pool.json (whole test pool)
    images/                    images copied into the benchmark (Coralscapes, ReefVitals)
  benthicnet_pure/  CoralVQA/  DeepFish/  NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset/
```

## Evaluate a model

Serve the model with vLLM, then send every test request (greedy decoding, no thinking):

```bash
scripts/serve_vllm.sh CSIRO-PhysicalAI/BenthicSage-Qwen3.5-9B &       # or any base model; add a tensor-parallel size
python -m benthicsage.infer --tasks-dir $BENTHIC_VLBENCH_ROOT/catami_vlbench/tasks/test \
    --media-root $BENTHIC_VLBENCH_ROOT --model benthicsage --mode t --out predictions/my_model/test.jsonl
python -m benthicsage.score --predictions predictions/my_model/test.jsonl --out my_model_report.json
```

Use `--mode z` for a model that was not fine-tuned (recorded only; the request is identical) and
`--prompt-variant z1|z2` to add the CATAMI label space, and one text-only example per task, before each request.
Interrupted runs resume where they stopped. Closed models go through OpenRouter with the same requests:

```bash
export OPENROUTER_API_KEY=...
python -m benthicsage.api --model-config configs/api/gpt62_sol.yaml --prompt-variant z2 --sample 100 --max-cost 10
```

The LoRA adapters are merged into their base model before serving:

```bash
hf download CSIRO-PhysicalAI/BenthicSage-Qwen3.5-4B-LoRA --local-dir saves/vlb_q35_4b
python -m benthicsage.train export configs/merge/vlb_q35_4b.yaml    # writes saves/vlb_q35_4b/merged
```

## Reproduce the paper tables

The dataset includes the raw predictions of every system in the paper (`predictions/<system>/<split>.jsonl`) and
the tables computed from them (`results/`). The scripts below rebuild the tables, intervals and P values from the
predictions (10,000 paired resamples; the test split, with 58 systems, can take a few hours):

```bash
P=$BENTHIC_VLBENCH_ROOT/predictions
python -m benthicsage.results  --preds-dir $P --out-dir results/val --split val
python -m benthicsage.results  --preds-dir $P --out-dir results/test --split test
python -m benthicsage.analysis --preds-dir $P --out-dir results/test   # count / size bins, confusions
python -m benthicsage.cover    --preds-dir $P --out-dir results/test   # site cover, regions
python -m benthicsage.baselines --out-dir my_baselines                 # random and question-only references
```

`results/test/main.csv` holds every system, task and metric with its 95% interval; `differences.csv` the paired
comparisons, with `p_holm` for the pre-specified families.

## Train

```bash
torchrun --nproc_per_node 2 -m benthicsage.train train configs/train/vlb_q35_9b.yaml
python -m benthicsage.train export configs/merge/vlb_q35_9b.yaml
```

`configs/train/` has the four models of the paper (LoRA rank 16 on the language model and the vision encoder, 3
epochs, global batch 32); `configs/train/ablations/` the ablations (share of training images, left-out source,
single task, seed). The training data is registered in `data/dataset_info.json`. `benthicsage.train` runs
LLaMA-Factory unchanged and only adds the `intern_vl_nosystem` chat template used for InternVL3.5.

## Rebuild the benchmark

The task files are derived deterministically from the records:

```bash
python -m benthicsage.build tasks            # the six tasks and the grouped requests
python -m benthicsage.build supplementary    # one-question requests and the whole benthic cover test pool
python -m benthicsage.build prompts          # z1 / z2 references
python -m benthicsage.build single-task      # ablation training sets
python -m benthicsage.build subsample
python -m benthicsage.build loso
python -m benthicsage.build verify
```

`python -m benthicsage.build records` documents how the records were made from the source datasets (cleaning,
CATAMI mapping with `configs/label_maps/`, scene-level splits). It needs the original source datasets and some
intermediate files that are not distributed; the released records are its output.

## Repository layout

```
benthicsage/     build.py tasks.py variants.py (benchmark); infer.py api.py (predictions); score.py point_score.py
                 results.py analysis.py cover.py baselines.py (evaluation); train.py (LLaMA-Factory entry point)
configs/         benchmark.yaml, CATAMI taxonomy and evaluation levels, label maps, frozen sha256,
                 train/ merge/ (LLaMA-Factory), api/ (closed models)
data/            dataset_info.json for LLaMA-Factory
scripts/         serve_vllm.sh, download_noaa.py
tests/           pytest; tests on the built benchmark run when BENTHIC_VLBENCH_ROOT is set
```

## Licences

- Code: Apache-2.0 (`LICENSE`); see `NOTICE` for the parts adapted from LLaMA-Factory.
- Benchmark annotations, label maps and ReefVitals images: CC BY 4.0, except the questions and answers derived from
  CoralVQA, which follow CoralVQA's CC BY-NC 4.0.
- External images keep their original licences (BenthicNet: per image set, CC BY 4.0 / CC BY 3.0 / U.S. Public
  Domain; CoralVQA: CC BY-NC 4.0; Coralscapes: Apache-2.0; DeepFish: CC BY 4.0); `ATTRIBUTION.csv` in the dataset
  lists each image's source, licence and required attribution.
- Model weights: derivatives of Qwen3.5, Qwen3.8 and InternVL3.5, all released under Apache-2.0.

## Citation

If you use Benthic-VLBench or BenthicSage, please cite:

```bibtex
@misc{zhang2026catamialignedbenchmarkvisionlanguagefoundation,
      title={CATAMI-aligned benchmark and vision-language foundation models for benthic image analysis},
      author={Bingqing Zhang and Yang Li and Brano Kusy and Russ Babcock and Andy Steven and Joey Crosswell and Sutinee Sinutok and Ponlachart Chotikarn and Mathinee Yucharoen and Xue Li and Sen Wang and Jiajun Liu},
      year={2026},
      eprint={2612.23650},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.23650},
}
```
