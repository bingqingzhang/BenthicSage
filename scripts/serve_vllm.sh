#!/usr/bin/env bash
# Serve a model with vLLM exactly as in the Benthic-VLBench evaluation (vLLM 0.27.1, greedy decoding is set per request).
#
#   scripts/serve_vllm.sh <model path or HF id> [tensor parallel size] [port]
#
# InternVL3.5 needs two extra settings, added automatically when the path or id contains "InternVL" or "ivl":
# whole-image input without tiling, and untied input / output embeddings (vLLM otherwise ties them).
set -euo pipefail
MODEL="${1:?model path or Hugging Face id}"
TP="${2:-1}"
PORT="${3:-8000}"
args=(
  --served-model-name benthicsage
  --host 127.0.0.1 --port "${PORT}"
  --tensor-parallel-size "${TP}"
  --max-model-len 20480
  --gpu-memory-utilization 0.9
  --seed 42
  --limit-mm-per-prompt '{"image":1}'
  --trust-remote-code
)
if [[ "${MODEL}" == *InternVL* || "${MODEL}" == *ivl* ]]; then
  args+=(--mm-processor-kwargs '{"crop_to_patches": false}' --hf-overrides '{"tie_word_embeddings": false}')
fi
exec vllm serve "${MODEL}" "${args[@]}"
