#!/usr/bin/env bash
set -euo pipefail
OUT_DIR="${1:-results/dev/course-xvla-b-rerun}"
BASE_CKPT="${2:-$HOME/MLwork/downloads/xvla-widowx}"
ADAPTER_DIR="${3:-checkpoints/xvla_lora/run2/best_val}"
GPU_ID="${CUDA_VISIBLE_DEVICES:-0}"

source scripts/env.sh
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/third_party/xvla_deps:$PWD/scripts:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"

mkdir -p "$OUT_DIR"
venv_openvla/bin/python -u scripts/evaluate_xvla_b.py \
  --model-label Base \
  --checkpoint "$BASE_CKPT" \
  --action-horizon 8 \
  --denoising-steps 10 \
  --config results/course-xvla-b/formal/eval_states.json \
  --output-dir "$OUT_DIR/base"

venv_openvla/bin/python -u scripts/evaluate_xvla_b.py \
  --model-label Final \
  --checkpoint "$BASE_CKPT" \
  --adapter-path "$ADAPTER_DIR" \
  --action-horizon 8 \
  --denoising-steps 10 \
  --config results/course-xvla-b/formal/eval_states.json \
  --output-dir "$OUT_DIR/final"
