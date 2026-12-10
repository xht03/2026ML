#!/usr/bin/env bash
# 统一环境变量。用法：source scripts/env.sh
set -a
MLWORK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$MLWORK_ROOT/third_party/openvla${PYTHONPATH:+:$PYTHONPATH}"

# Hugging Face 直连不稳定，统一走镜像
export HF_ENDPOINT=https://hf-mirror.com
export HF_HOME="${HF_HOME:-$MLWORK_ROOT/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false

# SimplerEnv / ManiSkill2 渲染：默认 Vulkan loader 会选到 lavapipe，必须强制 NVIDIA ICD
export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
export DISPLAY=""

# 默认使用 GPU 0，实跑前检查空闲显存，或显式指定设备。
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

# mediapy 需要 PATH 里有 ffmpeg（venv 里已链接 imageio-ffmpeg 的二进制）
export PATH="$MLWORK_ROOT/venv_openvla/bin:$PATH"

set +a
