#!/usr/bin/env bash
# ==============================================================================
# Shared environment variables for AutoDL / Cloud Linux GPU servers.
# Automatically routes large caches, datasets, and checkpoints to /root/autodl-tmp
# so the 30GB system disk never fills up, and configures HF mirror acceleration.
# ==============================================================================

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1

if [ -d "/root/autodl-tmp" ]; then
  export WORK_STORAGE="${WORK_STORAGE:-/root/autodl-tmp/hopsearch_workspace}"
else
  export WORK_STORAGE="${WORK_STORAGE:-${PROJECT_ROOT}/artifacts/cloud_workspace}"
fi

mkdir -p "${WORK_STORAGE}/hf_cache" \
         "${WORK_STORAGE}/models" \
         "${WORK_STORAGE}/data" \
         "${WORK_STORAGE}/checkpoints" \
         "${WORK_STORAGE}/merged_models" \
         "${WORK_STORAGE}/eval_reports" \
         "${WORK_STORAGE}/ablation_v2"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HOME="${WORK_STORAGE}/hf_cache"
export MODELSCOPE_CACHE="${WORK_STORAGE}/hf_cache"
export WANDB_MODE="${WANDB_MODE:-offline}"

export FREEZE_BASE_DIR="${FREEZE_BASE_DIR:-${WORK_STORAGE}/data/hotpot_2wiki_v1}"
export DATA_DIR="${DATA_DIR:-${WORK_STORAGE}/data/hotpot_2wiki_v2}"
export SMOKE_DATA_DIR="${SMOKE_DATA_DIR:-${WORK_STORAGE}/data/smoke_mock}"
export BASE_MODEL_ID="${BASE_MODEL_ID:-Qwen/Qwen2.5-3B-Instruct}"
export LOCAL_BASE_MODEL="${WORK_STORAGE}/models/Qwen2.5-3B-Instruct"

if [ -d "${LOCAL_BASE_MODEL}" ] && [ -f "${LOCAL_BASE_MODEL}/config.json" ]; then
  export MODEL_PATH="${MODEL_PATH:-${LOCAL_BASE_MODEL}}"
else
  export MODEL_PATH="${MODEL_PATH:-${BASE_MODEL_ID}}"
fi
