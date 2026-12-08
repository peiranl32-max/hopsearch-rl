#!/usr/bin/env bash
# ==============================================================================
# One-Click AutoDL Initialization Script (v2 Frozen & Audited Benchmark)
# 1. Configures domestic mirror & /root/autodl-tmp storage
# 2. Safely installs hopsearch-rl WITHOUT breaking pre-installed PyTorch/SGLang/verl
# 3. Runs offline unit tests to verify container health
# 4. Downloads Qwen2.5-3B-Instruct & builds audited 1000-val / 300-OOD / paired-50 splits
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/autodl_env.sh"

unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

echo "[Setup 1/4] Installing hopsearch-rl (--no-build-isolation --no-deps preserves container PyTorch/SGLang/verl)..."
pip install --no-build-isolation --no-deps -e "${PROJECT_ROOT}"
python3 -c "import datasets, pyarrow, fastapi, uvicorn, huggingface_hub" 2>/dev/null || \
  pip install datasets pyarrow fastapi uvicorn huggingface_hub -i https://pypi.tuna.tsinghua.edu.cn/simple

echo "[Setup 2/4] Running offline unit tests..."
python3 -m pytest "${PROJECT_ROOT}/tests"

echo "[Setup 3/4] Downloading ${BASE_MODEL_ID} to ${LOCAL_BASE_MODEL} (via ${HF_ENDPOINT})..."
if [ ! -f "${LOCAL_BASE_MODEL}/config.json" ]; then
  huggingface-cli download "${BASE_MODEL_ID}" \
    --local-dir "${LOCAL_BASE_MODEL}" \
    --local-dir-use-symlinks False
else
  echo "  -> Base model already present at ${LOCAL_BASE_MODEL}, skipping download."
fi

echo "[Setup 4/4] Building frozen & audited HotpotQA (4000 train / 1000 val) + 2Wiki (300 OOD) + Paired-50..."
if [ ! -f "${DATA_DIR}/train.parquet" ]; then
  FREEZE_ARG=()
  if [ -d "${FREEZE_BASE_DIR}" ] && [ -f "${FREEZE_BASE_DIR}/val.parquet" ]; then
    echo "  -> Freezing existing v1 IDs & abstention labels from ${FREEZE_BASE_DIR}"
    FREEZE_ARG=(--freeze-base-dir "${FREEZE_BASE_DIR}")
  fi
  python3 -m hopsearch_rl.data.dataset_builder \
    --source huggingface \
    --output-dir "${DATA_DIR}" \
    --train-size 4000 \
    --val-size 1000 \
    --ood-size 300 \
    --abstention-ratio 0.15 \
    --audit-action exclude \
    --paired-eval-size 50 \
    "${FREEZE_ARG[@]}"
else
  echo "  -> Dataset already exists at ${DATA_DIR}, skipping build."
fi

echo "=============================================================================="
echo "Setup Complete!"
echo "Storage Root : ${WORK_STORAGE}"
echo "Base Model   : ${LOCAL_BASE_MODEL}"
echo "Dataset Dir  : ${DATA_DIR}"
echo "Next Step    : N_GPUS=1 bash scripts/cloud_smoke_test.sh"
echo "=============================================================================="
