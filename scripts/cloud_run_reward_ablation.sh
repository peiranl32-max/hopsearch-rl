#!/usr/bin/env bash
# ==============================================================================
# Disk-Safe Single Reward-Ablation Runner (60 steps -> Merge HF -> Eval -> Clean FSDP)
# Usage:
#   REWARD_MODE=gated SEED=42 N_GPUS=1 bash scripts/cloud_run_reward_ablation.sh
# Modes: no_step_penalty | naive_all | naive_excess | gated
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/autodl_env.sh"

REWARD_MODE="${REWARD_MODE:?Set REWARD_MODE=no_step_penalty|naive_all|naive_excess|gated}"
SEED="${SEED:-42}"
N_GPUS="${N_GPUS:-1}"
TOTAL_STEPS="${TOTAL_STEPS:-60}"
KEEP_MERGED_HF="${KEEP_MERGED_HF:-0}"

EXP_TAG="ablation_${REWARD_MODE}_seed${SEED}"
OUT_ROOT="${WORK_STORAGE}/ablation_v2/${EXP_TAG}"
CKPT_DIR="${WORK_STORAGE}/checkpoints/${EXP_TAG}"
MERGED_HF="${WORK_STORAGE}/merged_models/${EXP_TAG}"
mkdir -p "${OUT_ROOT}"

echo "=============================================================================="
echo "[Ablation] Running ${EXP_TAG} (${TOTAL_STEPS} steps)"
echo "=============================================================================="

HOPSEARCH_REWARD_MODE="${REWARD_MODE}" \
SEED="${SEED}" \
N_GPUS="${N_GPUS}" \
TOTAL_STEPS="${TOTAL_STEPS}" \
EXP_TAG="${EXP_TAG}" \
bash "${SCRIPT_DIR}/cloud_train_grpo.sh" 2>&1 | tee "${OUT_ROOT}/train.log"

LATEST_ACTOR=$(find "${CKPT_DIR}" -type d -name "actor" | sort -V | tail -n 1 || true)
if [ -z "${LATEST_ACTOR}" ]; then
  echo "[Error] No actor checkpoint found under ${CKPT_DIR}"
  exit 1
fi

echo "[Merge] Merging ${LATEST_ACTOR} -> ${MERGED_HF}..."
rm -rf "${MERGED_HF}"
python3 -m verl.model_merger merge \
  --backend fsdp \
  --local_dir "${LATEST_ACTOR}" \
  --target_dir "${MERGED_HF}"

# Immediately drop ~18GB FSDP shards to keep 50GB AutoDL SSD safe across sequential runs
rm -rf "${CKPT_DIR}"

echo "[Eval] Launching SGLang server for unified evaluation of ${EXP_TAG}..."
PORT=8001
python3 -m sglang.launch_server \
  --model-path "${MERGED_HF}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --tool-call-parser qwen25 \
  --mem-fraction-static 0.65 \
  --log-level warning &
SRV_PID=$!
trap 'kill ${SRV_PID} 2>/dev/null || true' EXIT

for _ in $(seq 1 60); do
  if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

for SPLIT_PAIR in "id:val.parquet" "ood:test_ood.parquet" "paired_full:paired_50_full.parquet" "paired_masked:paired_50_masked.parquet"; do
  SPLIT_KEY="${SPLIT_PAIR%%:*}"
  PQ_NAME="${SPLIT_PAIR##*:}"
  if [ -f "${DATA_DIR}/${PQ_NAME}" ]; then
    echo "[Eval] Evaluating ${EXP_TAG} on ${PQ_NAME}..."
    python3 -m hopsearch_rl.eval.run_eval \
      --corpus "${DATA_DIR}/corpus.jsonl" \
      --parquet "${DATA_DIR}/${PQ_NAME}" \
      --api-base "http://127.0.0.1:${PORT}/v1" \
      --model "${MERGED_HF}" \
      --paradigm multiturn_agent \
      --topk 3 \
      --max-doc-chars 1200 \
      --max-context-chars 12000 \
      --predictions-dir "${OUT_ROOT}/preds_${SPLIT_KEY}" \
      --output "${OUT_ROOT}/eval_${SPLIT_KEY}.json"
  fi
done

kill "${SRV_PID}" 2>/dev/null || true
wait "${SRV_PID}" 2>/dev/null || true

if [ "${KEEP_MERGED_HF}" != "1" ]; then
  rm -rf "${MERGED_HF}"
fi

echo "[Done] ${EXP_TAG} results saved to ${OUT_ROOT}"
