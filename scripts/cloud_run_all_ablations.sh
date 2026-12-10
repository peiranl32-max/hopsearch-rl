#!/usr/bin/env bash
# ==============================================================================
# Full Reproducible v2 Suite (Base Unified Eval + Smoke + 4-Mode Ablations + Dual-Seed)
# Recommended to run inside tmux:
#   tmux new-session -d -s v2 'cd /root/autodl-tmp/hopsearch-rl && bash scripts/cloud_run_all_ablations.sh > /root/autodl-tmp/v2_suite.log 2>&1 && shutdown -h now'
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/autodl_env.sh"

N_GPUS="${N_GPUS:-1}"
BASE_OUT="${WORK_STORAGE}/ablation_v2/base_qwen25_3b"
mkdir -p "${BASE_OUT}"

# 1. Build audited 1000-val / 300-OOD / paired-50 dataset
if [ ! -f "${DATA_DIR}/val.parquet" ]; then
  bash "${SCRIPT_DIR}/autodl_setup.sh"
fi

# 2. Evaluate Base Qwen2.5-3B-Instruct across ALL 5 unified paradigms
echo "[Stage 1/5] Unified 5-paradigm evaluation of Base Qwen2.5-3B-Instruct..."
PORT=8001
python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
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

python3 -m hopsearch_rl.eval.run_eval \
  --corpus "${DATA_DIR}/corpus.jsonl" \
  --parquet "${DATA_DIR}/val.parquet" \
  --api-base "http://127.0.0.1:${PORT}/v1" \
  --model "${MODEL_PATH}" \
  --paradigm all \
  --predictions-dir "${BASE_OUT}/preds_id" \
  --output "${BASE_OUT}/eval_id.json"

python3 -m hopsearch_rl.eval.run_eval \
  --corpus "${DATA_DIR}/corpus.jsonl" \
  --parquet "${DATA_DIR}/test_ood.parquet" \
  --api-base "http://127.0.0.1:${PORT}/v1" \
  --model "${MODEL_PATH}" \
  --paradigm all \
  --predictions-dir "${BASE_OUT}/preds_ood" \
  --output "${BASE_OUT}/eval_ood.json"

kill "${SRV_PID}" 2>/dev/null || true
wait "${SRV_PID}" 2>/dev/null || true

# 3. 5-step smoke test before 6-run ablation matrix
echo "[Stage 2/5] Running 5-step smoke test..."
N_GPUS="${N_GPUS}" bash "${SCRIPT_DIR}/cloud_smoke_test.sh"

# 4. Run 4 reward modes (seed=42, 60 steps each)
echo "[Stage 3/5] Running 4 reward ablation modes (seed=42)..."
for MODE in no_step_penalty naive_all naive_excess gated; do
  KEEP_VAL=0
  if [ "${MODE}" = "gated" ] || [ "${MODE}" = "naive_all" ]; then
    KEEP_VAL=1
  fi
  REWARD_MODE="${MODE}" SEED=42 N_GPUS="${N_GPUS}" TOTAL_STEPS=60 KEEP_MERGED_HF="${KEEP_VAL}" \
    bash "${SCRIPT_DIR}/cloud_run_reward_ablation.sh"
done

# 5. Dual-seed verification (seed=123) on naive_all and gated
echo "[Stage 4/5] Running 2nd seed (seed=123) for naive_all and gated..."
for MODE in naive_all gated; do
  REWARD_MODE="${MODE}" SEED=123 N_GPUS="${N_GPUS}" TOTAL_STEPS=60 KEEP_MERGED_HF=0 \
    bash "${SCRIPT_DIR}/cloud_run_reward_ablation.sh"
done

# 6. Trajectory error taxonomy & paired-50 & bootstrap comparison
echo "[Stage 5/5] Running trajectory attribution & paired bootstrap summary..."
python3 "${PROJECT_ROOT}/scripts/analyze_trajectories.py" \
  --baseline-jsonl "${BASE_OUT}/preds_id/multiturn_agent.jsonl" \
  --candidate-jsonl "${WORK_STORAGE}/ablation_v2/ablation_gated_seed42/preds_id/multiturn_agent.jsonl" \
  --paired-full-jsonl "${WORK_STORAGE}/ablation_v2/ablation_gated_seed42/preds_paired_full/multiturn_agent.jsonl" \
  --paired-masked-jsonl "${WORK_STORAGE}/ablation_v2/ablation_gated_seed42/preds_paired_masked/multiturn_agent.jsonl" \
  --output-md "${WORK_STORAGE}/ablation_v2/trajectory_analysis_report.md"

echo "ALL V2 EXPERIMENTS AND ANALYSES COMPLETE -> ${WORK_STORAGE}/ablation_v2"
