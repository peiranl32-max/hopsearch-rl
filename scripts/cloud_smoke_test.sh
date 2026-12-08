#!/usr/bin/env bash
# ==============================================================================
# AutoDL Cloud 5-Step Smoke Test (Synced with verified A800 80GB configuration)
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/autodl_env.sh"

N_GPUS="${N_GPUS:-1}"
export HOPSEARCH_REWARD_MODE="${HOPSEARCH_REWARD_MODE:-gated}"

if [ ! -f "${SMOKE_DATA_DIR}/train.parquet" ]; then
  echo "[1/3] Building deterministic smoke dataset at ${SMOKE_DATA_DIR}..."
  python3 -m hopsearch_rl.data.dataset_builder --source mock --output-dir "${SMOKE_DATA_DIR}"
fi

echo "[2/3] Launching local Retrieval Sandbox in background on 127.0.0.1:8000..."
python3 -m hopsearch_rl.retrieval.server --corpus-path "${SMOKE_DATA_DIR}/corpus.jsonl" --port 8000 &
RETRIEVER_PID=$!
trap 'kill ${RETRIEVER_PID} 2>/dev/null || true' EXIT
sleep 2
curl -fsS http://127.0.0.1:8000/health && echo ""

echo "[3/3] Running 5-step verl + SGLang multi-turn GRPO smoke test (mode=${HOPSEARCH_REWARD_MODE})..."
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  data.train_files="${SMOKE_DATA_DIR}/train.parquet" \
  data.val_files="${SMOKE_DATA_DIR}/val.parquet" \
  data.return_raw_chat=True \
  data.train_batch_size=4 \
  data.max_prompt_length=1024 \
  data.max_response_length=2048 \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.n=4 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5 \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="${PROJECT_ROOT}/configs/search_tool_config.yaml" \
  custom_reward_function.path="${PROJECT_ROOT}/src/hopsearch_rl/rewards/verl_reward.py" \
  custom_reward_function.name=compute_score \
  trainer.default_local_dir="${WORK_STORAGE}/checkpoints/smoke" \
  trainer.n_gpus_per_node="${N_GPUS}" \
  trainer.nnodes=1 \
  'trainer.logger=["console"]' \
  trainer.total_training_steps=5 \
  trainer.test_freq=5 \
  trainer.save_freq=-1 \
  trainer.project_name="hopsearch-rl-smoke" \
  trainer.experiment_name="qwen25-3b-smoke"
