#!/usr/bin/env bash
# ==============================================================================
# Controlled Clip-Higher Ablation (aligned KL & loss config with GRPO baseline)
# NOTE: Dynamic Sampling (`filter_groups`) is unavailable on verl 0.5.0 `main_ppo`;
# this controlled variant isolates `clip_ratio_high=0.28` + `token-mean` while
# keeping `use_kl_loss=True` & `kl_loss_coef=0.001` identical to GRPO.
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/autodl_env.sh"

export HOPSEARCH_REWARD_MODE="${HOPSEARCH_REWARD_MODE:-gated}"
N_GPUS="${N_GPUS:-1}"
TOTAL_STEPS="${TOTAL_STEPS:-60}"
SEED="${SEED:-42}"
CKPT_DIR="${WORK_STORAGE}/checkpoints/dapo_controlled_seed${SEED}"

echo "[Sandbox] Starting Retrieval Server..."
python3 -m hopsearch_rl.retrieval.server --corpus-path "${DATA_DIR}/corpus.jsonl" --port 8000 &
RETRIEVER_PID=$!
trap 'kill ${RETRIEVER_PID} 2>/dev/null || true' EXIT
sleep 3
curl -fsS http://127.0.0.1:8000/health && echo ""

echo "[Train] Launching Controlled Clip-Higher Ablation (${TOTAL_STEPS} steps) -> ${CKPT_DIR}"
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="${DATA_DIR}/train.parquet" \
  data.val_files="['${DATA_DIR}/val.parquet','${DATA_DIR}/test_ood.parquet']" \
  data.return_raw_chat=True \
  data.seed="${SEED}" \
  data.train_batch_size=16 \
  data.max_prompt_length=1536 \
  data.max_response_length=3072 \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.clip_ratio_low=0.20 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.35 \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5 \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="${PROJECT_ROOT}/configs/search_tool_config.yaml" \
  custom_reward_function.path="${PROJECT_ROOT}/src/hopsearch_rl/rewards/verl_reward.py" \
  custom_reward_function.name=compute_score \
  trainer.default_local_dir="${CKPT_DIR}" \
  trainer.n_gpus_per_node="${N_GPUS}" \
  trainer.nnodes=1 \
  'trainer.logger=["console"]' \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.test_freq=20 \
  trainer.save_freq=20 \
  trainer.max_actor_ckpt_to_keep=1 \
  trainer.project_name="hopsearch-rl" \
  trainer.experiment_name="qwen25-3b-clip-higher-controlled"
