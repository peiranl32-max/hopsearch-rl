#!/usr/bin/env bash
# ==============================================================================
# Stage 4 Ablation Experiment: Multi-turn DAPO (Clip-Higher + Dynamic Sampling)
# Checkpoints automatically saved to ${WORK_STORAGE}/checkpoints/dapo_gated
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/autodl_env.sh"

export HOPSEARCH_REWARD_MODE="gated_anti_hacking"
N_GPUS="${N_GPUS:-1}"
TOTAL_STEPS="${TOTAL_STEPS:-180}"
CKPT_DIR="${WORK_STORAGE}/checkpoints/dapo_gated"

echo "[Sandbox] Starting Retrieval Server..."
python3 -m hopsearch_rl.retrieval.server --corpus-path "${DATA_DIR}/corpus.jsonl" --port 8000 &
RETRIEVER_PID=$!
trap 'kill ${RETRIEVER_PID} 2>/dev/null || true' EXIT
sleep 3
curl -fsS http://127.0.0.1:8000/health && echo ""

echo "[Train] Launching Multi-turn DAPO (${TOTAL_STEPS} steps) -> ${CKPT_DIR}"
python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  algorithm.filter_groups.enable=True \
  algorithm.filter_groups.metric=score \
  algorithm.filter_groups.max_num_gen_batches=8 \
  data.train_files="${DATA_DIR}/train.parquet" \
  data.val_files="['${DATA_DIR}/val.parquet','${DATA_DIR}/test_ood.parquet']" \
  data.return_raw_chat=True \
  data.gen_batch_size=64 \
  data.train_batch_size=32 \
  data.max_prompt_length=1536 \
  data.max_response_length=3072 \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=16 \
  actor_rollout_ref.actor.clip_ratio_low=0.20 \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.loss_agg_mode=token-mean \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=5 \
  actor_rollout_ref.rollout.multi_turn.tool_config_path="${PROJECT_ROOT}/configs/search_tool_config.yaml" \
  custom_reward_function.path="${PROJECT_ROOT}/src/hopsearch_rl/rewards/verl_reward.py" \
  custom_reward_function.name=compute_score \
  trainer.default_local_dir="${CKPT_DIR}" \
  trainer.n_gpus_per_node="${N_GPUS}" \
  trainer.nnodes=1 \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.test_freq=20 \
  trainer.save_freq=60 \
  trainer.project_name="hopsearch-rl" \
  trainer.experiment_name="qwen25-3b-multiturn-dapo-gated"
