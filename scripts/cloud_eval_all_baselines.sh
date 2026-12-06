#!/usr/bin/env bash
# ==============================================================================
# One-Click Post-Training Evaluation & Resume Report Generator
# 1. Merges verl FSDP sharded checkpoints (GRPO / DAPO) to HuggingFace format
# 2. Serves Base / GRPO / DAPO models sequentially via SGLang on port 8001
# 3. Evaluates Single-turn RAG, Fixed 3-Query Workflow RAG, and Multi-turn Agent
#    across both HotpotQA (ID) and 2WikiMultihopQA (Zero-shot OOD)
# 4. Writes final Markdown & JSON tables to ${WORK_STORAGE}/eval_reports/
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/autodl_env.sh"

REPORT_DIR="${WORK_STORAGE}/eval_reports"
PORT=8001
mkdir -p "${REPORT_DIR}"

merge_latest_verl_ckpt() {
  local ckpt_root="$1"
  local target_hf_dir="$2"

  if [ -f "${target_hf_dir}/config.json" ]; then
    echo "[Merge] Already merged at ${target_hf_dir}"
    return 0
  fi
  if [ ! -d "${ckpt_root}" ]; then
    echo "[Merge] Checkpoint directory ${ckpt_root} not found, skipping."
    return 1
  fi

  local latest_actor
  latest_actor=$(find "${ckpt_root}" -type d -name "actor" | sort -V | tail -n 1 || true)
  if [ -z "${latest_actor}" ]; then
    echo "[Merge] No actor shard folder found under ${ckpt_root}, skipping."
    return 1
  fi

  echo "[Merge] Merging FSDP shards ${latest_actor} -> ${target_hf_dir}..."
  python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${latest_actor}" \
    --target_dir "${target_hf_dir}"
}

eval_with_sglang() {
  local tag="$1"
  local serve_model_path="$2"
  local paradigm="$3"

  echo "------------------------------------------------------------------------------"
  echo "[Eval] Launching SGLang server for [${tag}] (${serve_model_path})..."
  python3 -m sglang.launch_server \
    --model-path "${serve_model_path}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --mem-fraction-static 0.65 \
    --log-level warning &
  local srv_pid=$!

  # Wait up to 120s for SGLang /v1/models readiness
  for _ in $(seq 1 60); do
    if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done

  echo "[Eval] Running [${tag}] on ID (val.parquet)..."
  python3 -m hopsearch_rl.eval.run_eval \
    --corpus "${DATA_DIR}/corpus.jsonl" \
    --parquet "${DATA_DIR}/val.parquet" \
    --api-base "http://127.0.0.1:${PORT}/v1" \
    --model "${serve_model_path}" \
    --paradigm "${paradigm}" \
    --output "${REPORT_DIR}/${tag}_id.json"

  echo "[Eval] Running [${tag}] on Zero-Shot OOD (test_ood.parquet)..."
  python3 -m hopsearch_rl.eval.run_eval \
    --corpus "${DATA_DIR}/corpus.jsonl" \
    --parquet "${DATA_DIR}/test_ood.parquet" \
    --api-base "http://127.0.0.1:${PORT}/v1" \
    --model "${serve_model_path}" \
    --paradigm "${paradigm}" \
    --output "${REPORT_DIR}/${tag}_ood.json"

  kill "${srv_pid}" 2>/dev/null || true
  wait "${srv_pid}" 2>/dev/null || true
  sleep 2
}

# 1. Base Qwen2.5-3B-Instruct across all 3 paradigms (Single-turn, Fixed-Rewrite Workflow, Prompted Multi-turn)
eval_with_sglang "base_qwen25_3b" "${MODEL_PATH}" "all"

# 2. Merged Multi-turn GRPO model (if trained)
GRPO_HF="${WORK_STORAGE}/merged_models/qwen25_3b_grpo_gated"
if merge_latest_verl_ckpt "${WORK_STORAGE}/checkpoints/grpo_gated" "${GRPO_HF}"; then
  eval_with_sglang "rl_grpo_gated" "${GRPO_HF}" "multiturn_agent"
fi

# 3. Merged Multi-turn DAPO model (if trained)
DAPO_HF="${WORK_STORAGE}/merged_models/qwen25_3b_dapo_gated"
if merge_latest_verl_ckpt "${WORK_STORAGE}/checkpoints/dapo_gated" "${DAPO_HF}"; then
  eval_with_sglang "rl_dapo_gated" "${DAPO_HF}" "multiturn_agent"
fi

# 4. Compile unified Markdown summary table
SUMMARY_MD="${REPORT_DIR}/final_resume_report.md"
REPORT_DIR_ENV="${REPORT_DIR}" python3 - <<'PY' > "${SUMMARY_MD}"
import json, os
from pathlib import Path

report_dir = Path(os.environ["REPORT_DIR_ENV"])
print("# HopSearch-RL Complete Evaluation Report (ID & Zero-Shot OOD)\n")

for split_key, split_title in [("id", "In-Distribution (HotpotQA + 15% Missing-Hop)"), ("ood", "Zero-Shot OOD (2WikiMultihopQA + 15% Missing-Hop)")]:
    print(f"## {split_title}\n")
    print("| Experiment / Paradigm | Ans EM | Ans F1 | Abstain F1 | Recovery Rate | Avg Turns | 1-Hop / 2-Hop / 3+-Hop | Doc Recall |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for jf in sorted(report_dir.glob(f"*_{split_key}.json")):
        exp_prefix = jf.stem.replace(f"_{split_key}", "")
        data = json.loads(jf.read_text(encoding="utf-8"))
        for p_name, d in data.items():
            hops = d.get("avg_turns_by_hop", {})
            h_str = f"{hops.get('1_hop', '-')} / {hops.get('2_hop', '-')} / {hops.get('3plus_hop', '-')}"
            rec = d.get("search_recovery_rate")
            rec_str = f"{rec:.2%}" if rec is not None else "N/A"
            doc_rec = d.get("supporting_doc_recall") or 0.0
            print(
                f"| `{exp_prefix} :: {p_name}` | {d['answerable_em']:.4f} | {d['answerable_f1']:.4f} | "
                f"{d['abstention_f1']:.4f} | {rec_str} | {d['avg_search_turns']:.2f} | {h_str} | {doc_rec:.4f} |"
            )
    print("")
PY

cat "${SUMMARY_MD}"
echo "=============================================================================="
echo "All evaluations complete! Copy your resume numbers from:"
echo "  -> ${SUMMARY_MD}"
echo "Remember to download ${REPORT_DIR} and shut down your AutoDL instance to save money!"
echo "=============================================================================="
