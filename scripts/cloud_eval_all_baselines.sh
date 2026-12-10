#!/usr/bin/env bash
# ==============================================================================
# Unified Post-Training Evaluation & Report Generator
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/autodl_env.sh"

REPORT_DIR="${WORK_STORAGE}/eval_reports_v2"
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
    --tool-call-parser qwen25 \
    --mem-fraction-static 0.65 \
    --log-level warning &
  local srv_pid=$!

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
    --topk 3 \
    --max-doc-chars 1200 \
    --max-context-chars 12000 \
    --predictions-dir "${REPORT_DIR}/preds_${tag}_id" \
    --output "${REPORT_DIR}/${tag}_id.json"

  echo "[Eval] Running [${tag}] on Zero-Shot OOD (test_ood.parquet)..."
  python3 -m hopsearch_rl.eval.run_eval \
    --corpus "${DATA_DIR}/corpus.jsonl" \
    --parquet "${DATA_DIR}/test_ood.parquet" \
    --api-base "http://127.0.0.1:${PORT}/v1" \
    --model "${serve_model_path}" \
    --paradigm "${paradigm}" \
    --topk 3 \
    --max-doc-chars 1200 \
    --max-context-chars 12000 \
    --predictions-dir "${REPORT_DIR}/preds_${tag}_ood" \
    --output "${REPORT_DIR}/${tag}_ood.json"

  kill "${srv_pid}" 2>/dev/null || true
  wait "${srv_pid}" 2>/dev/null || true
  sleep 2
}

eval_with_sglang "base_qwen25_3b" "${MODEL_PATH}" "all"

GRPO_HF="${WORK_STORAGE}/merged_models/qwen25_3b_grpo_gated"
if merge_latest_verl_ckpt "${WORK_STORAGE}/checkpoints/grpo_gated_seed42" "${GRPO_HF}"; then
  eval_with_sglang "rl_grpo_gated" "${GRPO_HF}" "multiturn_agent"
fi

SUMMARY_MD="${REPORT_DIR}/final_unified_report.md"
REPORT_DIR_ENV="${REPORT_DIR}" python3 - <<'PY' > "${SUMMARY_MD}"
import json, os
from pathlib import Path

report_dir = Path(os.environ["REPORT_DIR_ENV"])
print("# HopSearch-RL Unified Evaluation Report (v2 Strict & Loose Metrics)\n")

for split_key, split_title in [("id", "In-Distribution (HotpotQA)"), ("ood", "Zero-Shot OOD (2WikiMultihopQA)")]:
    print(f"## {split_title}\n")
    print("| Model :: Paradigm | Overall Strict EM | Overall Loose EM | Ans Strict EM | Valid Rate | Abstain F1 (S/L) | Avg Turns | Avg Ret Tokens | Zero-Search (Ans) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for jf in sorted(report_dir.glob(f"*_{split_key}.json")):
        exp_prefix = jf.stem.replace(f"_{split_key}", "")
        data = json.loads(jf.read_text(encoding="utf-8"))
        for p_name, d in data.items():
            ci = d.get("overall_strict_em_ci95", {})
            ci_str = f" [{ci.get('ci95_low', 0):.3f}, {ci.get('ci95_high', 0):.3f}]" if ci else ""
            print(
                f"| `{exp_prefix} :: {p_name}` | {d['overall_strict_em']:.4f}{ci_str} | "
                f"{d['overall_loose_em']:.4f} | {d['answerable_em']:.4f} | {d['format_valid_rate']:.3f} | "
                f"{d['abstention_f1']:.3f} / {d['abstention_loose_f1']:.3f} | "
                f"{d['avg_search_turns']:.2f} | {d['avg_retrieved_tokens']:.1f} | "
                f"{d['answerable_zero_search_rate']:.3f} |"
            )
    print("")
PY

cat "${SUMMARY_MD}"
