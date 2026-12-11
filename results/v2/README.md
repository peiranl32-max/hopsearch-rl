# v2 Structured Results & Per-Sample Archive

本目录完整归档 HopSearch-RL v2 全部实验产出，供第三方独立复算指标与配对 Bootstrap 置信区间：

- `dataset_manifest.json`：冻结语料库（48,226 段）与各划分（`train`/`val`/`test_ood`/`paired_50_*`）的 SHA-256 校验清单。
- `audit_report.json`：缺证据样本答案泄露与二元 `yes/no` 完整审计报告（含被排除样本明细）。
- `training_and_val_curves.json`：全部 6 组受控消融（`no_step_penalty`/`naive_all`/`naive_excess`/`gated` `seed=42`，以及 `naive_all`/`gated` `seed=123`）的 60 步训练指标与 `verl` 原生 SGLang 多轮验证曲线（Step 0/20/40/60，全量 888 ID / 264 OOD）。
- `base_eval_{id,ood}.json`、`no_step_penalty_s42_eval_{id,ood}.json`、`gated_s42_eval_{id,ood}.json`：统一 `run_eval.py` 入口汇总 JSON。
- `paired_50/`：`no_step_penalty_s42` 与 `gated_s42` 在 50 对缺证据配对集上的完整汇总 JSON。
- `per_sample/`：gzip 压缩的无损逐题 JSONL（`.jsonl.gz`），覆盖 Base 5 范式（ID/OOD）以及 `no_step_penalty_s42`、`gated_s42`（ID/OOD/Paired-50 Full & Masked）。
- `trajectory_analysis_report.md`：Paired-50 配对成功率、前 20 条失败样本归因及代表性成功/失败轨迹。
- `other_runs_prefixed_sglang_eval/`：`naive_all_seed42`、`naive_excess_seed42`、`naive_all_seed123`、`gated_seed123` 四组在修复独立 SGLang HTTP 第 2 轮双重 JSON 编码前产出的原始后评测 JSON（因 50GB 数据盘自动清理了这 4 组的中间权重，未做二次 HTTP 重测；这 4 组的干净多轮对比数据以 `training_and_val_curves.json` 中的 `verl` 原生 SGLang Step 60 验证为准）。
