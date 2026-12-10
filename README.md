# HopSearch-RL

**基于 GRPO 的多跳检索决策 Agentic RL 后训练框架（Multi-Turn Tool-Use RL）**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![verl 0.5.0 + SGLang](https://img.shields.io/badge/RL%20Engine-verl%200.5.0%20%2B%20SGLang-orange.svg)](https://github.com/volcengine/verl)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-21%20Passed-brightgreen.svg)](#快速复现与离线验证)
[![Pre-Registered Protocol](https://img.shields.io/badge/Protocol-Pre--Registered%20v2-teal.svg)](docs/preregistered_protocol.md)

`HopSearch-RL` 是一个端到端的 **Agentic RL（智能体强化学习）** 后训练项目：基于 `Qwen2.5-3B-Instruct` 与 `verl 0.5.0 + SGLang` 训推一体引擎，通过在线多轮检索交互与 **GRPO** 优化策略权重，使 3B 模型在多跳问答（HotpotQA）及零样本跨域评测（2WikiMultihopQA）上自主决定**检索查询改写、多跳追问轮次与停止时机**。

所有 v2 评测口径、宽松答案抽取规则与搜索坍缩判据均在云端实验启动前于 [`docs/preregistered_protocol.md`](docs/preregistered_protocol.md)（锁定提交 `0cf329f`）预注册并固定。

**核心发现**：在受控四组奖励消融与双种子验证中，**逐次无条件扣分（`naive_all`）导致模型欠搜索并伴随 EM 显著下降，而仅扣除超额跳数（`naive_excess`）即可避免该退化**；答对门控（`gated`）作为可选设计项保留，但在当前设定下相对仅扣超额跳未检测到稳定的额外收益。

---

## 一、 核心实验结果（统一 v2 口径）

### 1. 统一五范式基线 vs. HopSearch-RL（`topk=3`, `max_doc_chars=1200`, `max_context_chars=12000`）

所有静态基线与多轮 RL 模型共享同一检索沙盒、答案抽取器、评分器与逐题 JSONL 落盘入口（`hopsearch_rl.eval.run_eval`）。置信区间采用 **2,000 次逐题配对 Bootstrap 95% CI**（**仅反映评测样本抽样不确定性，不包含多随机种子训练方差**）。

![Unified v2 Benchmark Comparison](docs/assets/benchmark_comparison.png)

| 模型 / 范式（基座均为 `Qwen2.5-3B-Instruct`） | HotpotQA ID Strict EM (95% CI) | ID Loose EM | ID Strict F1 | ID 合法率 | ID 均轮 / 检索 Token | 2Wiki OOD Strict EM (95% CI) | OOD Loose EM | OOD Strict F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Base / `direct_cot`（0 检索） | 6.08% `[4.62, 7.66]` | 6.08% | 7.30% | 95.05% | 0.05 / 0 | 1.52% `[0.38, 3.03]` | 1.52% | 2.05% |
| Base / `single_turn_rag`（1×3） | 11.49% `[9.35, 13.63]` | 11.82% | 17.52% | 43.92% | 1.49 / 228 | 1.14% `[0.00, 2.65]` | 1.52% | 6.35% |
| Base / `fixed_rewrite_rag`（3×3） | 12.73% `[10.59, 14.98]` | 13.63% | 17.72% | 42.57% | 3.32 / 686 | 2.27% `[0.76, 4.17]` | 2.65% | 5.92% |
| Base / `budget_matched_rag`（5×3 总预算对齐） | 12.27% `[10.14, 14.53]` | 13.18% | 18.13% | 47.75% | 5.35 / 1,188 | 2.27% `[0.76, 4.17]` | 3.03% | 6.70% |
| Base / `multiturn_agent`（原生 tools） | 0.00% `[0.00, 0.00]` | 15.65% | 0.00% | 0.00% | 1.08 / 242 | 0.00% `[0.00, 0.00]` | 6.82% | 0.00% |
| GRPO `no_step_penalty`（60 步，`seed=42`） | **44.59%** `[41.44, 47.86]` | 44.93% | 56.49% | 98.99% | 1.81 / 414 | 35.98% `[30.30, 41.67]` | 38.64% | 45.17% |
| **HopSearch-RL `gated`（60 步，`seed=42`）** | **43.36%** `[40.09, 46.73]` | **43.92%** | **56.09%** | **97.86%** | **1.60 / 363** | **41.29%** `[35.23, 47.35]` | **41.67%** | **51.54%** |

**逐题配对 Bootstrap 差值（`HopSearch-RL gated` − 对照基线，95% CI）**：
- vs. `budget_matched_rag`（总检索预算一致，15 篇）：ID Strict EM **+31.08pp** `[+27.36, +34.46]`（Loose EM **+30.74pp** `[+27.03, +34.23]`）；OOD Strict EM **+39.02pp** `[+32.58, +44.70]`（Loose EM **+38.64pp** `[+31.82, +44.70]`），同时检索 Token 消耗减少 **69.4%**（`1,188 → 363`）。
- vs. `Base multiturn_agent`（宽松口径，剥离未训练模型不遵守 `<answer>` 标签的格式差异）：ID Loose EM **+28.27pp** `[+24.77, +31.76]`；OOD Loose EM **+34.85pp** `[+28.41, +41.29]`。
- vs. `GRPO no_step_penalty`：ID Strict EM 统计持平（`-1.24pp [-4.05, +1.35]`），ID 平均检索轮数减少 **11.6%**（`-0.22` 轮，`[-0.26, -0.18]`）。

---

### 2. 四组受控奖励消融与双种子复验（60 步 GRPO，全量 888 ID / 264 OOD）

为严格检验“步数惩罚是否诱发搜索坍缩”并隔离“仅扣超额跳”与“答对门控”两个变量，我们在完全锁定超参数（`lr=1e-6`, `batch=16`, `rollout.n=8`, `kl_coef=0.001`, `verl 0.5.0`）下完整训练了 4 种奖励模式，并对 `naive_all` 与 `gated` 做了双随机种子（`seed=42` 与 `seed=123`）复验：

![Controlled 4-Mode Reward Ablation](docs/assets/reward_ablation.png)

| 奖励模式 (`HOPSEARCH_REWARD_MODE`) | Seed | Step 20 ID EM | Step 40 ID EM | **Step 60 ID EM** | Step 60 ID 轮数 | Step 60 ID 重复率 | 可答零搜索率 | **Step 60 OOD EM** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `no_step_penalty`（无步数惩罚） | 42 | 36.37% | 40.54% | **43.24%** | 1.84 | 0.030 | 0.00% | 37.12% |
| `naive_all`（每轮无条件扣 `0.05`） | 42 | 37.27% | 37.95% | **27.59%**（▼15.7pp） | **0.89** | 0.000 | **15.32%** | **23.86%**（▼13.3pp） |
| `naive_all`（双种子复验） | 123 | 40.20% | 38.29% | **30.41%**（▼12.8pp） | **1.27** | 0.010 | **3.72%** | **24.62%**（▼12.5pp） |
| `naive_excess`（无门控，仅扣超额跳） | 42 | 35.92% | 44.03% | **43.69%** | 1.51 | 0.025 | 0.00% | 34.47% |
| `gated`（答对门控，设计选项） | 42 | 40.54% | 41.78% | **41.33%** | **1.60** | 0.006 | 0.34% | **38.26%** |
| `gated`（双种子复验） | 123 | 41.10% | 37.73% | **40.43%** | **1.64** | 0.023 | 0.00% | **33.71%** |

> *上表取自 `verl` 原生 SGLang 多轮验证日志（`Step 0 / 20 / 40 / 60` 全量 888 ID / 264 OOD），6 组训练动力学曲线见下图。*

![GRPO 60-Step Online Training Dynamics](docs/assets/training_dynamics.png)

**严格对照预注册判据的实验结论**：
1. **坍缩判据核验**：按 [`docs/preregistered_protocol.md`](docs/preregistered_protocol.md) 预注册标准（需同时满足可答零搜索率持续 $\ge 35\%$ 且 EM 下降 $\ge 5.0\text{pp}$），**预注册判据未满足**（`naive_all` 在 60 步内的可答零搜索率为 `15.32%` / `3.72%`，未达到 35% 阈值）。**探索性发现是欠搜索加 EM 下降**：两个随机种子（`42` 与 `123`）下，`naive_all` 的平均检索轮数均被压低至 `0.89 / 1.27`，同期 Step 60 ID EM 较 `no_step_penalty` 下降 **12.8–15.7pp**，OOD EM 下降 **12.5–13.3pp**。
2. **变量隔离结论**：**逐次扣分导致欠搜索，只扣超额跳就能避免**——`naive_excess`（无门控，仅对超出预期跳数的检索扣分 `max(0, T - T_min)`）在 `seed=42` 上即取得 `43.69%` ID EM 与 `1.51` 平均检索轮数，完全避免了 `naive_all` 的退化。**答对门控（`gated`）作为设计选项，在当前设定与双种子对比中未检测到相对 `naive_excess` 的额外收益**（`gated` 双种子 ID EM 为 `41.33% / 40.43%`，OOD EM 为 `38.26% / 33.71%`）。

---

## 二、 数据冻结、泄露审计与错误归因

### 1. 语料来源、规模与拒答样本泄露审计
- **语料来源与难度边界**：检索库由 HotpotQA（`distractor` 分区）与 2WikiMultihopQA 题目自带上下文去重聚合构成，共 **`48,226` 段**（SHA-256 见 [`results/v2/dataset_manifest.json`](results/v2/dataset_manifest.json)）。相比全量 Wikipedia（约 2,100 万段），该语料信噪比更高、召回难度偏低，结果不可直接外推至千万级真实开放域检索库。
- **数据冻结与审计排除**：完整保留 v1 的 300 条 HotpotQA `val` 与 300 条 2Wiki `test_ood` 样本 ID 后追加 700 条 `val`；对全部缺证据样本执行标准答案泄露与二元 `yes/no` 审计（`audit_action=exclude`）：
  - `train`：`4,000 → 3,528`（检查 600 条缺证据样本，排除 **434** 条非屏蔽文档答案泄露 + **38** 条二元 `yes/no`，保留 **128** 条干净缺证据样本，占训练集 `3.6%`）
  - `val (ID)`：`1,000 → 888`（排除 **108** 条泄露 + **4** 条二元，保留 **38** 条干净缺证据样本）
  - `test_ood (OOD)`：`300 → 264`（排除 **33** 条泄露 + **3** 条二元，保留 **9** 条干净缺证据样本）

### 2. 缺证据配对测试（Paired-50）与前 20 条失败归因
在独立构造的 50 对同题对照集（`paired_50_full` 保留完整证据 vs. `paired_50_masked` 屏蔽最后一跳关键文档）上，`HopSearch-RL (gated)` 取得：
- 完整证据答对率：**18 / 50（36.0%）**；缺失证据拒答率：**5 / 50（10.0%）**；**完整答对且缺证据拒答的配对成功率：1 / 50（2.0%）**。
- 在 888 条 ID 评测的**前 20 条**失败样本归因（详见 [`results/v2/trajectory_analysis_report.md`](results/v2/trajectory_analysis_report.md)）中：**18 条**为多跳推理或 BM25 未召回关键实体导致的错误、**1 条**为格式错误、**1 条**为宽松抽取可修复的格式边界错。

---

## 三、 核心工程机制

1. **多轮闭环工具调用与沙盒隔离**（[`src/hopsearch_rl/verl_ext/search_tool.py`](src/hopsearch_rl/verl_ext/search_tool.py), [`src/hopsearch_rl/retrieval/server.py`](src/hopsearch_rl/retrieval/server.py)）：
   - 实现符合 `verl 0.5.0` `BaseTool` 协议的异步 `HopSearchTool`，按 `instance_id` 隔离每条 rollout 轨迹的 `withheld_titles`，确保同 batch 内正常样本与缺证据样本互不干扰。
2. **Observation Loss Masking 协议层单元测试**（[`scripts/verify_loss_masking.py`](scripts/verify_loss_masking.py), [`src/hopsearch_rl/protocol.py`](src/hopsearch_rl/protocol.py)）：
   - 在线训练中由 `verl` 多轮框架负责对环境返回文档（`<tool_response>` / `<information>`）置 `response_mask = 0`，避免模型拟合检索到的环境文本；[`scripts/verify_loss_masking.py`](scripts/verify_loss_masking.py) 作为**协议层单元测试**校验本地掩码构造逻辑（策略段 `mask=1`、环境观测段 `mask=0`）。
3. **可配置多模式奖励引擎**（[`src/hopsearch_rl/rewards/reward_engine.py`](src/hopsearch_rl/rewards/reward_engine.py)）：
   $$R(\tau) = \underbrace{0.6\,\text{EM} + 0.4\,\text{F1}}_{R_{\text{ans}}} - P_{\text{step}}(T_{\text{search}}, T_{\min}, R_{\text{ans}}) - \lambda_{\text{dup}} N_{\text{dup}}$$
   内置 `no_step_penalty`、`naive_all`、`naive_excess`、`gated` 四种受控模式及全套单元测试。

---

## 四、 局限性与历史记录说明

- **局限性**：
  1. **缺证据拒答能力不足（受限于样本稀疏）**：严格泄露审计排除 472 条脏样本后，训练集仅剩 `3.6%`（128/3,528）缺证据样本，导致模型虽具备较强的多跳检索与问答能力（ID 43.4% / OOD 41.3%），但缺证据拒答召回率明显偏低（ID Abstention F1 `12.5%`，Paired-50 配对成功 `1/50 = 2.0%`）；拒答能力在当前版本尚未收敛，后续需通过过采样干净缺证据样本或分阶段对齐改进。
  2. **语料规模与训练步数**：48k distractor 语料显著易低于千万级全量 Wikipedia；单卡 A800 算力限制下仅训练 60 步，且仅对 `naive_all` 与 `gated` 完成了双种子（`42 / 123`）验证，`no_step_penalty` 与 `naive_excess` 为单种子。
  3. **DAPO 历史试跑说明**：v1 阶段曾尝试运行 DAPO，但经核查 `verl 0.5.0` 的 `main_ppo` 未注册 `algorithm.filter_groups` 且 KL/loss 聚合未与 GRPO 严格对齐，属**未受控变量**，依预注册协议已从 v2 主对比表中移除。

---

## 五、 快速复现与离线验证

### 1. 本地离线验证（无需 GPU）
```bash
pip install -e .
pytest -v tests
python -m hopsearch_rl.eval.run_eval --demo-offline
python scripts/verify_loss_masking.py
```

### 2. 云端 A800 80GB 完整复现命令（`verl 0.5.0`, `Qwen2.5-3B-Instruct`）
```bash
# 1. 构建冻结 + 泄露审计后的 v2 数据集（含 SHA-256 manifest）
bash scripts/autodl_setup.sh

# 2. 运行单组 60 步受控奖励消融（可选: no_step_penalty | naive_all | naive_excess | gated）
REWARD_MODE=gated SEED=42 N_GPUS=1 TOTAL_STEPS=60 KEEP_MERGED_HF=1 \
  bash scripts/cloud_run_reward_ablation.sh

# 3. 统一 5 范式评测（仅改 --paradigm）
python -m hopsearch_rl.eval.run_eval \
  --corpus /path/to/corpus.jsonl \
  --parquet /path/to/val.parquet \
  --api-base http://127.0.0.1:8001/v1 \
  --model /path/to/merged_hf \
  --paradigm multiturn_agent \
  --topk 3 --max-doc-chars 1200 --max-context-chars 12000 \
  --predictions-dir ./preds --output ./eval_id.json
```

结构化实验汇总、数据集 SHA-256 清单、60 步训练/验证曲线数据及轨迹分析报告均已归档至 [`results/v2/`](results/v2/)。
