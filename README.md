# HopSearch-RL

**HopSearch-RL** 是一个基于 **`verl` + `SGLang`** 构建的**多跳检索与抗幻觉多步决策强化学习（Multi-turn Agentic RL）**项目。

不同于静态编排的固定流水线 RAG（如固定改写 $M$ 个子查询后单次生成），本项目将多跳问答建模为**序贯马尔可夫决策过程（MDP）**，训练语言模型（`Qwen2.5-3B-Instruct`）在多轮闭环中自主完成：**子问题拆解 $\rightarrow$ 发起检索 $\rightarrow$ 识别干扰项与失败纠错（Query Rewrite）$\rightarrow$ 证据完备时作答或证据缺失时诚实拒答（Abstention）**。

---

## 核心技术亮点（围绕三大闭环设计）

### 1. 防 Reward Hacking 的门控分层可验证奖励（Reward Design）
代码：`src/hopsearch_rl/rewards/reward_engine.py`

针对原版 `Search-R1` 纯 `0/1 EM` 奖励易引发的**搜索坍缩（Search Collapse）**、**死循环重复检索**和**缺证据强行瞎编**三大问题，设计门控分层奖励：

$$R(\tau) = \begin{cases} -1.0, & \text{协议格式非法 / 嵌套标签 / 超最大轮数未收敛} \\ R_{\text{ans}}(\hat{y}, y) - \lambda_{\text{dup}} N_{\text{dup}}(\tau) - \mathbb{I}[R_{\text{ans}} > 0.5] \cdot \lambda_{\text{step}} \max(0, T_{\text{search}} - T_{\text{min}}), & \text{协议合法} \end{cases}$$

* **零格式加分门控**：严格校验 `<think>...</think><search>...</search>` 与 `<answer>...</answer>`，格式合法本身得 `0` 分（绝不允许靠输出空壳标签拿正分），格式错误直接判 `-1.0`。
* **条件化步数惩罚（防“躺平不搜”）**：若对答错样本也无条件扣每轮检索成本，训练初期准确率低时，策略会退化为“0 次搜索直接瞎猜（`0.0 > -0.15`）”。通过指示函数 $\mathbb{I}[R_{\text{ans}} > 0.5]$ 门控，仅在答对前提下鼓励精简多余跳数；同时对同轨迹内高相似度重复查询 $N_{\text{dup}}$（$\text{Jaccard} \ge 0.85$）无条件扣分以消除死循环。
* **防“懒惰拒答”与抗幻觉机制**：训练/评测集注入 15% **关键跳文档缺失（Missing-Hop）**样本。模型若不检索直接在第 0 轮输出 `INSUFFICIENT_EVIDENCE`（懒惰拒答）判 `-0.5`；强行编造答案判 `-0.5`；至少检索核实 1 轮后确认缺失并诚实拒答得 `+1.0`。

### 2. 多步决策策略训练与环境观测遮罩（Multi-step Policy Training）
代码：`src/hopsearch_rl/protocol.py`、`src/hopsearch_rl/verl_ext/search_tool.py`、`scripts/cloud_train_*.sh`

* **Environment Observation Loss Masking**：精确切分多轮轨迹中的策略生成区间（`<think>` / `<search>` / `<answer>`，`loss_mask=1`）与检索器注入的外部文档区间（`<information>...</information>`，`loss_mask=0`），防止策略梯度被迫拟合检索文档语料分布。
* **会话级动态遮蔽检索沙盒**：`HopSearchTool` 支持按样本 `instance_id` 隔离读取 `withheld_titles`，在不污染、不复制全局检索索引的前提下，动态遮蔽拒答样本的目标跳文档。
* **GRPO vs 受控 Clip-Higher 消融**：内置多轮 **GRPO** 与受控 **Clip-Higher** 对比脚本（在 `verl 0.5.0` 上保留完整 KL 控制对齐，仅隔离 `clip_ratio_high=0.28` 与 `token-mean`；关于动态采样 `filter_groups` 在 `verl 0.5.0` `main_ppo` 中的适配边界见 [docs/preregistered_protocol.md](docs/preregistered_protocol.md)）。

### 3. 多维验证与过程级行为诊断（Verification & Behavioral Diagnostics）
代码：`src/hopsearch_rl/eval/diagnostics.py`、`src/hopsearch_rl/eval/workflow_baselines.py`

* **统一口径五范式对比**：共享 `topk=3`、`max_doc_chars=1200`、`max_context_chars=12000` 与同一套预注册宽松/严格答案抽取器，同台对比 `direct_cot`、`single_turn_rag`、`fixed_rewrite_rag`、`budget_matched_rag`（静态总预算对齐 5×3）与 `multiturn_agent`（原生 OpenAI `tools` 交互），逐样本落盘 20+ 审计字段并计算 2,000 次逐题配对 Bootstrap 95% 置信区间。
* **分布内（ID）+ 零样本分布外（OOD）+ 缺跳配对评测**：在 **HotpotQA** 上训练（1,000 条验证集经拒答泄漏审计冻结），零样本迁移至 **2WikiMultihopQA** 评测，并提供 50 题“完整证据 vs 屏蔽末跳”配对测试集。
* **过程级行为指标**：自动统计 **检索纠错恢复率（Search Recovery Rate）**、**按跳数自适应轮数分化**、**可答样本零搜索率（`answerable_zero_search_rate`）**、**重复查询率** 与全集级 **拒答 P / R / F1**。

---

## 实验结果（待 v2 统一口径重测更新）

> **口径说明**：当前仓库已升级为 **v2 统一评测口径与四模式预注册消融协议**（见 [docs/preregistered_protocol.md](docs/preregistered_protocol.md)）。下方保留的为早期 v1 试跑记录（不同基线 `topk`、严格/宽松口径与分母尚未统一，且早期 DAPO 未控制 KL/聚合变量）；待云端完成 1,000 条冻结验证集重测与四模式消融后，主表将全部替换为带 95% Bootstrap 置信区间的同一口径结果。

### v1 历史口径记录（仅供参考，不同基线与训练脚本口径存在差异）

在 42,079 段落本地检索沙盒（HotpotQA 300 条分布内验证 + 2WikiMultihopQA 300 条跨分布测试，含 15% 缺跳样本）上的 v1 早期观测：

| 方案 / 范式（v1 历史口径） | HotpotQA (ID) `EM` | HotpotQA (ID) `F1` | 2Wiki (OOD) `EM` | 2Wiki (OOD) `F1` | 平均轮数 (ID / OOD) | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Single-turn RAG` (v1) | `10.6%` | `15.8%` | `2.4%` | `6.8%` | `0.81 / 0.76` | 分母为可答子集 (`topk=2`) |
| `Fixed Rewrite RAG` (v1) | `5.5%` | `6.9%` | `0.8%` | `2.3%` | `1.09 / 0.71` | 分母为可答子集；存在列表前缀 `strip` 缺陷（v2 已修） |
| `Base Multi-turn` (GRPO Step 0) | `9.3%` | `15.5%` | `6.7%` | `12.5%` | `0.86 / 0.73` | 全集分母 (`verl` 验证口径) |
| `HopSearch-RL` (GRPO, Step 20) | `35.7%` | `47.3%` | `28.7%` | `38.1%` | `1.94 / 2.20` | 重复查询率 `0.090` |
| `HopSearch-RL` (GRPO, Step 40) | `36.3%` | `47.6%` | `26.0%` | `33.6%` | `1.66 / 1.96` | 重复查询率 `0.017` |
| `HopSearch-RL` (GRPO, Step 60) | `35.7%` | `46.0%` | `26.7%` | `33.7%` | `1.62 / 1.89` | 重复查询率 `0.007` |
| `Clip-Higher 试跑` (v1, Step 20, **未控制变量**) | `29.7%` | `41.5%` | `25.0%` | `35.4%` | `1.75 / 2.08` | **未控制变量且无 `filter_groups`，仅供参考，不作算法优劣结论** |

### v1 训练日志可视化

![Training Dynamics](docs/assets/training_dynamics.png)

![Benchmark Comparison](docs/assets/benchmark_comparison.png)

---

## Loss Masking 不变量验证

训练期间由 `verl`（`0.5.0`）的 `sglang_rollout` 在框架内部生成 `response_mask` 并遮罩环境响应；我们在本地通过 `scripts/verify_loss_masking.py`（调用 `protocol.py`）独立验证该不变量：对真实 SGLang 解码轨迹逐段对齐检查，确认 Prompt 与 `<tool_response>` / `<information>` 环境观察 token 严格保持 `loss_mask = 0`，仅策略决策区间（`<think>` / `<tool_call>` / `<answer>`）为 `loss_mask = 1`。

---

## 局限性与实验边界（Limitations）

1. **语料规模与检索难度**：当前检索沙盒聚合自 HotpotQA（`distractor`）与 2WikiMultihopQA 自带上下文段落（约 42k–50k 段），规模远小于全量 Wikipedia（约 2,100 万段），因此检索信噪比偏高、难度低于开放域全库检索。
2. **模型规模与训练长度**：当前围绕 `Qwen2.5-3B-Instruct` 开展 60–80 步实验，不能直接外推至更大参数模型或超长程（20+ 轮）多工具任务。
3. **缺证据拒答构造方式**：不可答样本通过动态屏蔽末跳支持文档（`withheld_titles`）构造并经词边界泄漏审计清洗，虽已排除答案文本直接泄漏在非屏蔽段落中的样例，但仍属于受控合成缺失分布，不等同于真实开放环境中的隐性知识缺口。
4. **单种子与统计区间含义**：v1 主线仅为单随机种子运行；v2 引入的 2,000 次配对 Bootstrap 95% 置信区间**仅反映评测样本抽样不确定性，不代表跨训练随机种子的方差**。

---

## 可复现环境与目录结构

- **已验证云端基座**：AutoDL `1×NVIDIA A800 (80GB)`，`verl==0.5.0`、`SGLang`、`PyTorch`、`Qwen/Qwen2.5-3B-Instruct`；实际有效参数已全部固化至 `scripts/cloud_*.sh`（`train_batch_size=16`, `ppo_mini_batch_size=8`, `ppo_micro_batch_size_per_gpu=2`, `log_prob_micro_batch_size_per_gpu=2`, `tensor_model_parallel_size=1`, `gpu_memory_utilization=0.35`, `ref.fsdp_config.param_offload=True`）。

```text
hopsearch-rl/
├── configs/search_tool_config.yaml          # verl 多轮工具注册配置
├── docs/
│   ├── preregistered_protocol.md            # 预注册评测口径、宽松抽取规则与坍缩判据
│   ├── experiment_design.md                 # 实验矩阵与高频设计说明
│   └── autodl_step_by_step.md               # AutoDL 云端操作手册
├── scripts/
│   ├── autodl_setup.sh                      # 国内镜像加速 + 1000-val 冻结/审计数据集构建
│   ├── cloud_smoke_test.sh                  # 5 步云端冒烟验证脚本
│   ├── cloud_run_reward_ablation.sh         # 单模式防爆盘训练 + 合并 + 统一评测脚本
│   ├── cloud_run_all_ablations.sh           # 四模式奖励消融 + 双种子复验全流程编排
│   ├── verify_loss_masking.py               # Observation Loss Masking 不变量核验
│   ├── analyze_trajectories.py              # 配对-50 测试、20 错题归因与 Bootstrap CI 分析
│   └── plot_results.py                      # 日志解析与可视化绘图
├── src/hopsearch_rl/
│   ├── protocol.py                          # 多轮契约解析与 Observation Loss Masking
│   ├── data/                                # 冻结扩容、拒答泄漏审计与 Parquet 导出
│   ├── retrieval/                           # 本地 BM25 索引与动态屏蔽 HTTP 检索沙盒
│   ├── rewards/                             # 四模式可验证奖励引擎与 verl compute_score
│   ├── verl_ext/                            # verl 0.5.0 异步 HopSearchTool 插件
│   └── eval/                                # 预注册答案抽取、五范式统一基线与诊断器
└── tests/                                   # 离线全套单元测试
```

---

## 快速开始

### 1. 本机免费开发与全量单测验证（Windows / Linux，零 GPU 依赖）

```powershell
# 运行全套单元测试（协议遮罩、防作弊奖励、动态检索沙盒、端到端工作流对比）
python -m pytest

# 生成离线多跳 + 缺跳拒答冒烟数据集（导出 verl 标准 Parquet + 语料库 + SHA256 校验清单）
$env:PYTHONPATH = "src"
python -m hopsearch_rl.data.dataset_builder --source mock --output-dir ./artifacts/local_smoke

# 启动本地检索沙盒服务（默认监听 http://127.0.0.1:8000/retrieve）
python -m hopsearch_rl.retrieval.server --corpus-path ./artifacts/local_smoke/corpus.jsonl --port 8000
```

### 2. 云端租卡（AutoDL 1×A800 80G）一键跑完 v2 冻结数据与四模式消融

```bash
# 1. 一键安装、跑单元测试、下载 Qwen2.5-3B-Instruct 并构建 1,000 验证集 + 拒答泄漏审计
bash scripts/autodl_setup.sh

# 2. 先跑 5 步冒烟测试，确认检索沙盒、SGLang Rollout 与奖励回传 100% 畅通
N_GPUS=1 bash scripts/cloud_smoke_test.sh

# 3. 运行全套 v2 预注册实验（Base 五范式统一重测 + 4 种奖励模式 60 步消融 + 双种子复验 + 轨迹归因）
tmux new-session -d -s v2 'cd /root/autodl-tmp/hopsearch-rl && bash scripts/cloud_run_all_ablations.sh > /root/autodl-tmp/v2_suite.log 2>&1 && shutdown -h now'
```

详细预注册协议见 [docs/preregistered_protocol.md](docs/preregistered_protocol.md)，消融矩阵设计与面试说明见 [docs/experiment_design.md](docs/experiment_design.md)。
