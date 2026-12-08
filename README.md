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
* **GRPO vs DAPO 稳定性消融**：内置多轮 **GRPO** 与 **DAPO**（`filter_groups` 动态剔除全 0/全 1 零方差样本组 + `clip_ratio_high=0.28` 抑制过早熵坍缩）双套训练脚本。

### 3. 多维验证与过程级行为诊断（Verification & Behavioral Diagnostics）
代码：`src/hopsearch_rl/eval/diagnostics.py`、`src/hopsearch_rl/eval/workflow_baselines.py`

* **跨范式同台对比**：内置 `Single-turn RAG`、`Fixed-Rewrite Workflow RAG`（固定 3 子查询并行改写去重）与 `Multi-turn Agent` 统一评测器，直接验证桥接型多跳问题（第 2 跳实体隐藏在第 1 跳文档中，静态改写无法预知桥接实体）上的结构性优势。
* **分布内（ID）+ 零样本分布外（OOD）泛化**：在 **HotpotQA** 上训练，零样本迁移至 **2WikiMultihopQA** 评测。
* **过程级行为指标**：自动统计 **检索纠错恢复率（Search Recovery Rate）**、**按跳数自适应轮数分化（`1-hop` vs `2-hop` vs `3+-hop`）**、**重复查询率** 与 **拒答 F1**。

---

## 实测实验结果（单卡 A800 80GB，`Qwen2.5-3B-Instruct`）

在 42,079 段落本地检索沙盒上，基于 **HotpotQA（300 条分布内验证集）** 与 **2WikiMultihopQA（300 条零样本跨分布测试集）**（均含 15% 缺跳拒答样本）的真实评测对比：

| 方案 / 范式 | HotpotQA (ID) `EM` | HotpotQA (ID) `F1` | 2Wiki (零样本 OOD) `EM` | 2Wiki (零样本 OOD) `F1` | 平均轮数 (ID / OOD) | 重复查询率 (ID) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Single-turn RAG（单轮检索基线）** | `10.6%` | `15.8%` | `2.4%` | `6.8%` | `0.81 / 0.76` | — |
| **Fixed Rewrite RAG（固定改写工作流）** | `5.5%` | `6.9%` | `0.8%` | `2.3%` | `1.09 / 0.71` | — |
| **Base Multi-turn（零训练多轮工具调用）** | `9.3%` | `15.5%` | `6.7%` | `12.5%` | `0.86 / 0.73` | `0.027` |
| **HopSearch-RL (GRPO, Step 20 探索期)** | `35.7%` | `47.3%` | **`28.7%`** | **`38.1%`** | `1.94 / 2.20` | `0.090` |
| **HopSearch-RL (GRPO, Step 40 精度峰值)** | **`36.3%`** | **`47.6%`** | `26.0%` | `33.6%` | `1.66 / 1.96` | `0.017` |
| **HopSearch-RL (GRPO, Step 60 效率收敛)** | `35.7%` | `46.0%` | `26.7%` | `33.7%` | **`1.62 / 1.89`** | **`0.007`** |
| **HopSearch-RL (DAPO 消融, Step 20)** | `29.7%` | `41.5%` | `25.0%` | `35.4%` | `1.75 / 2.08` | `0.057` |

**核心发现**：
1. **两阶段策略涌现**：Step 0 $\rightarrow$ 20 阶段，门控步数惩罚避免了搜索坍缩，ID `EM` 翻升 **3.8×**、零样本 OOD `EM` 翻升 **4.3×**；Step 20 $\rightarrow$ 60 阶段，在维持高准确率的同时，平均检索轮数自动精简 **16.5%**，重复冗余查询率暴降 **92%**（`0.090` $\rightarrow$ `0.007`）。
2. **协议合法率**：从零训练基线的 `45.0%`（ID）/ `33.3%`（OOD）稳定收敛至 **`100.0%`**。

### 实验可视化曲线

![Training Dynamics](docs/assets/training_dynamics.png)

![Benchmark Comparison](docs/assets/benchmark_comparison.png)

---

## 目录结构

```text
hopsearch-rl/
├── configs/search_tool_config.yaml          # verl 多轮工具注册配置
├── docs/experiment_design.md                # 实验消融矩阵、预期指标与面试核心问答
├── scripts/
│   ├── cloud_smoke_test.sh                  # AutoDL 上云 5 步冒烟验证脚本（防空跑烧钱）
│   ├── cloud_train_grpo.sh                  # Multi-turn GRPO 主训练脚本
│   └── cloud_train_dapo.sh                  # Multi-turn DAPO 消融训练脚本
├── src/hopsearch_rl/
│   ├── protocol.py                          # 多轮契约解析与 Observation Loss Masking
│   ├── data/                                # HotpotQA / 2Wiki / 缺跳拒答样本构造与 Parquet 导出
│   ├── retrieval/                           # 本地 BM25 索引与高并发 HTTP 检索沙盒服务
│   ├── rewards/                             # 防作弊分层奖励引擎与 verl compute_score 入口
│   ├── verl_ext/                            # verl AgentLoop 异步 HopSearchTool 插件
│   └── eval/                                # 固定工作流 RAG 基线与多步行为恢复率诊断器
└── tests/                                   # 全套离线单元测试与端到端冒烟测试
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

### 2. 云端租卡（AutoDL 1×A800 80G 或 2×4090 24G）一键训练

```bash
# 1. 在 verl 官方镜像容器中安装本项目
pip install -e . -r requirements-cloud.txt

# 2. 先跑 5 步冒烟测试（约 2 分钟），确认检索服务、SGLang Rollout 与奖励回传 100% 畅通
N_GPUS=1 bash scripts/cloud_smoke_test.sh

# 3. 自动构建 HotpotQA (ID) + 2WikiMultihopQA (OOD) 数据并启动 Multi-turn GRPO 主实验
N_GPUS=1 TOTAL_STEPS=180 bash scripts/cloud_train_grpo.sh

# 4. 启动 Multi-turn DAPO（Dynamic Sampling + Clip-Higher）消融实验
N_GPUS=1 TOTAL_STEPS=180 bash scripts/cloud_train_dapo.sh
```

详细消融表格设计与面试讲解要点见 [docs/experiment_design.md](docs/experiment_design.md)。
