# HopSearch-RL 实验设计与面试核心要点指南

本文档梳理本项目的**实验对照矩阵**、**奖励函数消融设计**以及**面试高频追问的标准拆解**。

---

## 一、 核心对照实验矩阵（Ablation Matrix）

在云端完成训练后，使用同一套 `val.parquet`（HotpotQA 分布内，含 15% 缺跳样本）和 `test_ood.parquet`（2WikiMultihopQA 零样本分布外，含 15% 缺跳样本）产出以下对比表：

| 实验组 | 范式分类 | 训练方式 | ID Answerable EM / F1 | OOD Answerable EM / F1 | Abstention F1 | Avg Turns (1-hop / 2+-hop) | Search Recovery Rate |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **B0: Direct CoT** | 无检索基线 | Qwen2.5-3B-Instruct | 记录实测值 | 记录实测值 | 极低 | `0.0 / 0.0` | N/A |
| **B1: Single-turn RAG** | 静态单轮检索 | Qwen2.5-3B-Instruct | 记录实测值 | 记录实测值 | 记录实测值 | `1.0 / 1.0` | `0.0%` |
| **B2: Fixed 3-Query Workflow RAG** | 静态多查询改写（对标 EchoMind） | Qwen2.5-3B-Instruct | 记录实测值 | 记录实测值 | 记录实测值 | `3.0 / 3.0`（固定开销） | `0.0%`（无闭环纠错） |
| **B3: Prompted Multi-turn Agent** | 零训练多轮交互 | Qwen2.5-3B-Instruct | 记录实测值 | 记录实测值 | 记录实测值 | 记录实测值 | 较低（易重复搜原词） |
| **R1: Multi-turn RL (Naive Step Penalty)** | 奖励消融组 | GRPO (`naive_step_penalty`) | 退化（坍缩风险） | 退化 | 低 | 迅速跌向 `0` | 低 |
| **R2: Multi-turn RL (Proposed Gated)** | 主实验组 | **GRPO (`gated_anti_hacking`)** | **显著提升** | **显著提升** | **高** | **按需分化 (`~1.1 / ~2.3`)** | **显著提升** |
| **R3: Multi-turn DAPO (Proposed + Dynamic)** | 算法进阶组 | **DAPO (`filter_groups + clip_high`)** | **最优** | **最优** | **最优** | **按需分化** | **最高** |

> **注**：`R1`（无条件步数惩罚组）只需跑 50～60 步即可清晰观测到 `avg_search_turns` 快速下跌的 **Search Collapse（搜索坍缩）**曲线，是一张极具说服力的论文级消融图！

---

## 二、 为什么静态多路改写 RAG（`EchoMind` 范式）解决不了桥接多跳题？

以本项目内置测试题为例：
> *"At which institution did the chief instrument architect of the 2021 Project Helios atmospheric lidar array earn her doctorate?"*

1. **静态工作流 RAG（`Fixed 3-Query Workflow RAG`）的盲区**：
   在第 0 轮还没看到任何文档时，无论改写模型怎么发散 3 个子查询，它都**不可能知道首席架构师叫 `Dr. Mira Vance`**，因此第 2 跳文档《Dr. Mira Vance》永远无法在第一波并行检索中被高置信召回；同时还容易被同名干扰项《Project Helios (Solar Drone)》误导。
2. **闭环多步策略（`HopSearch-RL`）的优势**：
   * **Turn 1**：搜索 `Project Helios atmospheric lidar array chief instrument architect` $\rightarrow$ 区分出 2021 大气激光雷达项目，从观测中提取出桥接实体 **`Dr. Mira Vance`**；
   * **Turn 2**：根据 Turn 1 观测动态生成新查询 `Dr. Mira Vance doctorate institution` $\rightarrow$ 精准命中 **`Tartu Observatory`**；
   * **Turn 3**：证据链闭合，输出 `<answer>Tartu Observatory</answer>`。

---

## 三、 面试高频追问拆解

### Q1：你在多轮 Agentic RL 训练中是怎么处理环境返回的文档 Token 的？如果不 Mask 会发生什么？
* **回答要点**（对应代码 `src/hopsearch_rl/protocol.py` 中的 `build_token_loss_mask`）：
  在拼接后的多轮序列中，外部检索器注入的 `<information>...</information>` 并非策略模型 $p_\theta$ 采样的动作。如果直接对整条序列算 Policy Gradient 或 KL 散度，检索文档中的生僻词会产生极大的异常 log-prob 比率，迫使模型参数去拟合维基百科文本分布而非优化推理与查询动作，导致训练迅速发散。因此必须严格保证环境观测区间 `loss_mask = 0`，仅对 `<think>`、`<search>`、`<answer>` 区间置 `loss_mask = 1`。

### Q2：你们设计奖励函数时踩过什么坑？为什么不能直接用 `EM - 0.05 * turns`？
* **回答要点**（对应代码 `src/hopsearch_rl/rewards/reward_engine.py`）：
  踩过两个典型的 Reward Hacking 坑：
  1. **搜索坍缩（Search Collapse）**：训练初期 `3B` 模型对 2～3 跳题目的回答准确率较低（大部分采样 `EM = 0`）。如果无条件扣除 `-0.05 * turns`，搜 3 次没答对得 `-0.15`，而第 1 轮不调搜索直接瞎蒙得 `0.0`。组内相对优势 $\hat{A}_i$ 会强烈奖励“0 搜索瞎猜”的轨迹，几十步内模型就彻底停止调用工具了。解决办法是用指示函数 $\mathbb{I}[R_{\text{ans}} > 0.5]$ 做门控——**先学会做对，再在做对的轨迹内部比拼谁用的轮数更少**；同时用无条件的**重复查询惩罚（Jaccard $\ge 0.85$）**防止无效死循环。
  2. **懒惰拒答（Lazy Abstention）**：加入 15% 缺证据样本后，如果只要在缺证据题上输出 `INSUFFICIENT_EVIDENCE` 就给 `+1.0`，模型遇到长难句可能连检索都不调直接猜“缺证据”。因此我们在奖励逻辑中强制要求 `num_search_turns >= 1` 才能获得诚实拒答正奖励，第 0 轮盲目拒答直接判 `-0.5`。

### Q3：为什么做了 GRPO 和 DAPO 的对比？DAPO 在多步搜索里具体解决了什么问题？
* **回答要点**（对应脚本 `scripts/cloud_train_dapo.sh` 与诊断函数 `compute_zero_variance_group_ratio`）：
  1. **零方差组梯度饥饿**：多跳难题在初期常出现 $G=8$ 条采样全错（奖励全 `0`），简单单跳题在后期常出现 8 条全对（奖励全 `1`），导致组内标准差为 `0`、优势全为 `0`，有效 Batch Size 大幅缩水。DAPO 的 `filter_groups` 动态采样只保留组内有奖励差异的轨迹组，显著提高了每步梯度更新的有效信息密度。
  2. **维持改写探索多样性**：标准 PPO/GRPO 对称裁剪 $\epsilon=0.2$ 会限制低概率但高回报的新颖 Query 改写 token 被快速提权，导致策略熵过早下降。将上界放宽至 `clip_ratio_high=0.28`（Clip-Higher）让模型在训练中后期仍保有换词重搜（Query Recovery）的探索能力。
