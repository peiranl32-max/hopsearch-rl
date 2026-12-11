# HopSearch-RL 实验设计与面试核心要点指南（v2 对齐版）

本文档梳理本项目的 **v2 统一对照矩阵**、**受控四模式奖励消融设计**以及**面试高频追问拆解**，结论与 [`README.md`](../README.md) 及预注册协议 [`docs/preregistered_protocol.md`](preregistered_protocol.md) 保持完全一致。

---

## 一、 v2 核心对照实验矩阵（Ablation Matrix）

在统一检索参数（`topk=3`, `max_doc_chars=1200`, `max_context_chars=12000`）与冻结审计数据集（HotpotQA ID `n=888`、2WikiMultihopQA Zero-Shot OOD `n=264`）下，各实验组设计与实测结果如下：

| 实验组 | 范式 / 模式 | 随机种子 | 核心观察（详见 `README.md` 与 `results/v2/`） |
| :--- | :--- | :---: | :--- |
| **B0: `direct_cot`** | 0 检索闭卷推理 | - | ID `6.08%` / OOD `1.52%`（验证 3B 参数记忆上限） |
| **B1: `single_turn_rag`** | 静态单轮检索（1×3） | - | ID `11.49%` / OOD `1.14%`（单轮无法跨跳召回桥接实体） |
| **B2: `fixed_rewrite_rag`** | 静态 3 路改写（3×3） | - | ID `12.73%` / OOD `2.27%` |
| **B3: `budget_matched_rag`** | 静态 5 路预算对齐（5×3） | - | ID `12.27%` / OOD `2.27%`（1,188 检索 Token，无闭环改写） |
| **B4: `multiturn_agent` (Base)** | 零训练多轮原生 tools | - | ID Loose `15.65%` / OOD Loose `6.82%`（未训练不遵循 `<answer>` 标签） |
| **A0: `no_step_penalty`** | GRPO（步数惩罚为 0） | `42` | `verl` Step 60: ID `43.24%` (1.84 轮) / OOD `37.12%`；干净后评测 ID `44.59%` / OOD `35.98%` |
| **A1: `naive_all`** | GRPO（每轮无条件扣 `0.05`） | `42`, `123` | **探索性发现**：双种子均出现严重欠搜索与 EM 下降（ID `27.59% / 30.41%`，轮数压至 `0.89 / 1.27`；预注册 35% 零搜索判据未满足） |
| **A2: `naive_excess`** | GRPO（无门控，仅扣超额跳） | `42` | `verl` Step 60: ID `43.69%` (1.51 轮) / OOD `34.47%`（**只扣超额跳即可避免欠搜索退化**） |
| **A3: `gated`（设计选项）** | GRPO（答对门控 + 超额跳） | `42`, `123` | `verl` Step 60: ID `41.33% / 40.43%` (1.60 / 1.64 轮)，OOD `38.26% / 33.71%`（相对 `naive_excess` 未检测到额外收益） |

> **关于 DAPO 的说明**：v1 阶段曾试跑 DAPO，但经核查 `verl 0.5.0` 的 `main_ppo` 未注册 `algorithm.filter_groups` 且 KL/loss 聚合与 GRPO 未对齐，属未受控变量，依预注册协议不纳入 v2 主对比矩阵。

---

## 二、 为什么静态多路改写 RAG 解决不了桥接多跳题？

以本项目内置测试题为例：
> *"At which institution did the chief instrument architect of the 2021 Project Helios atmospheric lidar array earn her doctorate?"*

1. **静态工作流 RAG（即使与多轮总预算对齐的 `budget_matched_rag`）的盲区**：
   在第 0 轮尚未看到任何文档时，无论改写多少个并行子查询，模型都无法获知桥接实体 `Dr. Mira Vance`，因此第 2 跳文档很难在首波并行召回中命中；同时易受同名干扰项误导。
2. **闭环多步策略（`HopSearch-RL`）的优势**：
   - **Turn 1**：搜索 `Project Helios atmospheric lidar array chief instrument architect` → 提取桥接实体 `Dr. Mira Vance`；
   - **Turn 2**：基于第 1 轮观测动态生成 `Dr. Mira Vance doctorate institution` → 命中 `Tartu Observatory`；
   - **Turn 3**：证据链闭合，输出 `<answer>Tartu Observatory</answer>`。

---

## 三、 面试高频追问拆解

### Q1：多轮 Agentic RL 中如何处理环境返回的文档 Token？
- 在线训练由 `verl` 多轮框架负责对环境返回文档（`<tool_response>` / `<information>`）置 `response_mask = 0`，避免策略梯度和 KL 散度拟合检索到的外部文本分布；本项目在 `src/hopsearch_rl/protocol.py` 与 `scripts/verify_loss_masking.py` 中提供了协议层单元测试以验证本地掩码构造逻辑。

### Q2：奖励消融到底验证出了什么？门控（`gated`）还有必要吗？
- **诚实、基于实测的回答**：我们在 4 组受控消融 + 双种子中发现：
  1. 逐次无条件扣分（`naive_all`）虽然在 60 步内未触及预注册的 35% 零搜索阈值，但双种子均稳定出现了欠搜索（平均轮数掉到 `0.89 / 1.27`）和 EM 下降（`-12.8pp` 到 `-15.7pp`）；
  2. 仅扣除超出预期跳数的惩罚（`naive_excess`）就已经完全避免了这一退化（ID `43.69%`，1.51 轮）；
  3. 答对门控（`gated`）作为可选设计项保留，但在当前 3B / 60 步设定下相对 `naive_excess` 未检测到额外收益。

### Q3：为什么缺证据拒答（Paired-50）目前成功率很低？
- 我们在数据冻结时做了严格的答案泄露审计，排除了训练集中 472 条“屏蔽文档后答案仍出现在非屏蔽文档中”或二元 `yes/no` 的脏样本，导致训练集最终仅剩 `3.6%`（128 / 3,528）干净缺证据样本。在极度稀疏的负样本比例下，60 步 GRPO 优先优化了占 96.4% 的可答样本，因此拒答召回率尚未收敛（Paired-50 `1/50`），这是明确的后续改进方向（如对干净拒答样本过采样或两阶段对齐）。
