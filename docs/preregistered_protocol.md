# 预注册实验协议与判定基准（v2 Unified Scientific Protocol）

本协议在任何 v2 正式云端评测或奖励消融训练启动前提前锁定并提交至 Git，确保整个项目的所有超参数、抽取规则、坍缩判据及措辞结论均**先立规矩、后看结果**，杜绝事后挑选口径。

---

## 一、 预注册宽松答案抽取规则（Deterministic Loose Extraction Cascade）

对于未严格遵守 `<answer>...</answer>` 协议或存在尾随文本的模型原始输出 $y_{\text{raw}}$，**严格口径（Strict）**直接依 [protocol.py](../src/hopsearch_rl/protocol.py) 判为格式非法（`format_valid=false`，记 `EM=0`）。**宽松口径（Loose）**按以下**固定顺序四条确定性规则**尝试抽取唯一答案字符串，若四条均未命中则标记 `extraction_failed=true`：

1. **规则 1（合法或末段 `<answer>` 标签）**：提取最后一个非空 `<answer>...</answer>` 内容（优先覆盖尾随内容导致的严格失败）。
2. **规则 2（常见显式答案前缀）**：移除 `<think>...</think>` 与 `<information>...</information>` / `<tool_response>...</tool_response>` 后，从末行起向上匹配显式前缀（大小写不敏感）：
   `(?:Final Answer|Answer|Therefore,? the answer is|So the answer is|The answer is)\s*[:：]\s*(.+)`，取首行有效文本并剥离首尾标点及引号。
3. **规则 3（拒答语义归一化）**：若剩余正文仅包含标准拒答标记 `INSUFFICIENT_EVIDENCE` 或明确声明缺少足够信息（如 `cannot be determined from the provided`、`insufficient information`、`not mentioned in the retrieved`），归一化为 `INSUFFICIENT_EVIDENCE`。
4. **规则 4（极简末句实体兜底）**：剥离思考与工具区块后，若仅余单一非空短行（$\le 12$ 个词且不包含 `<tool_call>` / `<search>` 等未闭合动作标签），取该行剥离句末句号后的结果作为宽松抽取答案。

---

## 二、 统一评测基线与对照设置

所有基线与微调检查点在 `run_eval.py` 中共享同一检索参数、答案抽取、评分与 JSONL 落盘逻辑：
- **单次检索参数**：`topk = 3`，单篇文档截断 `max_doc_chars = 1200`，拼装上下文总预算 `max_context_chars = 12000`。
- **五组统一对照范式**：
  1. `direct_cot`：0 次检索直接推理回答（验证参数记忆上限）。
  2. `single_turn_rag`：使用原问题检索 1 次（`topk = 3`）后作答。
  3. `fixed_rewrite_rag`：静态改写 3 个子查询（每条 `topk = 3`，经正则剥离列表序号后去重截断至 `max_context_chars`）后单次作答。
  4. `budget_matched_rag`：静态总预算匹配基线——一次性发起最多 5 个不重复子查询（总计最多 $5 \times 3 = 15$ 篇召回预算，与多轮 5 轮上限的检索总量对齐）去重后作答，用于剥离“总检索量”与“闭环条件改写”各自贡献。
  5. `multiturn_agent`：闭环多轮交互（最多 5 轮检索）；针对模型服务端使用与训练一致的 OpenAI `tools` 原生工具调用接口。
- **统计不确定性说明**：所有主指标与两两差值报告 **2,000 次逐题配对 Bootstrap 95% 置信区间**；明确标注该区间**仅反映评测样本抽样不确定性，不包含多随机种子训练方差**。

---

## 三、 语料库来源、难度与拒答样本审计边界

- **语料规模与难度说明**：本项目的检索语料库来源于 **HotpotQA（`distractor` 分区）与 2WikiMultihopQA 题目自带的上下文段落去重聚合**（约 42k–50k 段落），显著小于真实全量 Wikipedia 语料（约 2,100 万段落），检索信噪比偏高、难度低于开放域全库检索。该设计在控制单卡算力开销的同时能够清晰隔离多跳推理策略，但结果不可外推至千万级真实企业知识库召回难度。
- **拒答（Abstention）泄漏审计**：对每条标为 `answerable = false` 的缺失跳样本，检查标准答案字符串（按词边界归一化）是否出现在非屏蔽文档或 BM25 前 20 条召回结果中（同时检查 `yes/no` 类二元答案在单文档屏蔽下的高泄漏风险）。发现答案文本仍留在未屏蔽段落中的样本予以**排除或重标**，并在 `audit_report.json` 中如实报告清理数量。

---

## 四、 奖励消融设计与预先锁定坍缩判据

### 1. 四组受控奖励模式（其余奖励项与超参数 100% 锁定一致）

| 模式名 (`HOPSEARCH_REWARD_MODE`) | 步数惩罚项 | 验证目标 |
| :--- | :--- | :--- |
| `no_step_penalty` | $0$ | 无步数压力上限，基准对比 |
| `naive_all` | $\lambda_{\text{step}} \cdot T_{\text{search}}$ | 检验无条件全轮次扣分是否诱发搜索坍缩 |
| `naive_excess` | $\lambda_{\text{step}} \cdot \max(0, T_{\text{search}} - T_{\text{min}})$ | 隔离“答对门控”这一单一变量 |
| `gated` | $\mathbb{I}[R_{\text{ans}} > 0.5] \cdot \lambda_{\text{step}} \cdot \max(0, T_{\text{search}} - T_{\text{min}})$ | 本文主方案（答对门控效率惩罚） |

通用非步数项固定为：`format_invalid = -1.0`、`R_ans = 0.6*EM + 0.4*F1`、重复查询惩罚 `-0.15 * N_dup`（Jaccard $\ge 0.85$）、缺证据懒惰拒答 `-0.5`、幻觉回答 `-0.5`、检索核实后诚实拒答 `+1.0`。

### 2. 搜索坍缩（Search Collapse）预注册判定标准
在验证集可答样本（`answerable == True`）上，若同时满足以下两条则判定发生 **Search Collapse**：
1. **零搜索率阈值**：`answerable_zero_search_rate >= 0.35` 且在连续 $\ge 2$ 个验证检查点（如 Step 40 与 Step 60）或最终检查点持续出现；
2. **准确率实质退化**：同期可答样本严格 EM 较 `no_step_penalty` 对照组（或自身早期峰值）下降 **$\ge 5.0$ 个百分点**。

### 3. 预设结论措辞规范
- **若 `naive_all` 出现坍缩（且由第 2 个随机种子 `seed=123` 复验确认）**：可表述为“无条件步数惩罚在多跳任务上诱发了高零搜索率与准确率退化，而门控方案在维持准确率的同时避免了该坍缩”。
- **若 `naive_all` 仅单次种子坍缩而另一次未复现**：必须如实声明“仅单一随机种子下观察到坍缩，稳定性不足以断言普遍抑制坍缩”。
- **若 `naive_all` 未达到坍缩判据**：明确表述为“**在本实验设定、模型规模（3B）及 60 步训练长度内，未观察到无条件步数惩罚诱发的搜索坍缩**”，仅根据实际统计显著指标讨论门控对检索效率/准确率的真实影响。
- **关于多余检索精简**：仅当门控组在严格 EM 持平或更高（差值下界不明显劣于对照组）的前提下，稳定降低平均检索轮数或重复率时，才可报告减少比例。

### 4. 受控 DAPO 对比原则
DAPO 对比组必须将 `use_kl_loss` 与 `loss_agg_mode` 明确控制对齐，并核实 `filter_groups`（Dynamic Sampling）在当前 `verl` 版本中是否真正执行；此前未对齐超参数与缺少 `filter_groups` 的 v1 试跑记录**严禁列入 v2 主对比表**（如需展示仅在历史附录中注明“未受控变量，仅供参考”）。
