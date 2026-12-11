# AutoDL 云端复现操作手册（v2 统一协议版）

所有国内加速镜像、`/root/autodl-tmp` 数据盘路由、冻结数据构建、受控四模式奖励消融与统一评测脚本均已封装在 `scripts/` 下，按以下 4 步即可完整复现 v2 实验。

---

### 第 1 步：租用实例与镜像选择
1. **GPU**：推荐 **1× A800 (80GB)** 或 **H800 (80GB)**（`N_GPUS=1`，免费 50GB 数据盘足够）。
2. **镜像**：选择社区镜像 `verl-project/verl/Code-Agent-RL:v1`（预装 `verl 0.5.0`、`SGLang`、`conda` 环境 `code-agent-rl`）。

---

### 第 2 步：拉取仓库并构建冻结审计数据集
```bash
conda activate code-agent-rl
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
cd /root/autodl-tmp
git clone https://github.com/peiranl32-max/hopsearch-rl.git
cd hopsearch-rl

# 安装项目（不破坏容器内 PyTorch/SGLang/verl）、跑 21 条单测、构建 hotpot_2wiki_v2（含 SHA-256 与泄露审计）
bash scripts/autodl_setup.sh
```

> **提示**：`scripts/cloud_train_grpo.sh` 已配置 `'actor_rollout_ref.actor.checkpoint.save_contents=[model]'` 与 `max_actor_ckpt_to_keep=1`，并在 `cloud_run_reward_ablation.sh` 合并权重后立即清理 FSDP 分片，避免 50GB 数据盘被优化器状态写满。

---

### 第 3 步：运行 5 步冒烟测试
```bash
N_GPUS=1 bash scripts/cloud_smoke_test.sh
```
确认检索沙盒、SGLang 多轮交互与 `verl 0.5.0` 梯度更新在 5 步内跑通。

---

### 第 4 步：运行 v2 完整消融与统一评测（建议放 `tmux` 后台）
```bash
# 单组受控消融（可选 REWARD_MODE: no_step_penalty | naive_all | naive_excess | gated）
REWARD_MODE=naive_excess SEED=42 N_GPUS=1 TOTAL_STEPS=60 KEEP_MERGED_HF=0 \
  bash scripts/cloud_run_reward_ablation.sh

# 或一键串行运行全套（Base 5 范式 + 5 步冒烟 + 4 模式 seed=42 + naive_all/gated seed=123 + 轨迹分析）
tmux new-session -d -s v2 \
  'source /root/miniconda3/etc/profile.d/conda.sh && conda activate code-agent-rl && cd /root/autodl-tmp/hopsearch-rl && bash scripts/cloud_run_all_ablations.sh > /root/autodl-tmp/v2_suite.log 2>&1; shutdown -h now'
```

跑完自动关机后，用无卡模式将 `/root/autodl-tmp/hopsearch_workspace/ablation_v2` 与 `hotpot_2wiki_v2/{manifest.json,audit_report.json}` 打包下载回本地即可。
