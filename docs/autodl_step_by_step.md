# AutoDL 租卡训练“傻瓜式”五步操作手册

所有国内加速镜像、`/root/autodl-tmp` 数据盘挂载和评测汇总都已经写进 `scripts/` 里了，按下面 5 步走即可，绝不踩坑：

---

### 第 1 步：在 AutoDL 网页租实例
1. 打开 AutoDL 算力市场：
   * **最省心推荐**：选 **1 张 `A800 (80GB)`** 或 **`H800 (80GB)`**（脚本里默认就是 `N_GPUS=1`）。
   * **省钱备选**：选 **2 张 `RTX 4090 (24GB)`**（后面跑脚本时把 `N_GPUS=1` 改成 `N_GPUS=2` 即可）。
2. **选择镜像**：切到「社区镜像」，搜索 **`verl`**，选一个带 **`verl + sglang`**（PyTorch 2.4/2.5/2.6）的镜像直接创建开机。

---

### 第 2 步：把 `hopsearch-rl` 传上去并一键初始化
1. 你如果已经把本地项目 `git push` 到了自己的 GitHub：
   在 AutoDL 的 JupyterLab 终端里运行：
   ```bash
   cd /root/autodl-tmp
   git clone <你的GitHub仓库地址> hopsearch-rl
   cd hopsearch-rl
   ```
   *(或者直接把桌面的 `hopsearch-rl` 压缩成 zip，拖进 JupyterLab 左侧 `/root/autodl-tmp/` 解压)*

2. 执行一键初始化（自动配置国内镜像、跑 14 个单测、把 `Qwen2.5-3B-Instruct` 和 `HotpotQA + 2WikiMultihopQA` 下载构建到 `/root/autodl-tmp` 数据盘）：
   ```bash
   bash scripts/autodl_setup.sh
   ```

---

### 第 3 步：跑 2 分钟冒烟测试（确保链路 100% 通畅再跑长任务）
```bash
N_GPUS=1 bash scripts/cloud_smoke_test.sh
```
只要看到 `step 5` 正常跑完退出，说明检索沙盒、SGLang 多轮采样和奖励函数已经完全打通！

---

### 第 4 步：跑正式训练与消融实验（建议放 `tmux` 里防网页断连）
在终端先输入 `tmux new -s rl` 进入后台会话，然后依次跑：

```bash
# 1. 主实验：Multi-turn GRPO + 门控防作弊奖励（约 4~6 小时）
N_GPUS=1 TOTAL_STEPS=180 bash scripts/cloud_train_grpo.sh

# 2. 算法进阶消融：Multi-turn DAPO（动态过滤零方差组 + Clip-Higher，约 5~6 小时）
N_GPUS=1 TOTAL_STEPS=180 bash scripts/cloud_train_dapo.sh

# 3. [可选加分项] 奖励消融：跑 60 步无条件步数惩罚，复现“搜索坍缩”反面教材曲线（约 1.5 小时）
N_GPUS=1 TOTAL_STEPS=60 bash scripts/cloud_train_ablation_collapse.sh
```

---

### 第 5 步：一键生成“简历成绩单”并关机省钱！
训练跑完后，直接执行：
```bash
bash scripts/cloud_eval_all_baselines.sh
```
它会自动：
1. 把 `verl` 的分布式权重合并成标准 HuggingFace 模型；
2. 依次对比 **原模型单轮 RAG**、**固定 3 路改写工作流 RAG（对标 EchoMind）**、**原模型多轮 Prompt**、**GRPO 模型**、**DAPO 模型** 在 **HotpotQA (ID)** 和 **2WikiMultihopQA (零样本 OOD)** 上的全部指标；
3. 在 `/root/autodl-tmp/hopsearch_workspace/eval_reports/final_resume_report.md` 生成最终 Markdown 总表！

把 `eval_reports` 文件夹下载回本地电脑后，**记得在 AutoDL 控制台点击「关机」停止计费**！
