# Kaggle GPU 重跑记录（分支 `kaggle-reruns`）

基于 `optimize-2026-11`（a091fbf）。下面的数字全部来自实际运行的输出；没有运行过的步骤标为未运行。

## 环境说明（2026-11-24）

- 本机仓库：`F:\LLMproject` 是旧克隆（remote `Qck-KK/LLM-Project`，只有 `main`，没有
  `prepare_data.py`）。`optimize-2026-11` 分支另克隆到 `F:\PRM-kaggle`，本分支在这里。
- 原实验的缓存、权重和原始 `data/train.jsonl` / `data/val.jsonl` 都在 `F:\LLMproject`。
- **阻塞：这台机器上没有 Kaggle CLI，也没有 Kaggle 登录。** 原任务说明里的
  `kaggle kernels list --mine` 是在另一台机器（`C:\Users\zhang`）上执行的；这里的用户目录是
  `C:\Users\Zhangyian`，没有 `~/.kaggle`，也没有 `KAGGLE_*` 环境变量。我在 scratchpad 的 venv 里装了
  `kaggle` 2.2.5，只用来读 `--help`；没有登录，也没有读取任何凭证。需要在这台机器上
  `kaggle auth login` 之后才能做上传和提交。

## 步骤 0：原实验文件（本机，`F:\LLMproject`）

| 用途 | 路径 | 大小 |
|---|---|---|
| 冻结编码器 BoN 候选 embedding 缓存 | `cache/single_eval/`（1,319 个 shard + hidden_size.txt，2026-09-23） | 525 MB |
| LoRA 编码器 BoN 候选 embedding 缓存 | `cache/single_eval_lora_fixed/`（1,319 个 shard，2026-09-26） | 486 MB |
| 主结果头（lr=1e-4） | `checkpoints/final/{linear,mlp,cnn,gru,attention,attention_pe}_head.pt` | 55 MB（attention 25.7 MB、attention_pe 25.7 MB、gru 3.2 MB、cnn 1.6 MB、mlp 1.1 MB、linear 5 KB） |
| lr=3e-5 头 | `checkpoints/ablations/lr/*_lr3e-5_head.pt`（6 个） | 55 MB |
| BCE 头 | `checkpoints/ablations/bce/{linear,mlp,attention}_head.pt` | 26 MB |
| LoRA 值头 | `checkpoints/ablations/lora/linear_head.pt` | 5.5 KB |
| LoRA adapter（r=16，q/k/v/o，peft 0.21.0） | `checkpoints/ablations/lora/adapter/adapter_model.safetensors` | 552 MB |
| 原始 train/val 切分 | `data/train.jsonl`（440,208 行）/ `data/val.jsonl`（4,447 行） | 763 MB / 7.7 MB |

所有头的权重都已在本机用本分支的 `reward_heads.build_reward_head(..., 896)` 做过 `load_state_dict`
检查（CPU），全部能加载。

上传目录（已备好，**未上传**）：`F:\PRM-kaggle-upload\prm-rerun-inputs\`，共 1.7 GB：上面的两个缓存、
final / lr3e-5 / bce / lora 权重（含 adapter）、重标后的两个数据文件，以及 `code.tar`
（本分支的 `git archive`）。`dataset-metadata.json` 里 id 为 `huanlvpeise/prm-rerun-inputs`。
`kaggle datasets create --help` 写明默认就是私有（只有 `-u/--public` 才公开），所以上传命令里不加 `-u`：

```
kaggle datasets create -p F:\PRM-kaggle-upload\prm-rerun-inputs -r tar
```

### 重标数据（本机 CPU，已运行）

- `prepare_data.py relabel`：1,319 题、21,104 个候选；`label_changed` 327（302 个 0→1，25 个 1→0），
  涉及 84 题；`gold_changed` 14。输出的统计与仓库里的 `results_final/bon_relabel_stats.json` 逐字节相同。
- `prepare_data.py convert` 生成新的 `single_eval.jsonl`，并与当初建缓存用的
  `F:\LLMproject\data\single_eval.jsonl` 逐行对比：21,104 行，只有 `final_correct` 在 327 行不同，
  `steps` / `question` / `question_id` / `candidate_id` 全部一致。因此两个候选缓存仍然对应同一批
  编码步骤，可以直接重新打分（标签由 `--eval_file` 覆盖）。

## 步骤 1：BoN 重新打分（**已准备，未在 Kaggle 运行**）

- 脚本：`kaggle_runs/step1/kernel/prm_bon_rescore.py`，元数据：`kernel-metadata.json`
  （id `huanlvpeise/prm-bon-rescore-relabeled`，新笔记本，不碰已有的两个）。
- 字段依据：`kaggle kernels push --help` 写明 `--accelerator NvidiaTeslaT4` 就是 T4 x2；
  官方 `docs/kernels_metadata.md` 列出 `enable_gpu`、`enable_internet`、`is_private`、
  `machine_shape`（示例值 `NvidiaTeslaT4` = T4 x2）、`dataset_sources`。脚本按文档设成
  `enable_gpu: "true"`、`enable_internet: "true"`、`is_private: "true"`、`machine_shape: "NvidiaTeslaT4"`，
  push 时再加 `--accelerator NvidiaTeslaT4`。
- 内容：`eval.eval_bon` 跑 final（6 头）、lr3e-5（6 头）、BCE（3 头）、LoRA（linear，LoRA 缓存）四组，
  aggs min/mean/last，argmax + PRM 加权投票，k = 1/2/4/8/16，每题 20 个子集，**bootstrap 20,000 次**，
  seed 42，每组内做 Holm；`analysis.holm_bon_family` 对 frozen（final）+ LoRA 合并做 Holm；
  `eval.eval_single_from_cache --eval_file` 给每个头 × 聚合方式输出单解 AUC 和题内 AUC。
  最后用冻结编码器和 LoRA adapter 重新编码前 64 题（1,024 个候选），与上传的缓存比较余弦相似度
  （不影响主结果，失败也不终止）。
- 本机冒烟测试（只验证命令能跑通，数字不采用）：`eval_bon`、`holm_bon_family`、`eval_single_from_cache`
  在极小设置下都退出码 0。仅标签的参考行（`--references_only`，20,000 次 bootstrap）在本机 CPU 上 17 秒。
- **GPU 时长估算：约 0.5 小时以内**（打分只读缓存；主要时间是下载 Qwen2.5-0.5B 和编码 2×1,024 个候选），
  push 时用 `-t 3600` 封顶 1 小时。累计：0.5 / 20 小时。
- 结论（修标签后 LoRA 是否仍胜过多数投票）：**尚未运行，没有结论。**

## 步骤 2：题目重叠（本机 CPU，已运行）

`python prepare_data.py overlap --train F:/LLMproject/data/train.jsonl --val F:/LLMproject/data/val.jsonl`
（输出存于 `kaggle_runs/step2/overlap_output.txt`）：

| 指标 | 值 |
|---|---|
| train 行数 / 题数 | 440,208 / 45,188 |
| val 行数 / 题数 | 4,447 / 4,110 |
| 共有题目 | 4,109（val 题目中只有 1 题不在 train 里） |
| 题目出现在 train 中的 val 行 | 4,446 / 4,447 = **99.98%** |

结论：重叠不可忽略。README 里推断的情况被实测证实：报告的 held-out 步骤指标几乎全部是
"已见过的题目的新解法"，不是新题目。按任务要求，步骤 3 需要做。

## 步骤 3：按题切分重新编码 + 重训全部头（**未运行，被步骤 1 的登录问题阻塞**）

计划：Kaggle 上 `prepare_data.py split`（默认 `--split_by question`，需要 Internet 下载 Math-Shepherd），
两张 T4 各编码一半训练集，合并缓存后训练 10 个头（6 个双向 + `gru_causal`、`cnn_causal`、
`attention_causal`、`attention_pe_causal`），再跑评测链。

GPU 时长估算（**是估算，不是测量**）：
- 原 RTX 4060 上编码 44 万条约 2.5 小时；在两张 T4 上各编一半，估计每张 1.5–2 小时墙钟时间。
- 原 4060 上 6 个双向头的训练时间（`results_final/*_efficiency.json`，旧的按 shard 读取加载器）：
  linear 1,203 s、mlp 3,760 s、cnn 2,849 s、gru 6,322 s、attention 6,185 s、attention_pe 6,914 s，
  合计 27,233 s ≈ 7.6 小时。4 个因果头按对应双向头估计还要约 6 小时，合计约 13.6 小时的 4060 工作量。
  两张卡并行、T4 按比 4060 慢 1.2–1.7 倍估计，墙钟约 8–12 小时。
- 合计约 10–14 GPU 小时，2 个会话（编码 1 个，训练 + 评测 1–2 个）。加上步骤 1，累计约 11–15 小时，低于 20 小时上限。
- 注意事项：训练缓存约 12 GB，`/kaggle/working` 上限约 20 GB，会话间要通过 kernel 输出传递；
  两个训练进程各自把 12 GB 装进内存会超出 Kaggle 约 29 GB 的内存，应使用 `--merged_cache ... --mmap`。

## 步骤 4：`train_lora.py` 能否断点续训（评估，未运行任何训练）

**不能。** 读代码（`train_lora.py`）可见：
- 只在**每个 epoch 结束**时保存 adapter 和值头；报告用的设置是 `--epochs 1`，所以整个约 9.5 小时
  （4060）的过程中途不写任何东西。
- 不保存优化器（AdamW 动量）、`GradScaler`、RNG 状态，也不保存 DataLoader 的位置（`shuffle=True`，
  每次运行顺序由 `torch.manual_seed` 决定，但没有跳过已训练批次的逻辑）。
- 没有 `--resume` 参数；`build_model` 每次都从新的 LoRA 初始化开始。

耗时估算（**估算**）：原 4060 一遍约 9.5 小时；T4 按慢 1.2–1.7 倍估计约 11–16 小时。代码是单卡的
（没有 DDP），第二张 T4 用不上。所以在 Kaggle 单会话 12 小时上限下大概率跑不完，又因为没有中途
保存，一旦超时什么都留不下。

要在 Kaggle 上跑，需要先改：每 N 个批次把 adapter、值头、optimizer、scaler、RNG 状态和
已完成批次数存到 `/kaggle/working`，加 `--resume` 从中恢复并跳过已训练批次（固定的
shuffle 生成器保证顺序一致）。改完后预计 **2 个会话**，约 11–16 GPU 小时；另外还要按题切分后的
`data/train.jsonl`（步骤 3 产出），以及之后用新 adapter 重编码 val 和 BoN 缓存（每个约几十分钟）。
加上步骤 1、3，总量约 22–31 小时，会超过 20 小时上限和每周约 28 小时的配额，需要分两周或减少内容。
**等你决定。**
