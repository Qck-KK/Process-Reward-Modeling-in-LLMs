# Kaggle GPU 重跑记录（分支 `kaggle-reruns`）

基于 `optimize-2026-11`（a091fbf）。下面的数字全部来自实际运行的输出；没有运行过的步骤标为未运行，
估算都明确标为估算。

## 环境说明（2026-11-24）

- 本机仓库：`F:\LLMproject` 是旧克隆（remote `Qck-KK/LLM-Project`，只有 `main`，没有
  `prepare_data.py`）。`optimize-2026-11` 分支另克隆到 `F:\PRM-kaggle`，本分支在这里。
- 原实验的缓存、权重和原始 `data/train.jsonl` / `data/val.jsonl` 都在 `F:\LLMproject`。
- 本机 GPU：NVIDIA GeForce RTX 4060，8 GB（`nvidia-smi`）；内存 15.9 GB；Python 环境
  `F:\anaconda3\envs\Training`（torch 2.5.1 + CUDA）。原实验的编码日志和 `*_efficiency.json`
  都在本机 `F:\LLMproject`，即原报告用的就是这张 4060。
- Kaggle：用户已在本机 `kaggle auth login`（账号 huanlvpeise）；CLI 2.2.5 装在 scratchpad 的 venv 里。
  没有读取或打印任何凭证文件。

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
| 原训练 / 验证 embedding 缓存 | `cache/train_fixed/`（27,506 个 shard）/ `cache/val_fixed/`（278 个 shard） | 9.2 GB / – |

所有头的权重都已在本机用本分支的 `reward_heads.build_reward_head(..., 896)` 做过 `load_state_dict`
检查（CPU），全部能加载。

上传：`F:\PRM-kaggle-upload\prm-rerun-inputs\`（1.7 GB：两个 BoN 缓存、final / lr3e-5 / bce / lora 权重
含 adapter、重标后的两个数据文件、`code.tar` = 本分支 4617c75 的 `git archive`）已上传为
**私有**数据集 `huanlvpeise/prm-rerun-inputs`（`kaggle datasets create`，未加 `-u`；状态返回
`isPrivate: true`，目录结构保留）。

### 重标数据（本机 CPU，已运行）

- `prepare_data.py relabel`：1,319 题、21,104 个候选；`label_changed` 327（302 个 0→1，25 个 1→0），
  涉及 84 题；`gold_changed` 14。输出的统计与仓库里的 `results_final/bon_relabel_stats.json` 逐字节相同。
- `prepare_data.py convert` 生成新的 `single_eval.jsonl`，并与当初建缓存用的
  `F:\LLMproject\data\single_eval.jsonl` 逐行对比：21,104 行，只有 `final_correct` 在 327 行不同，
  `steps` / `question` / `question_id` / `candidate_id` 全部一致。因此两个候选缓存仍然对应同一批
  编码步骤，可以直接重新打分（标签由 `--eval_file` 覆盖）。

## 步骤 1：BoN 重新打分（**已运行：本机 RTX 4060，没有用 Kaggle**）

### 运行经过

- 2026-11-24 13:38 把 `kaggle_runs/step1/kernel/prm_bon_rescore.py` 提交到 Kaggle
  （`huanlvpeise/prm-bon-rescore-relabeled`，T4 x2）。一直是 `QUEUED`，没有开始运行；
  用户 15:0x 在网页上取消，15:06 状态变为 `CANCEL_ACKNOWLEDGED`。**Kaggle GPU 用量 0 小时**
  （用户截图：GPU 30h available of 30h）。
- 按用户决定改在本机跑：`kaggle_runs/step1/run_local.py --inputs F:/PRM-kaggle-upload/prm-rerun-inputs`，
  命令与 Kaggle 脚本相同，读的是同一份已上传的输入。
- **确认没有重新编码**：`eval.eval_bon`、`eval.eval_single_from_cache` 只 import `torch`、
  `eval.eval_utils`、`reward_heads`、`analysis.holm_correction`，读取缓存的 `step_hidden` 和头权重；
  `analysis.holm_bon_family` 只读 CSV。都不加载编码器。Kaggle 脚本末尾那个可选的缓存一致性检查
  （重新编码前 1,024 个候选）是唯一的编码步骤，第 1 步本身不需要，本机运行**去掉了它**，
  因此这次没有缓存一致性的数字。
- 设置：aggs min/mean/last，argmax + PRM 加权投票，k = 1/2/4/8/16，每题 20 个子集，
  bootstrap 20,000 次，seed 42；每组内 Holm（按 k 分族）；frozen(final)+LoRA 合并 Holm（每个 k 一族 42 个）。
  单解指标：`--calibration_fraction 0.5 --split_seed 42`。
- 结果：所有命令退出码 0，15:06:49 → 15:22:01，**共 15.2 分钟**（第一组 `eval_bon` 248 s）。
  输出在 `kaggle_runs/step1/output_local/`（`bon_*/bon_results.csv|json`、`single_*/<agg>/*.json`、
  `bon_holm_frozen_plus_lora.csv`、`logs/`、`run_log.txt`）；完整表格由
  `kaggle_runs/step1/tools/summarize.py` 生成到 `kaggle_runs/step1/results_tables.md`。
- 说明：bootstrap 20,000 次时单个 p 值最小约 1e-4（9.9995e-5），所以组内 Holm 后最小是
  6 × 1e-4 = 0.0006（LoRA 组）/ 36 × 1e-4 = 0.0036（final）等，合并 42 族最小 0.0042。

### 参考行（标签重标后；四组相同）

| k | 多数投票 | oracle | 随机 |
|---|---|---|---|
| 4 | 39.3% | 57.4% | 31.7% |
| 8 | 45.4% | 68.7% | 32.2% |
| 16 | 49.6% | 78.5% | 33.7% |

（N=16 的多数投票 0.4958、oracle 0.7847、随机 0.3374 与 README 里"re-graded labels"一列一致。）

### LoRA（linear 头，LoRA 缓存）：BoN 准确率 / 与多数投票之差 [95% CI]，组内 Holm p；合并 42 族 Holm p

| agg | 方法 | BoN@4 | BoN@8 | BoN@16 |
|---|---|---|---|---|
| min | argmax | 40.3 / +1.0 [+0.1, +1.9], 0.0303; 合并 0.3030 | 41.7 / −3.8 [−5.1, −2.4], 0.0006; 合并 0.0042 | 43.6 / −6.0 [−8.5, −3.6], 0.0006; 合并 0.0042 |
| min | 加权投票 | 43.2 / +3.9 [+3.3, +4.6], 0.0006; 合并 0.0042 | 47.9 / +2.4 [+1.6, +3.2], 0.0006; 合并 0.0042 | 51.6 / +2.0 [+0.4, +3.6], 0.0584; 合并 0.1947 |
| mean | argmax | 42.0 / +2.7 [+1.9, +3.6], 0.0006; 合并 0.0042 | 44.5 / −0.9 [−2.2, +0.4], 0.3148; 合并 0.6296 | 45.9 / −3.7 [−6.0, −1.4], 0.0055; 合并 0.0165 |
| mean | 加权投票 | 43.5 / +4.2 [+3.6, +4.8], 0.0006; 合并 0.0042 | 47.9 / +2.5 [+1.8, +3.1], 0.0006; 合并 0.0042 | 51.2 / +1.6 [+0.2, +3.0], 0.0584; 合并 0.2570 |
| last | argmax | 42.9 / +3.6 [+2.7, +4.4], 0.0006; 合并 0.0042 | 45.6 / +0.1 [−1.1, +1.4], 0.8418; 合并 0.8418 | 48.0 / −1.6 [−3.9, +0.7], 0.1765; 合并 1.0000 |
| last | 加权投票 | 44.1 / +4.8 [+4.1, +5.5], 0.0006; 合并 0.0042 | 48.3 / +2.9 [+2.0, +3.7], 0.0006; 合并 0.0042 | 51.7 / +2.1 [+0.5, +3.8], 0.0584; 合并 0.1752 |

N=16 三个加权投票的未校正 bootstrap p：min 0.0177、mean 0.0257、last 0.0146（CI 都不含 0，但
组内 Holm 后都是 0.0584）。

### 各组汇总：比多数投票显著好 / 显著差的选择器个数（组内 Holm，p < 0.05）

| 组 | 选择器数 | BoN@4 好 / 差 | BoN@8 好 / 差 | BoN@16 好 / 差 | 每个 k 的最佳选择器（差值 [95% CI]，Holm p） |
|---|---|---|---|---|---|
| final（lr 1e-4） | 36 | 2 / 25 | 0 / 30 | 0 / 28 | @4 attention last 加权 +1.2 [+0.6, +1.7] 0.0036；@8 同 +0.7 [+0.1, +1.4] 0.1385；@16 同 50.8%，+1.2 [−0.2, +2.6] 0.7854 |
| lr 3e-5 | 36 | 2 / 24 | 0 / 31 | 0 / 24 | @4 attention mean 加权 +1.1 [+0.5, +1.7] 0.0036；@8 attention_pe mean 加权 +0.1，1.0；@16 mlp mean 加权 +0.5 [−0.9, +1.8] 1.0 |
| BCE | 18 | 9 / 9 | 5 / 9 | 0 / 9 | @4 linear min 加权 +1.6 [+1.2, +2.1] 0.0018；@8 同 +0.8 [+0.3, +1.3] 0.0091；@16 attention last 加权 +1.3 [+0.2, +2.4] 0.2844 |
| LoRA | 6 | 6 / 0 | 3 / 1 | 0 / 2 | 见上表 |

final 组 BoN@4 显著好的两个：attention mean / last 加权投票；lr3e-5 组：attention mean、attention_pe mean
加权投票；BCE 组 @4：三个头 × 三种聚合的加权投票全部，@8：linear ×3、mlp mean、attention mean 加权投票。

合并 42 族（frozen final + LoRA，`analysis.holm_bon_family` 的输出）：
- k=4：7 个显著好、24 个显著差。好的是 frozen attention mean / last 加权投票，
  LoRA min 加权、mean argmax、mean 加权、last argmax、last 加权。
- k=8：3 个显著好（LoRA 三个加权投票，p 都是 0.0042）、31 个显著差。
- k=16：0 个显著好、29 个显著差。

### 单解 AUC（重标后的 21,104 个候选里评估一半；n = 10,552 个解，题内 AUC 用 822 题）

| 组 | 头 | min：AUC / 题内 AUC | mean：AUC / 题内 AUC | last：AUC / 题内 AUC |
|---|---|---|---|---|
| final | linear | 0.7279 / 0.6156 | 0.7142 / 0.6017 | 0.7137 / 0.5992 |
| final | mlp | 0.6533 / 0.5876 | 0.6750 / 0.5947 | 0.6936 / 0.6052 |
| final | cnn | 0.6852 / 0.5987 | 0.7021 / 0.6043 | 0.6996 / 0.6185 |
| final | gru | 0.6814 / 0.5846 | 0.6785 / 0.5782 | 0.6695 / 0.5740 |
| final | attention | 0.6388 / 0.5845 | 0.6474 / 0.6000 | 0.6579 / 0.6025 |
| final | attention_pe | 0.6303 / 0.5767 | 0.6304 / 0.5810 | 0.6305 / 0.5761 |
| **LoRA** | linear | **0.8213 / 0.6957** | **0.8272 / 0.7226** | **0.8440 / 0.7424** |

lr3e-5 和 BCE 组的单解指标（以及 AP、准确率等）见 `kaggle_runs/step1/results_tables.md`。

### 结论：修标签后 LoRA 是否仍胜过多数投票？

**取决于 N 和多重比较的范围；在 README 主张的 N=16 上，不再显著。**

- **N=16（README 原来的主张）**：LoRA 三个加权投票仍高于多数投票 +1.6 到 +2.1 个百分点
  （原标签下是 +2.1 到 +2.7），95% CI 都不含 0（下限 +0.2 到 +0.5），但**组内 6 个选择器 Holm 校正后
  p = 0.0584，不显著**；合并 42 族时 p = 0.175–0.257，也不显著。原 README 说"组内 Holm 后三个都显著"，
  这一点在修标签后不再成立。
- **N=8**：LoRA 三个加权投票 +2.4 到 +2.9 [CI 下限 +1.6 到 +2.0]，组内和合并 42 族 Holm 后都显著
  （0.0006 / 0.0042），幅度也最大；同一 N 下 PQM 冻结头（final、lr3e-5）没有一个显著好于多数投票，
  但 BCE 训练的冻结头有 5 个加权投票在组内 Holm 后显著好（最好 +0.8 [+0.3, +1.3]），所以
  "只有 LoRA 胜过多数投票"在 N=8 也要限定为与 PQM 冻结头比较。
- **N=4**：LoRA 6 个选择器全部显著好（组内），最高 +4.8 [+4.1, +5.5]；但冻结的 attention 加权投票
  （+1.2）和 BCE 的 9 个加权投票在 N=4 上也显著好，"只有 LoRA 胜过多数投票"在 N=4 不成立。
- N=16 上所有组（含 LoRA）都没有选择器显著好于多数投票。
- 单解区分能力上 LoRA 依然明显更好：题内 AUC 0.70–0.74，冻结头 0.57–0.62。
- 注意：LoRA 与所有冻结头一样，其检查点和学习率都是在与训练集题目重叠 99.98% 的 val 上选的（步骤 2）。

**本步 GPU 用量：Kaggle 0 小时；本机 RTX 4060 15.2 分钟。** 本周 Kaggle 累计：0 / 15 小时。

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

README 已按要求处理（提交 50d4d77）：顶部加了说明，所有基于 val 的数字（held-out AUC、因果、
LoRA-vs-frozen、BCE、学习率/epoch 的选择依据、seed、2048 tokens、训练预算）加了 11 处
"*[Validation-based: affected by the train/val question overlap; to be updated after the
question-grouped re-run.]*" 标注，旧数字没有删。

## 步骤 3：按题切分重新编码 + 重训全部头（**未运行；本机 vs Kaggle 的估算，等用户决定**）

已写好的 Kaggle 脚本（提交 886d15c）：`kaggle_runs/step3_encode/kernel/prm_encode_grouped.py`
（切分 + 两卡各编一半）、`kaggle_runs/step3_train/prm_train_heads.py`（两卡各训一部分头，
会话 B：6 个双向头；会话 C：4 个因果头 + `main_eval`、`causal_eval`）、`kaggle_runs/make_kernels.py`。
batch 不变：一个 16 条轨迹的缓存 shard = 一步（不设 `--batch_size`）。**都还没有提交。**

### 已测量的本机（RTX 4060）耗时

- 编码训练集：`F:\LLMproject\precompute_train_fixed.log`：440,094 条 → 27,506 shard，**149.2 分钟**。
  验证集（LoRA 版，4,445 条）1.5 分钟。
- 6 个双向头（`results_final/*_efficiency.json`，旧的按 shard 文件读取的加载器，lr 1e-4，早停）：

  | 头 | epoch（最佳） | 总时间 | 每 epoch |
  |---|---|---|---|
  | linear | 11（6） | 1,203 s | 109 s |
  | mlp | 30（30） | 3,760 s | 125 s |
  | cnn | 21（16） | 2,849 s | 136 s |
  | gru | 27（22） | 6,322 s | 234 s |
  | attention | 28（23） | 6,185 s | 221 s |
  | attention_pe | 30（30） | 6,914 s | 230 s |
  | 合计 | | **27,233 s = 7.6 h** | |

- 4 个因果头：本机**没有**测量记录（`F:\LLMproject` 里没有 `results_causal`）。

### 估算（不是测量）

共同的不确定性：新切分下早停的 epoch 数会变（最多 30 个 epoch，上限约是 linear 0.9 h、
attention_pe 1.9 h 每个头）；因果头按对应双向头的时间估计（gru+cnn+attention+attention_pe =
22,270 s ≈ 6.2 h）；评测链（`main_eval` + `causal_eval`，含 BoN 和单解，还有 val 上的评估）
参照第 1 步（16 个头 15.2 分钟）估计 0.5–1 小时。

| | 方案 A：本机 RTX 4060 | 方案 B：Kaggle T4 x2 |
|---|---|---|
| 编码 | 重新编码 ≈ 2.5 h（实测 149 min）；或**重组旧缓存**（见下），估计 < 0.5 h | 两卡各一半，T4 按比 4060 慢 1.2–1.7 倍估计 ≈ 1.5–2.1 h |
| 训练 10 个头 | 单卡顺序：7.6 h（实测）+ 6.2 h（估）≈ **13.8 h** | 两卡并行：13.8 h ÷ 2 × 1.2–1.7 ≈ **8.3–11.7 h** 墙钟 |
| 评测 | 0.5–1 h | 0.5–1 h |
| 总墙钟 | 重新编码 ≈ 17–17.5 h；重组缓存 ≈ 15 h | ≈ 10.5–15 h，**加上排队**（今天 T4 x2 排了 85 分钟没开始），3 个会话各排一次 |
| Kaggle 额度 | 0 | ≈ 10.5–15 GPU 小时（按会话时长计）；接近本周 15 h 上限，有超出风险 |
| 风险 | 本机连续占用约一天；内存 15.9 GB，合并内存缓存（`--merged_cache`）首次合并需要约 2 × 9.2 GB，会超内存，所以本机用原来的按 shard 读取加载器（就是产生上面实测时间的那个）；C 盘只剩约 2.5 GB，临时文件放 F 盘 | T4 比 4060 慢多少没有实测；12 小时会话上限，所以拆成 B、C 两个会话，会话之间靠 kernel 输出传递 9 GB 级缓存；排队时间不可控；下周 LoRA 也要用额度 |

### 一个可以省掉编码的办法（未验证）

本机 `cache/train_fixed`（27,506 shard）+ `cache/val_fixed` 合起来就是 Math-Shepherd 全集，
shard 按原文件顺序存（第 i 条有效轨迹 = shard i // 16 的第 i % 16 条；`MathShepherdStepDataset`
跳过了 114 条无法解析的行，需要按同样的规则算出对应关系）。按题重新切分只是把同一批轨迹重新分组，
所以可以从旧缓存里按轨迹取出 `step_hidden` / `step_mask` / `labels`，按新切分的顺序每 16 条重组成
新 shard，不用跑编码器。要先做的检查：(1) 新切分的每一行都能在旧文件里按内容找到；(2) 挑几百条
重新编码，与取出的旧 embedding 比较余弦相似度（同一条轨迹在不同批次里只差 padding，理论上应基本一致）。
这两项都还没做。

## 步骤 4：`train_lora.py` 断点续训（已实现并本机测试；本周不跑 LoRA）

原来的评估（改代码前）：只在每个 epoch 结束保存 adapter 和值头，报告设置是 `--epochs 1`，
所以约 9.5 小时（4060）中途不写任何东西；不保存优化器、`GradScaler`、RNG、数据位置；没有 `--resume`。

已改（提交 50d4d77）：
- 新参数 `--save_every N`（每 N 个批次保存）、`--resume`、`--time_budget_min`（到时保存并以退出码 3 结束）、
  `--stop_after_batches`（测试用）。
- `resume_state.pt` 原子写入（先写临时文件再 `os.replace`），内容：adapter（`get_peft_model_state_dict`）、
  值头、optimizer、scaler、torch / cuda / numpy / python RNG 状态，以及进度（epoch、批次、running loss、
  已见样本、窗口统计、耗时、loss 历史、记录数、batch size、seed；恢复时检查记录数、batch size、seed 一致）。
- 每个 epoch 的数据顺序由 `seed * 1000003 + epoch` 的独立生成器决定，恢复时从 `Subset(order[已训批次 × bs:])`
  继续；DataLoader 用自己的 generator（否则每次创建迭代器会消耗全局 RNG，导致恢复后结果不同）。

本机测试（小编码器，150 条记录，batch 4，2 个 epoch，CPU）：在第 15 个批次中断、以及在第 2 个 epoch
第 7 个批次中断后 `--resume`，得到的 adapter（17 个张量）、值头和 loss 历史与不中断的运行**逐位相同**。
第一次测试不相同（loss 3.5017 vs 3.5052），原因是上面说的 DataLoader 消耗全局 RNG，修复后相同。

下周额度重置后再跑。

## 步骤 3（本机方案）：重组旧缓存前的两项检查（2026-11-24，**检查 (b) 未通过，已停下**）

用户决定第 3 步在本机跑、用重组旧缓存的办法，先做两项检查，任何一项不通过就停下，不退回重新编码。
脚本在 `kaggle_runs/step3_local/`，输出复制到 `kaggle_runs/step3_local/checks/`。

环境：本机原来的编码环境（torch 2.13 / transformers 5.13）已不在。新建了 `F:\PRM-kaggle-envs\encvenv`
（`--system-site-packages` 复用 Training 环境的 torch 2.5.1 + CUDA 12.1，另装 transformers 5.13.1、
datasets 5.0.1、peft 0.21.0、accelerate 1.10.1；accelerate 新版要求 torch ≥ 2.6，所以降级）。
Training 环境没改。

### 新切分（`prepare_data.py split`，默认按题，val_fraction 0.01，seed 42；Math-Shepherd 用本机 HF 缓存离线读取）

train 439,988 行 / 44,712 题，val 4,667 行 / 477 题，共有题目 **0**（`val_row_leak_fraction` 0.0）。
合计 444,655 = 旧 train 440,208 + 旧 val 4,447。文件在 `F:\PRM-kaggle-data\step3\data\`（未入库，约 770 MB）。

### 检查 (a)：新切分每一行能否在旧文件中对上 —— **通过**

`check_mapping.py`：
- 旧文件 ↔ 旧缓存：逐个读 27,506 + 278 个旧 shard，按 `MathShepherdStepDataset` 的跳过规则，旧文件第 j 条
  保留行应在 shard j // 16 第 j % 16 条。train：440,094 条保留行全部在位，标签完全相同 389,971，
  是前缀（512 token 截断）50,123，不一致 0；val：4,445 条，相同 3,938，前缀 507，不一致 0。
  跳过 train 114 条、val 2 条。
- 新切分 ↔ 旧文件（按 `(input, label)` 内容做多重集匹配）：新 train 439,872 条保留行全部对上
  （435,467 条来自旧 train，4,405 条来自旧 val），新 val 4,667 条全部对上（4,627 / 40）；
  新 train 的 116 条跳过行全部对应旧文件里的跳过行（114 + 2），它们不需要 embedding；
  旧保留行没有多余，旧跳过行没有多余。

### 检查 (b)：随机 1,024 条重新编码，与旧 embedding 比余弦（标准 ≥ 0.99996）—— **未通过**

`check_reencode.py`：从新 train 随机抽 1,024 条（seed 42），按随机顺序每 16 条一批编码
（Qwen2.5-0.5B，fp16，max_length 512，与 `precompute_embeddings.py` 同一编码代码），与映射到的旧缓存行逐步比较。
（第一次运行因为有的轨迹在 512 token 处被截到 0 步、`min()` 报错，属于脚本错误；跳过这种行后重跑。）

| | 值 |
|---|---|
| 行数 / 步数相同的行 | 1,024 / 1,024 |
| 比较的步数 | 5,863 |
| 余弦最小值 | **0.9999396** |
| 0.01% / 0.1% / 1% 分位 | 0.9999413 / 0.9999687 / 0.9999847 |
| 中位数 / 均值 | 0.9999965 / 0.9999958 |
| 低于 0.99996 的步 | **2**（在 2 行里） |

按"所有步的最小值 ≥ 0.99996"判定，**不通过**。按用户要求停下，没有重组缓存，没有训练，没有重新编码。

### 诊断（为说明原因，只编码了少量数据）

1. **同批次重编码**（`check_samebatch.py`）：随机 64 个旧 train shard（seed 42）按**原来的批次组成**
   （同样 16 条、同样 padding）重新编码：64 个 shard 步数全部相同，5,943 步，余弦最小 0.9999624，
   0.1% 分位 0.9999729，中位数 0.9999965，均值 0.9999959，低于 0.99996 的 0 步。
   → 只换环境（torch 2.5.1 / transformers 5.13.1 对比原来的 torch 2.13）时尾部刚好在标准之上；
   换批次组成（padding 长度不同）后，均值和中位数不变，但最差的少数步降到 0.99994。
2. **BoN 冻结缓存**（第 1 步省掉的一致性检查，`check_bon_cache.py`，前 1,024 个候选 = 前 64 个 shard，
   批次组成与缓存相同）：64 个 shard 里 37 个步数不一致，**新编码总是少步**。查了几个：这些候选的文本
   超过 512 token（例如 588、608、629 token），说明旧的 `cache/single_eval` 不是用 `max_length 512`
   编码的（保留了 512 token 之后的步），而我写的检查（以及 README 里的构建命令，没写 `--max_length`，
   默认 512）都用 512。因此这项比较本身设置不对，不能说明缓存有问题。27 个步数一致的 shard：
   3,066 步，余弦最小 0.9999582、0.1% 分位 0.9999802、均值 0.9999965，低于 0.99996 的 1 步
   ——与上面一样，批次相同时环境噪声也会让个别步略低于 0.99996。
3. **BoN LoRA 缓存**：编码在合并 LoRA adapter 后的第一次矩阵乘法报错
   `CUDA error: CUBLAS_STATUS_NOT_SUPPORTED`（torch 2.5.1 + peft 0.21 + transformers 5.13.1），
   没有得到数字（`checks/bon_lora_error_tail.log`）。

小结：差异的量级在 fp16 舍入（均值 0.999996，最差 0.99994），没有发现映射或标签错误；但按 0.99996 的
最小值标准，检查 (b) 不通过，而且即使同批次，本机现在的环境也只是勉强在标准之上（BoN 那组有 1 步略低）。
0.99996 是 README 在原环境（torch 2.13）下、同批次比较时记录的数，重组缓存必然改变批次组成。
**等用户决定**（例如：接受按均值/分位数的标准继续重组；或改变标准；或其他）。

### 用户决定（2026-11-24）：修改检查 (b) 的标准，继续重组旧缓存

**新标准**：每条轨迹内各步余弦的最小值 > 0.999（用于发现错位：错位时余弦会远低于此），且全部步的余弦均值
≥ 0.99999。**修改原因**：原来的 0.99996 是 README 在同一环境、同一批次组成下比较时记录的最小值；
本检查是跨环境（见下面的更正）并且重新组批（padding 长度不同），fp16 舍入误差的尾部会更宽，
这个最小值标准不适用于这里，它要发现的错位用每条轨迹的最小值 > 0.999 就能发现。

按新标准：
- 检查 (b)（重组批次，1,024 条，torch 2.5.1）：所有步的最小值 0.9999396，所以每条轨迹的最小值都 > 0.999；
  均值 0.9999958 ≥ 0.99999。**通过。**
- 64 个 shard 同批次诊断（torch 2.5.1）：最小值 0.9999624 > 0.999，均值 0.9999959 ≥ 0.99999。**通过。**

决定：用重组旧缓存，**不重新编码训练集**（让训练缓存与评测用的 BoN 缓存同出原环境）。

**更正**：上面说"原来的编码环境不在本机"是错的。`logs_parallel/lora.log` 显示原来用的是
`F:\anaconda3\envs\node2`，其中是 Python 3.13.2、torch 2.13.0+cu126、transformers 5.13.1、peft 0.21.0，
与 README 记录的编码环境一致（我之前只看了 `Training` 环境）。在 node2 里重跑检查 (b) 和同批次诊断时，
两次都在 GPU 上报内存不足（`CUDA out of memory`，"5.58 GiB free" 却分配 76 MiB 失败），当时系统可用的
提交内存只剩约 5 GB（正在同时重组缓存），所以没有得到 node2 下的数字；上面的结论都来自 torch 2.5.1。

### BoN 评测缓存实际用的 max_length

- `cache/single_eval_lora_fixed`：**512**。依据：`F:\LLMproject\logs_parallel\lora.log` 第 586 行的命令
  `precompute_eval_embeddings.py ... --cache_dir cache/single_eval_lora_fixed ... --max_length 512`；
  shard 0 的各候选步数也与本机按 512 重新编码的结果一致。
- `cache/single_eval`（冻结编码器）：**未知**。本机没有找到它的编码日志，shard 里只有 `step_hidden`、
  `step_mask`、`final_correct`，没有 max_length 元数据。能确定的只是它**不是** 512：前 64 个 shard 里有
  37 个的候选比按 512 编码多出若干步，查过的几个候选文本长 557–629 token，旧缓存保留了 512 token 之后的步。
- 后果（记录，未处理）：冻结头和 LoRA 头在 GSM8K 上读到的长候选步数不同（冻结缓存对超过 512 token 的候选
  看到更多步），第 1 步和原报告里 frozen vs LoRA 的 BoN / 单解比较都带着这个差别。

### `CUBLAS_STATUS_NOT_SUPPORTED`（只记录，留给下周 LoRA）

- 现象：`precompute_eval_embeddings.py --lora_path checkpoints/lora/adapter --dtype float16`，
  `PeftModel.from_pretrained` + `merge_and_unload()` 成功（日志打印 "merged LoRA adapter"），随后第一次前向
  在 `torch.nn.Linear`（`F.linear`）报 `RuntimeError: CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling
  cublasLtMatmulAlgoGetHeuristic(...)`。同样的脚本不加 `--lora_path`（冻结编码器）在同一环境下正常。
- 环境：`F:\PRM-kaggle-envs\encvenv`，Python 3.11.15，torch 2.5.1（CUDA 12.1，cuDNN 9.1.0），
  transformers 5.13.1，peft 0.21.0，accelerate 1.10.1；模型 dtype float16；GPU RTX 4060 8 GB，驱动 610.88。
- 原来建 LoRA 缓存的环境是 node2（torch 2.13.0+cu126、transformers 5.13.1、peft 0.21.0），没有在 node2 里试。

### 重组缓存（`reshard.py`，不编码）—— 完成

先把旧 train / val 缓存按顺序展平成一个 fp16 步向量文件（2,520,559 + 25,540 = 2,546,099 步），再按新切分的
文件顺序每 16 条轨迹写一个新 shard（与 `precompute_embeddings.py` 相同的布局：`step_hidden` 补零、
`step_mask`、`labels` 用 −100 补齐）。19:24 → 19:30，**6.7 分钟**。

| | 行 | shard | 步 |
|---|---|---|---|
| 新 train（`F:\PRM-kaggle-data\step3\cache\train_grouped`） | 439,872 | 27,492 | 2,519,566 |
| 新 val（`...\val_grouped`） | 4,667 | 292 | 26,533 |

步数合计 2,546,099，与旧缓存相同。抽查（`verify_reshard.py`，seed 0）：train 2,002 行、val 2,000 行，
与映射到的旧缓存行的 `step_hidden`（逐位）、`step_mask`、标签全部相同，shard 数与预期相同。

### 训练 10 个头（本机 RTX 4060，`train_driver.py`）

协议同报告：`run_experiments.train_step`（lr 1e-4、最多 30 epoch、patience 5、seed 42、zeta 4.0、PQM），
一个 16 条轨迹的 shard = 一步（不设 `--batch_size`），`--loader shards`（原来的按 shard 读文件加载器）。
工作目录 `F:\PRM-kaggle-data\step3\repo`（本分支代码的副本，`cache/train_fixed`、`cache/val_fixed` 用目录联接
指向新缓存，`data/val.jsonl` 是新 val）。每个头训完后在新 val 的 held-out 一半上算步骤指标
（`eval.eval_step_metrics`，`--calibration_fraction 0.5 --split_seed 42`），追加一行并 commit。
`final_eval_loss` 是最佳 epoch 在新 val 上的开发集损失。

| 头 | epoch | 最佳 epoch | 早停 | 训练时间 | final_eval_loss | 新 val held-out 步骤 ROC-AUC | AP |
|---|---|---|---|---|---|---|---|
| linear | 16 | 11 | True | 2592 s (43.3 min wall) | 2.8285 | 0.7690 | 0.7619 |
| mlp | 8 | 3 | True | 1460 s (24.4 min wall) | 2.6595 | 0.7885 | 0.7836 |
| cnn | 8 | 3 | True | 1559 s (26.1 min wall) | 2.5560 | 0.7970 | 0.7969 |
| gru | 16 | 11 | True | 5132 s (85.6 min wall) | 2.5356 | 0.8090 | 0.7998 |
| attention | 10 | 5 | True | 2538 s (42.4 min wall) | 2.5671 | 0.8003 | 0.7889 |
| attention_pe | 11 | 6 | True | 3136 s (52.3 min wall) | 2.5845 | 0.7914 | 0.7774 |
| cnn_causal | 11 | 6 | True | 1694 s (28.3 min wall) | 2.6279 | 0.7916 | 0.7874 |
| gru_causal | 14 | 9 | True | 3047 s (50.9 min wall) | 2.6046 | 0.7900 | 0.7892 |
| attention_causal | 8 | 3 | True | 2289 s (38.2 min wall) | 2.6449 | 0.7700 | 0.7609 |
| attention_pe_causal | 8 | 3 | True | 2356 s (39.4 min wall) | 2.6450 | 0.7746 | 0.7678 |

### 评测（新 val + GSM8K BoN，2026-11-25 02:44–03:25，本机，全部退出码 0）

命令（工作目录 `F:\PRM-kaggle-data\step3\repo`，Training 环境）：
`python run_experiments.py --only main_eval causal_eval --bootstrap_samples 20000`，共 25 步。
输出（不含 `*_predictions.pt`）复制到 `kaggle_runs/step3_local/results/eval/`，日志 `eval.log`；
表格由 `kaggle_runs/step3_local/tools/summarize_eval.py` 生成，完整表见
`kaggle_runs/step3_local/results_tables.md`。"旧"数字：步骤指标和 val 解答级指标来自本分支已提交的
`results_final/`（旧的、与 train 重叠的 val）；GSM8K 数字来自步骤 1 本机重打分（`final` 运行）。
新 val 的 held-out 一半：2,333 条轨迹 / 13,196 步 / 2,332 个解答。

**步骤级 ROC-AUC（新 val vs 旧重叠 val）**

| 头 | 新 val [95% CI] | 旧 val | 差 |
|---|---|---|---|
| linear | 0.7690 [0.7530, 0.7845] | 0.7672 | +0.002 |
| mlp | 0.7885 [0.7728, 0.8040] | 0.8374 | −0.049 |
| cnn | 0.7970 [0.7805, 0.8131] | 0.8486 | −0.052 |
| gru | 0.8090 [0.7924, 0.8251] | 0.8527 | −0.044 |
| attention | 0.8003 [0.7825, 0.8176] | 0.8692 | −0.069 |
| attention_pe | 0.7914 [0.7735, 0.8086] | 0.8651 | −0.074 |

只有 1,000 个参数不到的 linear 不变；容量越大的头掉得越多，排序也变了：旧 val 上 attention 最好，
新 val 上 gru 最好。15 对两两比较 Holm 后显著 8 对：linear 低于其余 5 个头；mlp 低于 cnn、gru；
gru 高于 attention_pe。gru、attention、cnn 之间没有显著差别。

val 解答级 ROC-AUC（agg = min）同样：linear 0.7133（旧 0.7158），其余 0.758–0.784（旧 0.821–0.865）。

**因果头 vs 双向头按前缀打分（步骤 ROC-AUC，Holm family `prefix`，4 对）**：cnn_causal 比 cnn 前缀
高 +0.0415 [+0.0334, +0.0497]，p_Holm 0.0004；gru、attention、attention_pe 三对不显著
（−0.0020、+0.0095、+0.0024；p_Holm 1.0、0.215、1.0）。

**GSM8K 单解答（agg = min，calibration 一半）**：整体 ROC-AUC 0.645–0.721，题内 ROC-AUC 0.561–0.615
（步骤 1 旧头：0.630–0.728、0.577–0.616）。按题切分重训没有让冻结头的题内区分能力变好，
仍明显低于步骤 1 中 LoRA 的 0.6957–0.7424。

**GSM8K BoN（k = 4/8/16，组内 Holm，每组：双向 36 个选择器、因果 24 个）**

- 双向头：没有任何选择器显著好于多数投票；显著差于多数投票的有 30/36/30 个。最好的是 mlp 和 cnn 的
  mean + weighted_vote，N=16 时 48.5%（多数投票 49.6%），差 −1.1 [−2.4/−2.6, +0.3/+0.4]，p_Holm 0.2754。
- 因果头：24/24/24 个选择器全部显著差于多数投票。
- 与步骤 1（旧头）相比，结论不变：冻结头在 N ≥ 8 时不胜过多数投票。旧头 N=16 有几个 weighted_vote
  与多数投票持平或略高（attention last +1.2、mean +1.1，均不显著）；新头这些都变成负值。

**这次没有覆盖**：frozen + LoRA 合并的 42 个选择器 Holm family 需要在新切分上重训的 LoRA，留给下周。

### 冻结头消融重训（按题切分，本机，2026-11-27 起）

用户决定：先跑冻结头的消融（BCE、zeta、seeds、lr），跳过 60 epoch 上限那组（`long`：mlp 和
attention_pe 在新切分上第 8、11 个 epoch 就早停了，未到 30 的上限）。`train_driver.py --groups bce zeta seeds lr`，
顺序同 `run_experiments.training_steps`，共 25 次训练；协议同主实验，只改各组的那个变量，`--loader shards`。
每次训完在新 val 的 held-out 一半上算步骤指标，追加一行并 commit。BCE 行的 `final_eval_loss` 是 BCE 损失，
不能和 PQM 行比较。训练完后跑 `run_experiments.py --only ablation_eval main_eval_lr3e-5 --bootstrap_samples 20000`。

| 运行 | epoch | 最佳 epoch | 早停 | 训练时间 | final_eval_loss | 新 val held-out 步骤 ROC-AUC | AP |
|---|---|---|---|---|---|---|---|
| bce/linear | 16 | 11 | True | 1755 s (29.5 min wall) | 0.5619 | 0.7803 | 0.7748 |
| bce/mlp | 19 | 14 | True | 2277 s (38.0 min wall) | 0.5350 | 0.7986 | 0.8022 |
| bce/attention | 8 | 3 | True | 1674 s (28.0 min wall) | 0.5301 | 0.8051 | 0.8066 |
| zeta/linear_z2 | 16 | 11 | True | 2115 s (35.3 min wall) | 2.0132 | 0.7638 | 0.7560 |
| zeta/linear_z8 | 16 | 11 | True | 2116 s (35.4 min wall) | 4.7055 | 0.7689 | 0.7609 |
| zeta/attention_z2 | 8 | 3 | True | 2037 s (34.0 min wall) | 1.8492 | 0.7894 | 0.7744 |
| zeta/attention_z8 | 16 | 11 | True | 4393 s (73.3 min wall) | 4.0735 | 0.8045 | 0.7927 |
| seeds/attention_s43 | 16 | 11 | True | 4678 s (78.1 min wall) | 2.6032 | 0.7952 | 0.7869 |
| seeds/attention_s44 | 10 | 5 | True | 3159 s (52.7 min wall) | 2.5510 | 0.7968 | 0.7905 |
| seeds/cnn_s43 | 8 | 3 | True | 1809 s (30.3 min wall) | 2.5667 | 0.8016 | 0.7997 |
| seeds/cnn_s44 | 15 | 10 | True | 3026 s (50.5 min wall) | 2.5600 | 0.8028 | 0.7988 |
| seeds/mlp_s43 | 14 | 9 | True | 2470 s (41.3 min wall) | 2.6534 | 0.7918 | 0.7852 |
| seeds/mlp_s44 | 15 | 10 | True | 2146 s (35.9 min wall) | 2.6477 | 0.7947 | 0.7888 |
| lr/linear_lr3e-5 | 18 | 13 | True | 2240 s (37.4 min wall) | 2.8376 | 0.7664 | 0.7586 |
| lr/mlp_lr3e-5 | 16 | 11 | True | 2258 s (37.7 min wall) | 2.6364 | 0.7971 | 0.7952 |
| lr/cnn_lr3e-5 | 13 | 8 | True | 1979 s (33.1 min wall) | 2.5269 | 0.8065 | 0.8020 |
| lr/gru_lr3e-5 | 16 | 11 | True | 4017 s (67.0 min wall) | 2.5458 | 0.8105 | 0.8019 |
| lr/attention_lr3e-5 | 8 | 3 | True | 1921 s (32.1 min wall) | 2.5731 | 0.7933 | 0.7812 |
| lr/attention_pe_lr3e-5 | 8 | 3 | True | 1990 s (33.2 min wall) | 2.5567 | 0.7959 | 0.7866 |
| lr/linear_lr3e-4 | 11 | 6 | True | 1363 s (22.8 min wall) | 2.8403 | 0.7651 | 0.7555 |
| lr/mlp_lr3e-4 | 14 | 9 | True | 2014 s (33.6 min wall) | 2.6613 | 0.7890 | 0.7850 |
| lr/cnn_lr3e-4 | 16 | 11 | True | 2447 s (40.9 min wall) | 2.5431 | 0.8030 | 0.8019 |
| lr/gru_lr3e-4 | 17 | 12 | True | 4176 s (69.7 min wall) | 2.5492 | 0.8073 | 0.8063 |
| lr/attention_lr3e-4 | 17 | 12 | True | 4130 s (68.9 min wall) | 2.5714 | 0.7916 | 0.7828 |
| lr/attention_pe_lr3e-4 | 8 | 3 | True | 2038 s (34.0 min wall) | 2.6335 | 0.7814 | 0.7693 |

### 消融评测（按题切分，`ablation_eval` + `main_eval_lr3e-5`，2026-11-28）

25 个消融全部训完，31 步评测全部 exit 0。完整表格见
`kaggle_runs/step3_local/results_ablations.md`（由 `tools/summarize_ablations.py` 生成）；原始输出在
`kaggle_runs/step3_local/results/eval/results_ablations/`、`results_final_lr3e-5/`，日志（.gitignore 忽略 *.log，未提交）在
`F:/PRM-kaggle-data/step3/ablation_driver.log`、`ablation_eval.log`。都是新 val held-out 一半（2,333 条轨迹，13,196 步），bootstrap 20,000。

- **PQM vs BCE**（Holm 族 = 同一个头）：BCE 在三个头上 AUC 都更高。linear 差 −0.0114 [−0.0158, −0.0069]，p_Holm 0.0003；
  mlp −0.0101 [−0.0176, −0.0024]，p_Holm 0.0208；attention −0.0048 [−0.0126, +0.0031]，p_Holm 0.2330，不显著。
  AP 三个都显著更低（−0.0129 / −0.0187 / −0.0177，p_Holm 0.0003 / 0.0003 / 0.0030）。与旧切分方向一致。
- **zeta**（基准 4）：zeta=2 显著更差（linear −0.0052，p_Holm 0.0006；attention −0.0109，p_Holm 0.0092）；
  zeta=8 与 4 无显著差（z4 − z8：linear +0.0001，p_Holm 0.9134；attention −0.0042，p_Holm 0.5364）。
  旧切分上显著更差的是 linear z=2 和 attention z=8，新切分上 attention z=8 不再显著。
- **seeds 42/43/44**（attention、cnn、mlp）：同头三个种子 AUC 跨度 attention 0.7952–0.8003、cnn 0.7970–0.8028、
  mlp 0.7885–0.7947。族内（同一种子比头）只有 cnn > mlp 在三个种子上都显著（+0.0085 / +0.0098 / +0.0082，
  p_Holm 0.0072 / 0.0385 / 0.0384）；attention 与 cnn、mlp 在任何种子上都不显著。
- **学习率**（基准 1e-4，族 = 同一个头）：3e-5 显著好于 1e-4 的有 mlp（+0.0086，p_Holm 0.0036）、cnn（+0.0095，p_Holm 0.0060）；
  显著差于 1e-4 的有 linear（−0.0026，p_Holm 0.0112）。3e-4 对 1e-4 在 AUC 上没有一个显著。
  gru、attention、attention_pe 的三个学习率之间只有 attention_pe 3e-5 > 3e-4（+0.0145，p_Holm 0.0048）。
  开发集损失 3e-5 比 1e-4 低的有 3/6 个头（mlp、cnn、attention_pe），3e-4 比 1e-4 低的 1/6（cnn）。
- **GSM8K BoN**（Holm 在各 run 内）：BCE 18 个选择器在 k=4/8/16 显著好于多数投票 9/7/0、显著差 9/9/9
  （旧 run 9/5/0、9/9/9）；BoN@16 最好的是 attention min weighted vote 50.7%（+1.1，p_Holm 0.3402）。
  lr 3e-5 的 36 个选择器显著好 1/0/0、显著差 28/33/28（旧 run 2/0/0、24/31/24）；BoN@16 最好 cnn mean weighted vote 50.0%（+0.4，p_Holm 1.0）。
- **lr 3e-5 主评测**：步骤 ROC-AUC 0.7664–0.8105（gru 最高），GSM8K single-solution（min）pooled 0.666–0.716、
  within-question 0.584–0.616。

### 2048 token 检查：失败，已停

`run_2048.sh` 在消融链结束后启动（11:48:20），编码这一步失败，exit 4。原因：node2 环境在 `HF_HUB_OFFLINE=1` 下找不到
`Qwen/Qwen2.5-0.5B` 的本地缓存（`LocalEntryNotFoundError`，`~/.cache/huggingface/hub` 下没有 `models--Qwen*`，
`HF_HOME`/`HF_HUB_CACHE` 未设置）。没有生成任何 2048 缓存（`cache/val_2048` 为空），后面的对比没有运行。
日志：`F:/PRM-kaggle-data/step3/val2048.log`（未提交）。要继续需要先把模型放进本地缓存（下载约 1 GB）或指定已有的本地模型路径。

### 2048 token 检查：重跑（2026-11-28）

用户同意后，用 node2 的 `huggingface_hub.snapshot_download` 下载 `Qwen/Qwen2.5-0.5B`（snapshot
`060db6499f32faf8b98477b0a26969ef7d8b9987`，model.safetensors 988,097,824 字节）到
`~/.cache/huggingface/hub`，再原样重跑 `run_2048.sh`（13:13:56 开始，13:31:21 `2048 DONE`，exit 0）。原编码用的 snapshot
未知，这里是下载当天的版本。编码：4,667 条 → 292 shards，2.0 min；中途有一条 CUDA allocator OOM 警告
（申请 293,601,280 字节失败），没有中断，shard 数与 512 缓存相同。

lr 1e-4 的 6 个头，同一 checkpoint 在 512 缓存和 2048 缓存上打分，held-out 2,333 条轨迹，bootstrap 20,000，Holm 族 = 同一个头。
两臂各用自己的有效步：512 有 13,196 步，2048 有 14,318 步，所以不是同一组步上的比较。

| 头 | 512 ROC-AUC | 2048 ROC-AUC | 2048 − 512 [95% CI] | p_Holm | 512 AP | 2048 AP | AP 2048 − 512 | p_Holm |
|---|---|---|---|---|---|---|---|---|
| linear | 0.7690 | 0.7827 | +0.0137 [+0.0085, +0.0188] | 0.0006 | 0.7619 | 0.7580 | −0.0040 | 0.0020 |
| mlp | 0.7885 | 0.8004 | +0.0119 [+0.0069, +0.0166] | 0.0006 | 0.7836 | 0.7792 | −0.0043 | 0.0020 |
| cnn | 0.7970 | 0.8076 | +0.0106 [+0.0058, +0.0152] | 0.0006 | 0.7969 | 0.7923 | −0.0047 | 0.0012 |
| gru | 0.8090 | 0.8232 | +0.0142 [+0.0083, +0.0198] | 0.0006 | 0.7998 | 0.7993 | −0.0005 | 0.7537 |
| attention | 0.8003 | 0.8175 | +0.0172 [+0.0106, +0.0239] | 0.0006 | 0.7889 | 0.7928 | +0.0039 | 0.4260 |
| attention_pe | 0.7914 | 0.8069 | +0.0155 [+0.0101, +0.0206] | 0.0006 | 0.7774 | 0.7762 | −0.0012 | 0.7228 |

ROC-AUC 6/6 显著更高；AP 3/6 显著（都是 2048 更低），另 3 个不显著。旧切分上同一检查是 −0.002 到 +0.008、都不显著。
结果：`kaggle_runs/step3_local/results/eval/results_val2048/`；日志 `F:/PRM-kaggle-data/step3/val2048_rerun.log`（未提交）。
| long/mlp_e60 | 8 | 3 | True | 1699 s (28.4 min wall) | 2.6595 | 0.7885 | 0.7836 |
| long/attention_pe_e60 | 11 | 6 | True | 3124 s (52.2 min wall) | 2.5845 | 0.7914 | 0.7774 |

### 60 epoch（`long`）组（按题切分，2026-11-28）

`train_driver.py --groups long` 后跑 `run_experiments.py --only long_eval --bootstrap_samples 20000`，两步都 exit 0（日志
`F:/PRM-kaggle-data/step3/long_driver.log`、`long_eval.log`，未提交）。两个运行的结果行见上面的训练表。

- mlp_e60：8 个 epoch 早停（最佳第 3 个），final_eval_loss 2.6595；attention_pe_e60：11 个 epoch 早停（最佳第 6 个），2.5845。
  与 30 epoch 主实验的 epoch 数、最佳 epoch、损失完全相同。
- `long_eval`（held-out 2,333 条轨迹，13,196 步）：两个头 e30 与 e60 的 ROC-AUC / AP 相同
  （mlp 0.7885 / 0.7836，attention_pe 0.7914 / 0.7774），差值 +0.0000，p_Holm 1.0。
- 用 `torch.equal` 比较两组 checkpoint 的每个张量：mlp、attention_pe 都完全相同。`train_from_cache.py` 没有学习率调度器，
  学习率不变，而且两个头都在第 30 个 epoch 之前就早停了，所以把上限从 30 提到 60 在这个设置下不改变训练。
- 结果：`kaggle_runs/step3_local/results/eval/results_ablations/long*`。

## LoRA（按题切分，本机，2026-11-28）：冒烟测试失败，已停下

计划：用 node2（torch 2.13.0+cu126、transformers 5.13.1、peft 0.21.0，原来建 LoRA 缓存的环境）跑
`run_experiments.py` 的 `lora` 组（`train_lora.py --epochs 1 --batch_size 4 --max_length 512 --lr 1e-4 --zeta 4.0 --seed 42`，
再用 adapter 编码 val 和 BoN 候选），之后 `lora_eval`。正式跑约 9.5 小时之前先做冒烟测试：`--max_records 400 --save_every 50`，
输出到 `F:/PRM-kaggle-data/step3/lora_smoke/`（不在仓库里），然后用得到的 adapter 编码 48 条 val、3 条 single_eval。

准备：工作目录里没有 `data/train.jsonl`，建了硬链接 `repo/data/train.jsonl` → `F:/PRM-kaggle-data/step3/data/train.jsonl`
（按题切分的 train，439,988 行；新旧两个路径都能完整读出 439,988 行）。`data/val.jsonl` 与 `step3/data/val.jsonl` 逐字节相同。

结果：三次尝试都没有走到第一个保存点，所以 adapter 编码那两步都因 `adapter_config.json` 不存在而失败，CUBLAS 问题没有测到。
1. `FileNotFoundError: data/train.jsonl`（硬链接用 bash 里的 `cmd //c mklink /H` 没建成；改用 PowerShell `New-Item -ItemType HardLink` 建好）。
2. 读 train.jsonl 时 `OSError: [Errno 22] Invalid argument`（`dataset.py` 第 48 行 `for line in f`）。随后单独用 node2 读两个路径都正常。
3. 模型加载、`[dataset] skipped 116 unparseable records`、`400 trajectories` 之后，第一个批次报
   `fatal : Memory allocation failure`，接着 `torch.AcceleratorError: CUDA error: unknown error`（`train_lora.py` 第 70 行 `align_labels`）。

原因判断：系统内存不够，不是 GPU 显存。失败后查到：物理内存 15.9 GB、空闲 6.6 GB；提交内存 22.90 GB / 28.7 GB，
只剩 5.8 GB；页面文件 `C:\pagefile.sys` 13,062 MB，而 C 盘只剩 6.3 GB。所有进程的私有内存加起来 18.6 GB，
其中没有遗留的 python 进程，占用分散在 Discord、Edge、Claude 等桌面程序上。GPU 当时只用了 1,244 MiB / 8,188 MiB。
`train_lora.py` 会先把整个 train.jsonl（763 MB）读进内存再取前 `max_records` 条，所以即使冒烟测试也要按全量数据占内存。
第 2 次的 Errno 22 很可能也是同一原因，但没有证实。

没有改代码，没有改系统设置。要继续，需要先腾出内存（关掉不用的程序，或者调大页面文件 / 换到 F 盘），再从冒烟测试重来。

### LoRA：页面文件挪到 F 盘后重跑冒烟测试，通过；正式运行已开始（2026-11-28）

- 用户以管理员身份运行 `F:/PRM-kaggle-data/step3/move_pagefile.ps1`（关闭自动管理，新建 `F:\pagefile.sys` 16,384 / 32,768 MB）。
  未重启时 F 盘页面文件已生效，C 盘的仍在（5,867 MB），提交内存上限 23.8 → 37.7 GB。
- 实测 LoRA 进程开训前的提交内存：读入 train.jsonl 后 1.39 GB，加载 fp32 模型后 4.63 GB（峰值 5.55），放上 GPU 后 6.85 GB。
- 冒烟测试（node2，400 条，100 批）：exit 0，0.7 min，loss 4.5956（第 25 批）→ 2.1547（第 100 批）；用该 adapter 编码 48 条 val、
  3 条 single_eval 都 exit 0，node2 里没有出现 `CUBLAS_STATUS_NOT_SUPPORTED`。
- 正式运行：`kaggle_runs/step3_local/run_lora.sh`（报告参数 + `--save_every 2000 --resume`，之后 `run_experiments --only lora lora_eval`）。
  439,872 条轨迹，109,968 批；前 200 批 1.2 min，按此约 11 小时。日志 `F:/PRM-kaggle-data/step3/lora_train.log`、`lora_eval.log`。

### LoRA 正式运行：跑完（exit 0），但训练在第 ~74,300 批发散、没有恢复；结果记录，README 不更新，已停下（2026-11-29）

运行：`run_lora.sh`，11-28 21:41 开训，11-29 07:32 训完（590.3 min，峰值显存 2,374 MB，中途没有中断、没有用到 resume），
07:46 编码 + `lora_eval` 结束。编码：val 4,667 条 → 292 shards（1.4 min），single_eval 21,104 条 → 1,319 shards（6.5 min），
node2 里没有 CUBLAS 错误。结果拷到 `kaggle_runs/step3_local/results/eval/results_ablations/`（`lora/`、`bon_lora/`、
`lora_vs_frozen*.json/csv`、`bon_holm_frozen_plus_lora.csv`）。

**训练发散**（`lora_train.log`，每 200 批的滑动 loss）：第 74,000 批 2.1932 → 74,200 批 2.5193 → 74,400 批 3.2593，
之后一直在 3.07–3.20（第 109,800 批 3.1022），没有回落。发散前（第 10,200–74,000 批）在 2.05–2.39。全 epoch 平均 train_loss 2.5454。
`step_loss` 里没有 NaN/inf。`resume_state.pt` 每 2,000 批覆盖一次，所以没有发散前的检查点。

对照：原切分上同样参数的 LoRA（`F:/LLMproject/logs_parallel/lora.log`）也有一次跳升——第 90,000 批 2.1607 → 95,000 批 3.1385、
100,000 批 3.1391，然后 105,000 批 2.4754、110,000 批 2.0887 回落；平均 train_loss 2.3512。也就是说这组参数（lr 1e-4、constant）
本来就不稳定，原来那次碰巧在 epoch 结束前恢复了，这次没有。

**按题切分 held-out（2,333 条轨迹，13,196 步，bootstrap 20,000，Holm family all，3 对）**：

| arm | step ROC-AUC [95% CI] | AP [95% CI] |
|---|---|---|
| lora_linear | 0.6827 [0.6682, 0.6967] | 0.6787 [0.6604, 0.6966] |
| frozen_linear | 0.7690 [0.7530, 0.7845] | 0.7619 [0.7401, 0.7831] |
| frozen_attention | 0.8003 [0.7825, 0.8176] | 0.7889 [0.7654, 0.8118] |

| A − B | ROC-AUC 差 [95% CI] | p_Holm | AP 差 | p_Holm |
|---|---|---|---|---|
| lora_linear − frozen_linear | −0.0863 [−0.1035, −0.0691] | 0.0003 | −0.0832 | 0.0003 |
| lora_linear − frozen_attention | −0.1176 [−0.1375, −0.0978] | 0.0003 | −0.1102 | 0.0003 |
| frozen_linear − frozen_attention | −0.0313 [−0.0431, −0.0198] | 0.0003 | −0.0270 | 0.0040 |

（原切分、原 LoRA：lora_linear − frozen_linear +0.0779。）

**GSM8K BoN（`bon_lora`，6 个选择器，k=1/2/4/8/16）**：majority 32.0 / 32.3 / 39.3 / 45.4 / 49.6，random k=16 33.7，oracle k=16 78.5。
argmax 在 k=16 只有 29.0–29.8%（低于 random），比 majority 低 19.8–20.5 点；weighted_vote k=16 47.2–47.8%（−1.8 到 −2.4 点）。
6 个选择器在 k=4/8/16 全部 Holm 显著差于 majority（within-run p_Holm 0.0006–0.0030），k=2 没有显著差别。
frozen + LoRA 合并 42 个选择器（`bon_holm_frozen_plus_lora.csv`）：k=2 36 个更好（全是冻结头，p_Holm 0.0042）、0 个更差；
k=4 0 / 36 更差；k=8 0 / 42；k=16 0 / 36。

判断：这次的 LoRA 头是发散后的模型，数字反映的是这次训练失败，不能拿来代替原报告里的 LoRA 结论，也不能说明"按题切分后 LoRA 不如冻结头"。
所以 README 里 LoRA 部分仍保持"原切分、未重跑"的说法，没有改。要得到可用的按题切分 LoRA 结果，需要重新训练（约 10 小时），
是否重跑、是否改设置（例如换 seed、加梯度裁剪或学习率调度，但这些都偏离报告参数）留给用户决定。

### LoRA 第 2 次（同样的报告参数）：又不稳定，比第 1 次好但仍差于冻结头；已停下（2026-11-30）

按用户要求用报告参数重跑（`run_lora.sh` 原样）。第 1 次的输出都改名为 `*_run1_diverged` 保留（工作目录里的 checkpoint、
results、两个 LoRA 缓存和三个日志）；仓库里第 1 次的结果移到 `results/eval/results_ablations/lora_run1_diverged/`，
标准路径（`lora/`、`bon_lora/`、`lora_vs_frozen*`、`bon_holm_frozen_plus_lora.csv`）现在是第 2 次的。

- 不是逐位复现：前 2,000 批的 10 个 loss 记录点里 7 个在小数点后第 4 位不同（例如第 1,400 批 2.8346 vs 2.8352），
  其余 3 个相同。所以 GPU 上这段训练不完全确定，没有停，跑完了。
- 11-29 14:16 开训，11-30 00:40 训完（623.2 min，峰值显存 2,374 MB，没有中断），00:55 编码 + `lora_eval` 结束。
  编码 val 4,667 条 → 292 shards，single_eval 21,104 条 → 1,319 shards。
- **训练又不稳定，位置不同**：第 40,200 批之前在 2.1–2.25 左右（第 40,200 批 2.1321）；第 40,800 批 2.3998、42,000 批 2.7542，
  回落到第 45,600 批 2.4430；第 60,000 批 2.9318；第 72,000 批 3.1260；最高第 82,000 批 3.3321；第 90,000 批之后 2.80–3.10
  （最后一个记录点第 109,800 批 2.7967）。全 epoch 平均 train_loss 2.7185（第 1 次 2.5454，原切分 2.3512）。

**按题切分 held-out（2,333 条轨迹，13,196 步，bootstrap 20,000，Holm family all）**：

| arm | step ROC-AUC [95% CI] | AP [95% CI] |
|---|---|---|
| lora_linear（第 2 次） | 0.7431 [0.7250, 0.7611] | 0.7454 [0.7244, 0.7656] |
| frozen_linear | 0.7690 [0.7530, 0.7845] | 0.7619 [0.7401, 0.7831] |
| frozen_attention | 0.8003 [0.7825, 0.8176] | 0.7889 [0.7654, 0.8118] |

| A − B | ROC-AUC 差 [95% CI] | p_Holm | AP 差 | p_Holm |
|---|---|---|---|---|
| lora_linear − frozen_linear | −0.0259 [−0.0386, −0.0134] | 0.0003 | −0.0165 | 0.0310 |
| lora_linear − frozen_attention | −0.0572 [−0.0718, −0.0428] | 0.0003 | −0.0435 | 0.0003 |
| frozen_linear − frozen_attention | −0.0313 [−0.0431, −0.0198] | 0.0003 | −0.0270 | 0.0080 |

（第 1 次 lora_linear 0.6827；原切分 lora_linear − frozen_linear +0.0779。）

**GSM8K BoN（`bon_lora`）**：argmax k=16 30.3–30.6%（majority 49.6，random 33.7），比 majority 低 19.0–19.3 点；
weighted_vote k=16 46.5–48.1%（−1.4 到 −3.1 点）。k=4/8/16 里除 mean weighted_vote k=4（−0.5，p_Holm 0.0549）外全部 Holm 显著差于 majority；
k=2 都不显著。frozen + LoRA 42 个选择器合并：k=2 36 个更好（全是冻结头）/ 0 更差；k=4 0 / 35；k=8 0 / 42；k=16 0 / 35。

判断：两次都在 epoch 中途出现 loss 持续升高（第 1 次第 ~74,300 批，第 2 次第 ~40,800 批起），原切分那次也有一次（第 90,000–100,000 批）
只是在结束前恢复了。按报告参数（lr 1e-4、恒定学习率、无梯度裁剪）在新切分上没能得到稳定的 LoRA；两次的 LoRA 头都显著差于冻结 linear，
但都是训练不稳定之后的模型，不能当作"LoRA 本身不如冻结头"的证据。README 的 LoRA 部分仍未改。要继续，需要改训练设置（偏离报告参数），
由用户决定。

### LoRA 第 3 次：加梯度裁剪（偏离报告参数），已开始（2026-11-30）

用户同意后改 `train_lora.py`：
- 新参数 `--max_grad_norm`（默认 0 = 不裁剪，即报告设置，原命令行为不变）。>0 时在 `scaler.unscale_` 之后对 adapter + 值头的
  全局梯度范数做 `clip_grad_norm_`；日志每行多打印本窗口被裁剪的步数和最大范数，`lora_training.json` 记录
  `max_grad_norm`、`n_clipped_steps`、`max_grad_norm_seen`；resume 时检查 `max_grad_norm` 一致（旧的 resume 文件按 0 处理）。
- **修了一个原有的 bug**：在 CUDA 上 `--resume` 会报 `TypeError: RNG state must be a torch.ByteTensor`——`torch.load(map_location="cuda")`
  把保存的 RNG 状态搬到了 GPU 上。步骤 4 的"逐位相同"测试是在 CPU 上做的，所以没暴露；前两次全量运行都没中断，没受影响，
  但它们万一中断其实无法续训。现在 `set_rng_state` 先 `.cpu()`。

冒烟测试（node2，400 条，`--max_grad_norm 1.0`，第 60 批 `--stop_after_batches` 中断后 `--resume` 续到第 100 批）：exit 3 → exit 0，
续训正常。裁剪前梯度范数很大：最大 173.27，100 批里 92 批被裁剪（第 1 个窗口 17/25，之后每个窗口 25/25），train_loss 2.8387。
也就是说阈值 1.0 在这里几乎每步都生效，效果接近把每步梯度归一化，不只是截掉偶发的尖峰。

正式运行：`kaggle_runs/step3_local/run_lora_clip.sh`（= `run_lora.sh` + `--max_grad_norm 1.0`）。第 2 次的输出都改名为 `*_run2_unstable`
（工作目录的 checkpoint、results、两个 LoRA 缓存、三个日志）。约 10 小时，之后自动编码 + `lora_eval`。

### LoRA 第 3 次（`--max_grad_norm 1.0`）：训练稳定，结果（2026-11-30）

11-30 01:26 开训，11:05 训完（578.5 min，峰值显存 2,374 MB，没有中断），11:18 编码 + `lora_eval` 结束，exit 0。
仓库里第 2 次的结果移到 `results/eval/results_ablations/lora_run2_unstable/`，标准路径现在是第 3 次的；另加 `single_lora/{min,mean,last}/`。

- **loss 没有跳升**：第 8,000 批之后每 4,000 批取一个记录点都在 2.11–2.32 之间（第 108,000 批 2.1372），平均 train_loss 2.2709
  （第 1 次 2.5454，第 2 次 2.7185，原切分 2.3512）。
- 裁剪：109,968 步里 109,919 步被裁剪，裁剪前范数最大 602.66（日志窗口最大值多在 66–254）。阈值 1.0 实际上是每步都把梯度缩放到范数 1。

**按题切分 held-out（2,333 条轨迹，13,196 步，bootstrap 20,000，Holm family all）**：

| arm | step ROC-AUC [95% CI] | AP [95% CI] |
|---|---|---|
| lora_linear（第 3 次，裁剪） | 0.8208 [0.8043, 0.8365] | 0.8024 [0.7803, 0.8232] |
| frozen_linear | 0.7690 [0.7530, 0.7845] | 0.7619 [0.7401, 0.7831] |
| frozen_attention | 0.8003 [0.7825, 0.8176] | 0.7889 [0.7654, 0.8118] |

| A − B | ROC-AUC 差 [95% CI] | p_Holm | AP 差 [95% CI] | p_Holm |
|---|---|---|---|---|
| lora_linear − frozen_linear | +0.0518 [+0.0370, +0.0667] | 0.0003 | +0.0405 [+0.0196, +0.0611] | 0.0003 |
| lora_linear − frozen_attention | +0.0204 [+0.0056, +0.0353] | 0.0081 | +0.0135 [−0.0077, +0.0346] | 0.2183 |
| frozen_linear − frozen_attention | −0.0313 [−0.0431, −0.0198] | 0.0003 | −0.0270 [−0.0452, −0.0087] | 0.0080 |

**GSM8K 单解**（`eval.eval_single_from_cache`，与第 1 步 `single_lora` 同样的命令，calibration 0.5，split_seed 42）：

| agg | ROC-AUC | 题内 ROC-AUC | 第 1 步（原切分 LoRA） |
|---|---|---|---|
| min | 0.8018 | 0.6772 | 0.8213 / 0.6957 |
| mean | 0.8124 | 0.7109 | 0.8272 / 0.7226 |
| last | 0.8302 | 0.7333 | 0.8440 / 0.7424 |

**GSM8K BoN（`bon_lora`，majority 39.3 / 45.4 / 49.6 at k=4/8/16）**，PRM 加权投票：

| agg | BoN@4 | BoN@8 | BoN@16 |
|---|---|---|---|
| last | 0.440, +4.7 [+4.1, +5.4] | 0.484, +2.9 [+2.2, +3.7] | 0.523, +2.7 [+1.2, +4.2] |
| mean | 0.432, +3.9 [+3.3, +4.5] | 0.476, +2.1 [+1.5, +2.7] | 0.509, +1.4 [+0.2, +2.6] |
| min | 0.429, +3.6 [+3.0, +4.2] | 0.475, +2.0 [+1.3, +2.7] | 0.516, +2.0 [+0.5, +3.4] |
| p_Holm，LoRA 6 个选择器内 | 0.0006 | 0.0006 | min 0.0267、mean 0.0347、last 0.0025 |
| p_Holm，frozen + LoRA 42 个 | 0.0042 | 0.0042 | min 0.0801、mean 0.1388、last 0.0060 |

argmax：k=2 全部更好（+4.7 到 +6.2）；k=4 mean / last 更好（+2.4、+3.8，p_Holm 0.0006），min +0.6 不显著；k=8 min −4.3（显著），
mean / last 不显著；k=16 全部为负（−2.9 到 −8.1，p_Holm 0.0006–0.0335）。合并 42 个：k=2 42 个更好；k=4 5 更好 / 30 更差；
k=8 3 / 37；k=16 1（LoRA last weighted_vote）/ 32。

判断：加裁剪后在按题切分上得到了稳定的 LoRA，结论方向和原报告一致（LoRA 的题内区分度明显高于冻结头，小 N 的 BoN 超过多数投票），
数值比原切分略低。这是偏离报告参数的结果（每步都裁剪），在 README 里注明。

### GSM8K：冻结头改用 512 截断的缓存，和 LoRA 同条件对比（2026-12-01）

问题：冻结头的 GSM8K 缓存 `cache/single_eval` 的 max_length 未知（不是 512），LoRA 的是 512，长候选两边看到的步数不同。
- 用冻结编码器（node2）重新编码：`precompute_eval_embeddings.py --eval_file data/single_eval.jsonl --cache_dir cache/single_eval_512
  --batch_size 16 --max_length 512 --dtype float16`，exit 0，21,104 条 → 1,319 shards，6.5 min（新目录，没有覆盖旧缓存；不是训练集）。
- 有效步数：`single_eval_512` 166,703，与 `single_eval_lora_fixed` 完全相同；旧 `single_eval` 173,735（多 7,032 步）。
- 打分：`kaggle_runs/step3_local/run_single512.sh`（冻结头 = 按题切分的 `checkpoints/final`），exit 0。
  结果在 `kaggle_runs/step3_local/results/eval/results_single512/`，日志 `F:/PRM-kaggle-data/step3/single512.log`。

**单解题内 ROC-AUC（512 缓存 / 旧缓存）**，6 个冻结头：
- min：0.5468–0.6036 / 0.5611–0.6152；mean：0.5515–0.5888 / 0.5608–0.5998；last：0.5453–0.5927 / 0.5585–0.5987。
- 每个头、每种聚合在 512 缓存上都更低（−0.006 到 −0.015）；pooled ROC-AUC 也都更低。
- LoRA（512）：0.6772 / 0.7109 / 0.7333。所以同条件下 LoRA 的题内优势还略大于之前的比较。

**BoN（冻结头，512 缓存，36 个选择器，within-run Holm）**：k=4 0 更好 / 31 更差（最好 linear mean weighted_vote 0.3919，−0.1，p 0.7391）；
k=8 0 / 36（最好 mlp mean weighted_vote 0.4420，−1.2，p 0.0036）；k=16 0 / 33（最好 mlp mean weighted_vote 0.4867，−0.9，p 0.2730）。
frozen512 + LoRA 42 个合并：k=2 42 更好；k=4 5 / 31；k=8 3 / 37；k=16 1 / 34。合并后更好的全部是 LoRA：weighted_vote k=4 三个、
k=8 三个、last weighted_vote k=16（+2.7，p 0.0060），argmax k=4 mean / last。
结论不变：冻结头在同样 512 截断下也没有任何选择器在 k ≥ 4 超过多数投票，LoRA 的结论不依赖截断差异。

### LoRA seeds 43 / 44（同第 3 次设置，裁剪 1.0），已开始（2026-12-01）

`kaggle_runs/step3_local/run_lora_seeds.sh`：每个 seed 训练（可续训）→ 用 adapter 编码 val 与 GSM8K（512）→ 单解 min/mean/last →
BoN → frozen512 + 该 seed LoRA 的 42 选择器 Holm；两个 seed 都完成后，lora_s42/43/44 与冻结 linear/attention 的步级比较（10 对，Holm all）。
每个 seed 约 10 小时，串行，共约 20 小时。日志 `F:/PRM-kaggle-data/step3/lora_s{43,44}_{train,eval}.log`、`lora_seeds_compare.log`、
`lora_seeds_chain.log`。

### LoRA seeds 43 / 44 结果（2026-12-01）

`run_lora_seeds.sh` 全部 exit 0：seed 43 训练 02:09–11:46（576.8 min），seed 44 11:56–21:58（602.1 min），比较 22:15 结束。没有中断。

- **两个 seed 都稳定**：第 8,000 批之后记录点 loss，seed 43 在 2.0430–2.5409，seed 44 在 2.0356–2.5634，没有持续跳升。
  平均 train_loss：s42 2.2709，s43 2.2684，s44 2.2888。裁剪步数都是 109,919 / 109,968；裁剪前范数最大 s43 518.67，s44 1,395.46。

**步级（按题切分 held-out，2,333 条轨迹，13,196 步，bootstrap 20,000，5 个 arm 10 对，Holm family all）**：

| arm | ROC-AUC [95% CI] | AP |
|---|---|---|
| lora_s42 | 0.8208 [0.8043, 0.8365] | 0.8024 |
| lora_s43 | 0.8219 [0.8053, 0.8380] | 0.8197 |
| lora_s44 | 0.8088 [0.7922, 0.8248] | 0.7964 |
| frozen_linear | 0.7690 [0.7530, 0.7845] | 0.7619 |
| frozen_attention | 0.8003 [0.7825, 0.8176] | 0.7889 |

| A − B | ROC-AUC 差 [95% CI] | p_Holm | AP 差 | p_Holm |
|---|---|---|---|---|
| s42 − frozen_linear | +0.0518 [+0.0370, +0.0667] | 0.0010 | +0.0405 | 0.0010 |
| s43 − frozen_linear | +0.0529 [+0.0385, +0.0673] | 0.0010 | +0.0578 | 0.0010 |
| s44 − frozen_linear | +0.0398 [+0.0250, +0.0544] | 0.0010 | +0.0344 | 0.0112 |
| s42 − frozen_attention | +0.0204 [+0.0056, +0.0353] | 0.0405 | +0.0135 | 0.6549 |
| s43 − frozen_attention | +0.0216 [+0.0073, +0.0360] | 0.0120 | +0.0307 | 0.0168 |
| s44 − frozen_attention | +0.0085 [−0.0061, +0.0228] | 0.5120 | +0.0074 | 0.7352 |
| s42 − s43 | −0.0011 [−0.0128, +0.0106] | 0.8470 | −0.0173 | 0.1476 |
| s42 − s44 | +0.0120 [+0.0018, +0.0224] | 0.0896 | +0.0060 | 0.7352 |
| s43 − s44 | +0.0131 [+0.0009, +0.0253] | 0.0999 | +0.0233 | 0.0325 |

（10 对的 family 比之前 3 对大，所以 s42 的 p_Holm 与上一节不同。）

**GSM8K 单解（pooled / 题内 ROC-AUC）**：
- s42：min 0.8018 / 0.6772，mean 0.8124 / 0.7109，last 0.8302 / 0.7333
- s43：min 0.8204 / 0.6964，mean 0.8190 / 0.7130，last 0.8337 / 0.7408
- s44：min 0.7988 / 0.6811，mean 0.8090 / 0.7068，last 0.8235 / 0.7347

**BoN 加权投票，差值 vs majority（点）及 frozen512 + 该 seed 的 42 选择器合并 p_Holm**（s42 的合并 family 也改用 frozen512：
`results_single512/bon_holm_frozen512_plus_lora.csv`）：

| seed | agg | BoN@4 | BoN@8 | BoN@16 |
|---|---|---|---|---|
| 42 | min / mean / last | +3.6 / +3.9 / +4.7，均 0.0042 | +2.0 / +2.1 / +2.9，均 0.0042 | +2.0 (0.0623) / +1.4 (0.1041) / +2.7 (0.0060) |
| 43 | min / mean / last | +3.8 / +4.1 / +4.7，均 0.0042 | +2.3 / +2.6 / +2.8，均 0.0042 | +2.3 (0.0318) / +3.0 (0.0042) / +2.7 (0.0088) |
| 44 | min / mean / last | +3.7 / +4.2 / +5.0，均 0.0042 | +2.7 / +2.5 / +3.2，均 0.0042 | +2.4 (0.0336) / +3.1 (0.0042) / +3.0 (0.0042) |

- k=4、k=8：3 个 seed × 3 种聚合的加权投票全部在合并 family 里显著好于 majority。k=16：9 个里 7 个显著（s42 的 min、mean 不显著）。
- argmax：三个 seed 一致——k=4 mean / last 更好（+2.3 到 +3.8，合并 p 0.0042），k=8 min 显著更差（−3.6 到 −4.3），k=16 min 显著更差（−6.7 到 −8.1）。
- 合并 family 计数（每个 seed）：s43 与 s44 都是 k=4 5 更好 / 31 更差，k=8 3 / 37，k=16 3 / 34。

判断：加裁剪的 LoRA 在三个 seed 上都稳定，结论一致——步级明显好于冻结 linear（+0.040 到 +0.053），题内区分度 0.68–0.74 远高于冻结头，
小 N 的加权投票稳定好于多数投票；N=16 的优势在 3 个 seed 里大部分也通过了合并校正。相对冻结 attention 的步级优势只在 2/3 个 seed 显著。
