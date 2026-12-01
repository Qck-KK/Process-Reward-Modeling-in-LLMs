#!/bin/bash
# LoRA on the question-grouped split, seeds 43 and 44, same settings as run_lora_clip.sh
# (reported arguments + --max_grad_norm 1.0). Seed 42 is the run in checkpoints/ablations/lora.
# Per seed: train (resumable; skipped if done), encode the grouped val and the GSM8K
# candidates with its adapter (512 tokens), single-solution metrics (min/mean/last),
# BoN, and the frozen(512 cache) + LoRA 42-selector Holm family.
# Then one step-level comparison of the three LoRA seeds with frozen linear / attention.
set -u
WORK=/f/PRM-kaggle-data/step3/repo
PY=/f/anaconda3/envs/Training/python.exe
ENC=/f/anaconda3/envs/node2/python.exe
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$WORK" || exit 3
AB=results_ablations

eval_seed() {  # $1 = seed
  local s=$1 CK=checkpoints/ablations/lora_s$1 agg
  $ENC precompute_embeddings.py --train_file data/val.jsonl --cache_dir cache/val_lora_s$s \
      --lora_path $CK/adapter --batch_size 16 --max_length 512 --dtype float16 || return 1
  $ENC precompute_eval_embeddings.py --eval_file data/single_eval.jsonl \
      --cache_dir cache/single_eval_lora_s$s --lora_path $CK/adapter \
      --batch_size 16 --max_length 512 --dtype float16 || return 2
  for agg in min mean last; do
    $PY -m eval.eval_single_from_cache --cache_dir cache/single_eval_lora_s$s --head linear \
        --checkpoint $CK/linear_head.pt --agg $agg --eval_file data/single_eval.jsonl \
        --calibration_fraction 0.5 --split_seed 42 --results_dir $AB/single_lora_s$s/$agg || return 3
  done
  $PY -m eval.eval_bon --cache_dir cache/single_eval_lora_s$s --eval_file data/single_eval.jsonl \
      --source_file data/gsm8k_qwen0.5b_bon16_relabeled.jsonl --checkpoint_dir $CK \
      --heads linear --aggs min mean last --ks 1 2 4 8 16 --subsets_per_question 20 \
      --bootstrap_samples 20000 --results_dir $AB/bon_lora_s$s --seed 42 || return 4
  $PY -m analysis.holm_bon_family --run frozen512:results_single512/bon_frozen512/bon_results.csv \
      --run lora:$AB/bon_lora_s$s/bon_results.csv \
      --out $AB/bon_holm_frozen512_plus_lora_s$s.csv || return 5
}

compare_seeds() {
  $PY -m analysis.compare_lora_frozen \
      --arm lora_s42:cache/val_lora_fixed:linear:checkpoints/ablations/lora/linear_head.pt \
      --arm lora_s43:cache/val_lora_s43:linear:checkpoints/ablations/lora_s43/linear_head.pt \
      --arm lora_s44:cache/val_lora_s44:linear:checkpoints/ablations/lora_s44/linear_head.pt \
      --arm frozen_linear:cache/val_fixed:linear:checkpoints/final/linear_head.pt \
      --arm frozen_attention:cache/val_fixed:attention:checkpoints/final/attention_head.pt \
      --results_dir $AB --out_name lora_seeds_vs_frozen --bootstrap_samples 20000 \
      --calibration_fraction 0.5 --split_seed 42 || return 1
  $PY -m analysis.holm_correction $AB/lora_seeds_vs_frozen_pairwise.csv \
      --bootstrap_samples 20000 --family all || return 2
}

for s in 43 44; do
  CK=checkpoints/ablations/lora_s$s
  if [ -f $CK/linear_head.pt ] && [ -f $AB/lora_s$s/lora_training.json ]; then
    echo "[$(date)] seed $s: training already done"
  else
    echo "[$(date)] seed $s: train start"
    $ENC train_lora.py --train_file data/train.jsonl --epochs 1 --batch_size 4 --max_length 512 \
        --lr 1e-4 --zeta 4.0 --seed $s --max_grad_norm 1.0 --save_dir $CK \
        --results_dir $AB/lora_s$s --save_every 2000 --resume \
        > ../lora_s${s}_train.log 2>&1 || { echo "[$(date)] seed $s train FAILED $?"; exit 4; }
  fi
  echo "[$(date)] seed $s: encode + eval"
  eval_seed $s > ../lora_s${s}_eval.log 2>&1 || { echo "[$(date)] seed $s eval FAILED $?"; exit 5; }
done
echo "[$(date)] step-level comparison"
compare_seeds > ../lora_seeds_compare.log 2>&1 || { echo "[$(date)] compare FAILED $?"; exit 6; }
echo "[$(date)] LORA SEEDS DONE"
