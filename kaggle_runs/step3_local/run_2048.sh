#!/bin/bash
# 2048-token truncation check on the question-grouped val (step 3).
# Waits for the ablation chain (train_driver --groups ... then ablation_eval) to finish,
# encodes data/val.jsonl at max_length 2048 in the original encoding env (node2, torch 2.13),
# then compares each lr=1e-4 head on the 512-token cache vs the 2048-token cache
# (paired bootstrap 20000, Holm within each head = family "prefix").
# usage: bash run_2048.sh <ablation task output file>
set -u
WAIT_FILE=$1
WORK=/f/PRM-kaggle-data/step3/repo
PY=/f/anaconda3/envs/Training/python.exe
ENC=/f/anaconda3/envs/node2/python.exe
while ! grep -q "eval exit\|driver exit [1-9]" "$WAIT_FILE" 2>/dev/null; do sleep 120; done
echo "[$(date)] ablation chain finished: $(grep 'exit' "$WAIT_FILE" | tr '\n' ' ')"
cd "$WORK" || exit 3
mkdir -p F:/PRM-kaggle-data/step3/cache/val_2048_grouped
[ -e cache/val_2048 ] || cmd //c mklink /J "cache\val_2048" "F:\PRM-kaggle-data\step3\cache\val_2048_grouped"
echo "[$(date)] encode val at 2048"
HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 $ENC precompute_embeddings.py --train_file data/val.jsonl \
    --cache_dir cache/val_2048 --batch_size 16 --max_length 2048 --dtype float16 || { echo "encode FAILED $?"; exit 4; }
ARMS=()
for h in linear mlp cnn gru attention attention_pe; do
  ARMS+=(--arm "${h}_t512:cache/val_fixed:${h}:checkpoints/final/${h}_head.pt")
  ARMS+=(--arm "${h}_t2048:cache/val_2048:${h}:checkpoints/final/${h}_head.pt")
done
echo "[$(date)] compare 512 vs 2048"
$PY -m analysis.compare_lora_frozen "${ARMS[@]}" --results_dir results_val2048 --out_name trunc_512_vs_2048 \
    --bootstrap_samples 20000 --calibration_fraction 0.5 --split_seed 42 || { echo "compare FAILED $?"; exit 5; }
$PY -m analysis.holm_correction results_val2048/trunc_512_vs_2048_pairwise.csv --bootstrap_samples 20000 \
    --family prefix || { echo "holm FAILED $?"; exit 6; }
echo "[$(date)] 2048 DONE"
