#!/bin/bash
# GSM8K with the frozen heads on a cache truncated at 512 tokens, the same max_length as
# the LoRA cache (cache/single_eval_lora_fixed), so frozen and LoRA see the same steps.
# cache/single_eval_512 was encoded first with:
#   node2 python precompute_eval_embeddings.py --eval_file data/single_eval.jsonl \
#     --cache_dir cache/single_eval_512 --batch_size 16 --max_length 512 --dtype float16
# Single-solution metrics are computed on both the 512 cache and the old cache
# (cache/single_eval, max_length unknown) for min / mean / last; BoN and the combined
# frozen + LoRA Holm family on the 512 cache.
set -u
WORK=/f/PRM-kaggle-data/step3/repo
PY=/f/anaconda3/envs/Training/python.exe
OUT=results_single512
cd "$WORK" || exit 3
HEADS="linear mlp cnn gru attention attention_pe"
for cache in single_eval_512 single_eval; do
  for agg in min mean last; do
    for h in $HEADS; do
      $PY -m eval.eval_single_from_cache --cache_dir cache/$cache --head $h \
          --checkpoint checkpoints/final/${h}_head.pt --agg $agg --eval_file data/single_eval.jsonl \
          --calibration_fraction 0.5 --split_seed 42 --results_dir $OUT/single_$cache/$agg \
          || { echo "single $cache $agg $h FAILED"; exit 4; }
    done
  done
done
$PY -m eval.eval_bon --cache_dir cache/single_eval_512 --eval_file data/single_eval.jsonl \
    --source_file data/gsm8k_qwen0.5b_bon16_relabeled.jsonl --checkpoint_dir checkpoints/final \
    --heads $HEADS --aggs min mean last --ks 1 2 4 8 16 --subsets_per_question 20 \
    --bootstrap_samples 20000 --results_dir $OUT/bon_frozen512 --seed 42 || { echo "bon FAILED"; exit 5; }
$PY -m analysis.holm_bon_family --run frozen512:$OUT/bon_frozen512/bon_results.csv \
    --run lora:results_ablations/bon_lora/bon_results.csv \
    --out $OUT/bon_holm_frozen512_plus_lora.csv || { echo "holm FAILED"; exit 6; }
echo "SINGLE512 DONE"
