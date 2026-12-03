#!/bin/bash
# LoRA arm on the question-grouped split (step 3, local), third run: reported arguments plus
# --max_grad_norm 1.0 (a deviation; two unclipped runs became unstable mid-epoch).
# 1. train_lora.py with the reported arguments (run_experiments.lora_steps: 1 epoch, batch 4,
#    max_length 512, lr 1e-4, zeta 4, seed 42), plus --save_every 2000 --resume so an
#    interruption can be resumed bit-identically (step 4). Re-running this script resumes.
# 2. run_experiments --only lora lora_eval: skips training (outputs exist), encodes the
#    grouped val and the GSM8K candidates with the adapter, then LoRA vs frozen + BoN.
# Encoder environment: node2 (torch 2.13.0+cu126, transformers 5.13.1, peft 0.21.0), the
# environment of the original LoRA caches; the Training env (torch 2.5.1) hit
# CUBLAS_STATUS_NOT_SUPPORTED with a merged adapter.
set -u
WORK=/f/PRM-kaggle-data/step3/repo
PY=/f/anaconda3/envs/Training/python.exe
ENC=/f/anaconda3/envs/node2/python.exe
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd "$WORK" || exit 3
echo "[$(date)] train start"
$ENC train_lora.py --train_file data/train.jsonl --epochs 1 --batch_size 4 --max_length 512 \
    --lr 1e-4 --zeta 4.0 --seed 42 --max_grad_norm 1.0 --save_dir checkpoints/ablations/lora \
    --results_dir results_ablations/lora --save_every 2000 --resume \
    > ../lora_train.log 2>&1 || { echo "[$(date)] train FAILED $?"; exit 4; }
echo "[$(date)] train done; encode + eval"
$PY run_experiments.py --only lora lora_eval --encoder_python "$ENC" --bootstrap_samples 20000 \
    > ../lora_eval.log 2>&1 || { echo "[$(date)] eval FAILED $?"; exit 5; }
echo "[$(date)] LORA DONE"
