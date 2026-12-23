#!/usr/bin/env bash
# Train one LoRA adapter with the paper's recipe for a (backbone, task, seed) triple.
#
#   bash scripts/train.sh <qwen|llama> <code|math|if> [seed]
#
# Environment overrides: BASE_MODEL, DATASET_PATH (local data file), OUT_ROOT.
set -euo pipefail

MODEL="${1:?usage: train.sh <qwen|llama> <code|math|if> [seed]}"
TASK="${2:?usage: train.sh <qwen|llama> <code|math|if> [seed]}"
SEED="${3:-42}"
OUT_ROOT="${OUT_ROOT:-runs}"

case "$MODEL" in
  qwen)  BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-8B}";                      CHAT_MODE=non_thinking ;;
  llama) BASE_MODEL="${BASE_MODEL:-meta-llama/Llama-3.1-8B-Instruct}";   CHAT_MODE=auto ;;
  *) echo "unknown model '$MODEL' (expected qwen or llama)" >&2; exit 1 ;;
esac

# epochs | max_seq_len | per-device batch | grad accumulation | lr | adam beta2 | scheduler flags
case "$MODEL-$TASK" in
  qwen-code)  RECIPE=(--num_train_epochs 1 --max_seq_len 4096 --per_device_train_batch_size 16 --gradient_accumulation_steps 2  --lr 2e-5 --adam_beta2 0.999 --lr_scheduler_type cosine) ;;
  qwen-math)  RECIPE=(--num_train_epochs 3 --max_seq_len 4096 --per_device_train_batch_size 16 --gradient_accumulation_steps 2  --lr 1e-4 --adam_beta2 0.999 --lr_scheduler_type cosine) ;;
  qwen-if)    RECIPE=(--num_train_epochs 2 --max_seq_len 4096 --per_device_train_batch_size 16 --gradient_accumulation_steps 8  --lr 4e-4 --adam_beta2 0.999 --lr_scheduler_type cosine) ;;
  llama-code) RECIPE=(--num_train_epochs 1 --max_seq_len 4096 --per_device_train_batch_size 16 --gradient_accumulation_steps 2  --lr 2e-5 --adam_beta2 0.999 --lr_scheduler_type cosine) ;;
  llama-math) RECIPE=(--num_train_epochs 3 --max_seq_len 1024 --per_device_train_batch_size 64 --gradient_accumulation_steps 12 --lr 1e-4 --adam_beta2 0.95  --lr_scheduler_type cosine_with_min_lr --min_lr_ratio 0.01) ;;
  llama-if)   RECIPE=(--num_train_epochs 2 --max_seq_len 1024 --per_device_train_batch_size 64 --gradient_accumulation_steps 2  --lr 2e-4 --adam_beta2 0.95  --lr_scheduler_type cosine_with_min_lr --min_lr_ratio 0.01) ;;
  *) echo "unknown task '$TASK' (expected code, math or if)" >&2; exit 1 ;;
esac

# MetaMath and Magicoder are subsampled to 50K examples; the Tulu subset is used in full.
DATA=()
if [[ "$TASK" != "if" ]]; then DATA+=(--max_train_samples 50000 --dataset_seed 42); fi
if [[ -n "${DATASET_PATH:-}" ]]; then DATA+=(--dataset_path "$DATASET_PATH"); fi

python -m lora_norm.train \
  --base_model "$BASE_MODEL" \
  --task "$TASK" \
  --output_dir "$OUT_ROOT/$MODEL/$TASK/lora/seed$SEED" \
  --seed "$SEED" \
  --chat_template_mode "$CHAT_MODE" \
  --r 16 --lora_alpha 32 --lora_dropout 0.05 --target_modules all \
  --warmup_steps 0 --weight_decay 0.0 --grad_clip 1.0 --adam_beta1 0.9 \
  --bf16 --gradient_checkpointing \
  --save_strategy epoch --save_total_limit 1 \
  "${RECIPE[@]}" \
  ${DATA[@]+"${DATA[@]}"}
