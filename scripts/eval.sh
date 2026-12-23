#!/usr/bin/env bash
# Evaluate the base model or one adapter on HumanEval, GSM8K, IFEval and Commonsense-8.
#
#   bash scripts/eval.sh <qwen|llama> <adapter_dir|base> <output_dir>
#
# Decoding is greedy with seed 42. Requires vLLM; drop --use_vllm / use
# --backend transformers in the commands below to run with plain transformers.
# Environment overrides: BASE_MODEL, TENSOR_PARALLEL_SIZE, HUMANEVAL_PROMPT_STYLE.
set -euo pipefail

MODEL="${1:?usage: eval.sh <qwen|llama> <adapter_dir|base> <output_dir>}"
ADAPTER="${2:?usage: eval.sh <qwen|llama> <adapter_dir|base> <output_dir>}"
OUT="${3:?usage: eval.sh <qwen|llama> <adapter_dir|base> <output_dir>}"
TP="${TENSOR_PARALLEL_SIZE:-1}"

case "$MODEL" in
  qwen)  BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-8B}";                      CHAT_MODE=non_thinking ;;
  llama) BASE_MODEL="${BASE_MODEL:-meta-llama/Llama-3.1-8B-Instruct}";   CHAT_MODE=auto ;;
  *) echo "unknown model '$MODEL' (expected qwen or llama)" >&2; exit 1 ;;
esac

COMMON=(--base_model "$BASE_MODEL" --chat_template_mode "$CHAT_MODE" --seed 42 --tensor_parallel_size "$TP")
if [[ "$ADAPTER" != "base" ]]; then COMMON+=(--adapter_dir "$ADAPTER"); fi

python -m lora_norm.eval.humaneval "${COMMON[@]}" --output_dir "$OUT/humaneval" \
  --use_vllm --vllm_max_model_len 4096 --max_new_tokens 512 \
  --chat_user_prompt_style "${HUMANEVAL_PROMPT_STYLE:-opencompass}"

python -m lora_norm.eval.gsm8k "${COMMON[@]}" --output_dir "$OUT/gsm8k" \
  --use_vllm --vllm_max_model_len 4096 --max_new_tokens 512

python -m lora_norm.eval.ifeval "${COMMON[@]}" --output_dir "$OUT/ifeval" \
  --use_vllm --vllm_max_model_len 4096 --max_new_tokens 2048

python -m lora_norm.eval.commonsense8 "${COMMON[@]}" --output_dir "$OUT/commonsense8" \
  --backend vllm --vllm_max_model_len 4096 --max_new_tokens 8

python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
rows = [
    ("HumanEval pass@1", out / "humaneval" / "metrics.json", "pass@1"),
    ("GSM8K strict accuracy", out / "gsm8k" / "metrics.json", "accuracy_strict"),
    ("IFEval prompt-level strict", out / "ifeval" / "metrics.json", "prompt_level_strict_acc"),
    ("Commonsense-8 macro accuracy", out / "commonsense8" / "summary.json", "macro_accuracy"),
]
for name, path, key in rows:
    value = json.loads(path.read_text(encoding="utf-8"))[key]
    print(f"{name:<30} {100 * value:6.2f}")
PY
