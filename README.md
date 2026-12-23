# LoRA-Norm

Official code for **Learn the Directions, Normalize the Gains: Post-Training Normalization for LoRA** (ICLR 2027).

[[Paper]](https://arxiv.org/abs/2610.02067)

A trained LoRA update tends to concentrate its strength in a few singular
directions. LoRA-Norm fixes this *after* training: it keeps the directions the
adapter has learned and only rebalances their gains. It needs no calibration
data and no training, runs in seconds on a CPU, and returns a regular LoRA
adapter of the same rank, so inference cost is unchanged.

## Method

For every LoRA module with update `D = BA = U diag(σ) Vᵀ`, LoRA-Norm writes
`D' = U diag(t) Vᵀ`, where the new gains `t` are obtained from `σ` in three steps:

1. **Normalize**: `x = σ / max(‖σ‖₂, 1e-7)`.
2. **Rebalance** with a fixed Hybrid Newton–Schulz map, applied elementwise:
   `K_f` fast steps `x ← x(3.4445 − 4.7750x² + 2.0315x⁴)` followed by
   `K_s` stable steps `x ← x(2 − 1.5x² + 0.5x⁴)`. The default is `K_f = 4`, `K_s = 1`.
3. **Restore the nuclear norm**: `z = max(x, 0)`, `t = z · Σσ / Σz`.

The adapter is rebuilt as `B' = U diag(√t)`, `A' = diag(√t) Vᵀ` with the original
`lora_alpha / r` scaling. The SVD is computed from two reduced QR factorizations
and an `r × r` SVD, so the dense update is never formed.

The whole method lives in [`src/lora_norm/normalize.py`](src/lora_norm/normalize.py).

## Installation

```bash
git clone https://github.com/TTtianTT/LoRA-Norm.git
cd LoRA-Norm
pip install -e .                   # LoRA-Norm only (torch, safetensors)
pip install -e ".[experiments]"    # + LoRA training and the benchmark evaluators
```

Install PyTorch for your CUDA version first (see https://pytorch.org). The
evaluation scripts use [vLLM](https://github.com/vllm-project/vllm) when
`--use_vllm` is passed (`pip install vllm`).

## Quick start

Normalize any PEFT LoRA adapter (a local directory or a Hugging Face Hub id):

```bash
lora-norm --lora_path path/to/lora --out_dir path/to/lora-norm
```

or from Python:

```python
from lora_norm import normalize_adapter

normalize_adapter("path/to/lora", "path/to/lora-norm")
```

The output directory is a standard PEFT adapter and is used like the original:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
model = PeftModel.from_pretrained(base, "path/to/lora-norm")
```

The original adapter is never modified. Per-module spectra before and after the
edit are written to `lora_norm_meta.json` in the output directory.

| Option | Default | Meaning |
|---|---|---|
| `--target_modules` | `all` | Module-name suffixes to edit, e.g. `o_proj down_proj` |
| `--fast_steps` | `4` | Number of fast steps `K_f` |
| `--stable_steps` | `1` | Number of stable steps `K_s` |
| `--overwrite` | off | Allow writing into a non-empty `--out_dir` |

To normalize a single pair of LoRA matrices in your own code, use
`lora_norm.normalize_lora_factors(B, A)`.

## Reproducing the experiments

The experiments use two backbones (`Qwen/Qwen3-8B`,
`meta-llama/Llama-3.1-8B-Instruct`), three adaptation tasks and seeds 42/43/44.

| Task | Training data | Target benchmark |
|---|---|---|
| `code` | [Magicoder-Evol-Instruct-110K](https://huggingface.co/datasets/ise-uiuc/Magicoder-Evol-Instruct-110K) (50K subset) | HumanEval, pass@1 |
| `math` | [MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA) (50K subset) | GSM8K, strict accuracy |
| `if` | [Tulu-3 Personas-IF](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) | IFEval, prompt-level strict accuracy |

Capability retention is measured on the benchmarks of the other tasks and on
Commonsense-8 (ARC-Challenge, ARC-Easy, BoolQ, HellaSwag, OpenBookQA, PIQA,
Social IQa, WinoGrande; macro accuracy).

**1. Train a LoRA adapter** (rank 16, alpha 32, all seven projection modules):

```bash
bash scripts/train.sh llama math 42     # -> runs/llama/math/lora/seed42
```

`scripts/train.sh <qwen|llama> <code|math|if> [seed]` holds the recipe of each
backbone–task pair; `python -m lora_norm.train --help` lists every option.

**2. Apply LoRA-Norm:**

```bash
lora-norm --lora_path runs/llama/math/lora/seed42 --out_dir runs/llama/math/lora-norm/seed42
```

**3. Evaluate** the base model, the LoRA adapter and the normalized adapter:

```bash
bash scripts/eval.sh llama base                              eval_out/llama/base
bash scripts/eval.sh llama runs/llama/math/lora/seed42       eval_out/llama/math/lora/seed42
bash scripts/eval.sh llama runs/llama/math/lora-norm/seed42  eval_out/llama/math/lora-norm/seed42
```

Each evaluator can also be run on its own, e.g.

```bash
python -m lora_norm.eval.gsm8k \
  --base_model meta-llama/Llama-3.1-8B-Instruct \
  --adapter_dir runs/llama/math/lora-norm/seed42 \
  --output_dir eval_out/gsm8k --use_vllm
```

All evaluators render prompts with the tokenizer's chat template, decode
greedily, and write `metrics.json` together with the raw generations. Qwen3 is
trained and evaluated with thinking disabled (`--chat_template_mode non_thinking`).

Notes:

- **HumanEval** executes model-generated code through the
  [`human-eval`](https://github.com/openai/human-eval) package. Run it in a
  sandboxed environment.
- **IFEval** is scored by the built-in checker. Pass `--run_official_eval
  --official_eval_root <path>` to additionally score the same responses with the
  [official evaluator](https://github.com/google-research/google-research/tree/master/instruction_following_eval).
- Every evaluator accepts `--dataset_path` (or downloads from the Hugging Face
  Hub by default) and `--max_samples` for quick checks.

## Repository layout

```
src/lora_norm/
  normalize.py      LoRA-Norm: gain normalization of one LoRA module
  svd.py            QR-based compact SVD of B·A
  adapter_io.py     reading / writing PEFT adapter directories
  cli.py            `lora-norm` command and `normalize_adapter`
  train.py          LoRA supervised fine-tuning with chat templates
  data/             Magicoder, MetaMathQA and Tulu-3 Personas-IF loaders
  eval/             HumanEval, GSM8K, IFEval and Commonsense-8 evaluators
scripts/            train.sh and eval.sh with the paper's settings
tests/              unit tests (`pytest`)
```

## Citation

```bibtex
@inproceedings{tian2027loranorm,
  title     = {Learn the Directions, Normalize the Gains: Post-Training Normalization for {LoRA}},
  author    = {Tian, Zailong and Chen, Yanzhe and Han, Zhuoheng and Wang, Houfeng and Liao, Lizi},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.02067}
}
```
