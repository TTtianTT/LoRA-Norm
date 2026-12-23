"""Apply LoRA-Norm to a trained PEFT LoRA adapter.

    lora-norm --lora_path runs/my-lora --out_dir runs/my-lora-norm

The output directory is a regular PEFT adapter (same rank, same config) that
can be loaded, merged or served exactly like the original one.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from typing import Any

from .adapter_io import (
    WEIGHT_FILE_NAMES,
    collect_lora_pairs,
    load_lora_state_dict,
    resolve_adapter_dir,
    save_lora_state_dict,
)
from .normalize import LoRANormConfig, normalize_lora_factors

META_FILE_NAME = "lora_norm_meta.json"


def _copy_adapter_files(lora_dir: str, out_dir: str) -> None:
    """Copy config/tokenizer files next to the weights; skip weights and sub-directories."""
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(lora_dir)):
        src = os.path.join(lora_dir, name)
        if os.path.isfile(src) and name not in WEIGHT_FILE_NAMES:
            shutil.copy2(src, os.path.join(out_dir, name))


def normalize_adapter(
    lora_path: str,
    out_dir: str,
    *,
    target_modules: list[str] | None = None,
    config: LoRANormConfig | None = None,
    overwrite: bool = False,
    cache_dir: str | None = None,
) -> dict[str, Any]:
    """Apply LoRA-Norm to every selected module of an adapter and save the result.

    Args:
        lora_path: local adapter directory or Hugging Face Hub id.
        out_dir: where the normalized adapter is written.
        target_modules: module-name suffixes to edit; ``None`` edits all LoRA modules.
        config: LoRA-Norm hyperparameters (defaults to the paper's ``4+1`` setting).
        overwrite: allow writing into a non-empty ``out_dir``.

    Returns:
        The metadata that is also written to ``lora_norm_meta.json``.
    """
    config = config or LoRANormConfig()
    lora_dir = resolve_adapter_dir(lora_path, cache_dir=cache_dir)

    if os.path.abspath(out_dir) == os.path.abspath(lora_dir):
        raise ValueError("out_dir must differ from lora_path; the original adapter is never modified.")
    if os.path.isdir(out_dir) and os.listdir(out_dir) and not overwrite:
        raise FileExistsError(f"{out_dir} is not empty; pass overwrite=True / --overwrite to write into it.")

    state_dict, weight_file_name = load_lora_state_dict(lora_dir)
    pairs = collect_lora_pairs(state_dict, target_modules)

    module_stats: dict[str, dict[str, Any]] = {}
    for prefix, (key_a, key_b) in pairs.items():
        B_new, A_new, stats = normalize_lora_factors(state_dict[key_b], state_dict[key_a], config)
        state_dict[key_a] = A_new.contiguous()
        state_dict[key_b] = B_new.contiguous()
        module_stats[prefix] = stats

    _copy_adapter_files(lora_dir, out_dir)
    save_lora_state_dict(out_dir, state_dict, weight_file_name)

    num_modules = len(module_stats)
    meta = {
        "method": "lora_norm",
        "lora_path": lora_path,
        "target_modules": sorted({prefix.split(".")[-1] for prefix in module_stats}),
        "fast_steps": config.fast_steps,
        "stable_steps": config.stable_steps,
        "fast_coefficients": list(config.fast_coefficients),
        "stable_coefficients": list(config.stable_coefficients),
        "eps": config.eps,
        "num_modules": num_modules,
        "mean_effective_rank_before": sum(s["effective_rank_before"] for s in module_stats.values()) / num_modules,
        "mean_effective_rank_after": sum(s["effective_rank_after"] for s in module_stats.values()) / num_modules,
        "module_stats": module_stats,
    }
    with open(os.path.join(out_dir, META_FILE_NAME), "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=2)
    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lora-norm",
        description="LoRA-Norm: post-training gain normalization for LoRA adapters.",
    )
    parser.add_argument("--lora_path", required=True, help="Local PEFT adapter directory or Hugging Face Hub id.")
    parser.add_argument("--out_dir", required=True, help="Output directory for the normalized adapter.")
    parser.add_argument(
        "--target_modules",
        nargs="+",
        default=["all"],
        help="Module-name suffixes to edit, e.g. 'o_proj down_proj'. Default: all LoRA modules.",
    )
    parser.add_argument("--fast_steps", type=int, default=4, help="Number of fast HNS steps K_f.")
    parser.add_argument("--stable_steps", type=int, default=1, help="Number of stable HNS steps K_s.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into a non-empty --out_dir.")
    parser.add_argument("--cache_dir", default=None, help="Cache directory for Hugging Face Hub downloads.")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    meta = normalize_adapter(
        args.lora_path,
        args.out_dir,
        target_modules=args.target_modules,
        config=LoRANormConfig(fast_steps=args.fast_steps, stable_steps=args.stable_steps),
        overwrite=args.overwrite,
        cache_dir=args.cache_dir,
    )
    print(
        f"[LoRA-Norm] normalized {meta['num_modules']} modules "
        f"({args.fast_steps}+{args.stable_steps}) | mean effective rank "
        f"{meta['mean_effective_rank_before']:.3f} -> {meta['mean_effective_rank_after']:.3f}"
    )
    print(f"[LoRA-Norm] saved to {args.out_dir}")


if __name__ == "__main__":
    main()
