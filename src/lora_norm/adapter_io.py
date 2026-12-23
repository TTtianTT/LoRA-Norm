"""Reading and writing PEFT LoRA adapter directories."""

from __future__ import annotations

import os
import re

import torch

SAFETENSORS_NAME = "adapter_model.safetensors"
BIN_NAME = "adapter_model.bin"
WEIGHT_FILE_NAMES = (SAFETENSORS_NAME, BIN_NAME)

_LORA_KEY_RE = re.compile(r"^(.*)\.lora_([AB])(?:\.[^.]+)?\.weight$")


def resolve_adapter_dir(lora_path_or_id: str, cache_dir: str | None = None) -> str:
    """Return a local adapter directory, downloading from the Hugging Face Hub if needed."""
    if os.path.isdir(lora_path_or_id):
        return os.path.abspath(lora_path_or_id)
    from huggingface_hub import snapshot_download

    return snapshot_download(repo_id=lora_path_or_id, cache_dir=cache_dir)


def load_lora_state_dict(lora_dir: str) -> tuple[dict[str, torch.Tensor], str]:
    """Load adapter weights. Returns ``(state_dict, weight_file_name)``."""
    safetensors_path = os.path.join(lora_dir, SAFETENSORS_NAME)
    if os.path.exists(safetensors_path):
        from safetensors.torch import load_file

        return load_file(safetensors_path), SAFETENSORS_NAME

    bin_path = os.path.join(lora_dir, BIN_NAME)
    if os.path.exists(bin_path):
        return torch.load(bin_path, map_location="cpu", weights_only=True), BIN_NAME

    raise FileNotFoundError(f"No {SAFETENSORS_NAME} or {BIN_NAME} found in {lora_dir}")


def save_lora_state_dict(out_dir: str, state_dict: dict[str, torch.Tensor], weight_file_name: str) -> None:
    """Write adapter weights in the same format they were loaded from."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, weight_file_name)
    if weight_file_name == SAFETENSORS_NAME:
        from safetensors.torch import save_file

        save_file(state_dict, out_path, metadata={"format": "pt"})
    else:
        torch.save(state_dict, out_path)


def parse_lora_key(key: str) -> tuple[str, str] | None:
    """Split a LoRA weight key into ``(module_prefix, "A" | "B")``.

    Handles both ``<module>.lora_A.weight`` and ``<module>.lora_A.<adapter>.weight``.
    Returns ``None`` for keys that are not LoRA A/B matrices.
    """
    match = _LORA_KEY_RE.match(key)
    if match is None:
        return None
    return match.group(1), match.group(2)


def collect_lora_pairs(
    state_dict: dict[str, torch.Tensor],
    target_modules: list[str] | None = None,
) -> dict[str, tuple[str, str]]:
    """Find the ``(lora_A key, lora_B key)`` pair of every LoRA module.

    Args:
        target_modules: module-name suffixes to keep, e.g. ``["o_proj", "down_proj"]``.
            ``None`` (or a list containing ``"all"``) keeps every module.

    Returns:
        ``{module_prefix: (key_A, key_B)}`` sorted by module prefix.
    """
    keep_all = target_modules is None or any(name.lower() == "all" for name in target_modules)
    wanted = set() if keep_all else set(target_modules)

    found: dict[str, dict[str, str]] = {}
    suffixes: set[str] = set()
    for key in state_dict:
        parsed = parse_lora_key(key)
        if parsed is None:
            continue
        prefix, which = parsed
        suffix = prefix.split(".")[-1]
        suffixes.add(suffix)
        if keep_all or suffix in wanted:
            found.setdefault(prefix, {})[which] = key

    pairs = {
        prefix: (keys["A"], keys["B"])
        for prefix, keys in sorted(found.items())
        if "A" in keys and "B" in keys
    }
    if not pairs:
        raise RuntimeError(
            f"No LoRA (A, B) pairs matched target_modules={target_modules}. "
            f"Module suffixes in this adapter: {sorted(suffixes)}"
        )
    return pairs
