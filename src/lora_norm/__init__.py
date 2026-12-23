"""LoRA-Norm: post-training gain normalization for LoRA adapters."""

from .cli import normalize_adapter
from .normalize import (
    LoRANormConfig,
    effective_rank,
    normalize_gains,
    normalize_lora_factors,
)

__version__ = "0.1.0"

__all__ = [
    "LoRANormConfig",
    "effective_rank",
    "normalize_adapter",
    "normalize_gains",
    "normalize_lora_factors",
]
