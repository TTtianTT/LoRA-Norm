"""LoRA-Norm: post-training gain normalization for LoRA updates.

A trained LoRA update ``D = B A = U diag(sigma) V^T`` is rewritten as
``D' = U diag(t) V^T``. The learned directions ``U`` and ``V`` are kept and only
the gains change:

1. normalize the gains by their l2 norm,
2. apply a fixed Hybrid Newton-Schulz (HNS) polynomial map elementwise,
3. clip negatives and rescale so the nuclear norm ``sum(sigma)`` is restored.

The procedure needs no data and no training, and the edited adapter has the
same rank, shape and scaling as the original one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .svd import lowrank_svd_from_ba, rebuild_ba_from_uv_sigma

# f(x) = x * (a + b x^2 + c x^4)
FAST_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
STABLE_COEFFICIENTS = (2.0, -1.5, 0.5)


@dataclass(frozen=True)
class LoRANormConfig:
    """Hyperparameters of LoRA-Norm. The defaults are the paper's ``4+1`` setting."""

    fast_steps: int = 4
    stable_steps: int = 1
    fast_coefficients: tuple[float, float, float] = FAST_COEFFICIENTS
    stable_coefficients: tuple[float, float, float] = STABLE_COEFFICIENTS
    eps: float = 1e-7

    def __post_init__(self) -> None:
        if self.fast_steps < 0 or self.stable_steps < 0:
            raise ValueError("fast_steps and stable_steps must be non-negative")


def effective_rank(sigma: torch.Tensor, eps: float = 1e-12) -> float:
    """Entropy-based effective rank ``exp(H(sigma / sum(sigma)))`` of a spectrum."""
    s = sigma.detach().to(dtype=torch.float64).clamp_min(0.0)
    total = s.sum()
    if float(total) <= eps:
        return 0.0
    probs = s / total
    probs = probs[probs > eps]
    if probs.numel() == 0:
        return 0.0
    return float(torch.exp(-(probs * probs.log()).sum()))


def _polynomial_step(x: torch.Tensor, coefficients: tuple[float, float, float]) -> torch.Tensor:
    a, b, c = coefficients
    x_sq = x * x
    return x * (a + b * x_sq + c * x_sq * x_sq)


def normalize_gains(sigma: torch.Tensor, config: LoRANormConfig | None = None) -> torch.Tensor:
    """Map the singular values ``sigma`` of one LoRA update to normalized gains ``t``.

    For ``X = U diag(x) V^T`` the matrix iteration
    ``X <- a X + b (X X^T) X + c (X X^T)^2 X`` leaves ``U`` and ``V`` untouched
    and acts elementwise on ``x``, so it is evaluated here on the ``r`` gains
    directly instead of on the dense update.
    """
    config = config or LoRANormConfig()
    if sigma.numel() == 0:
        return sigma.clone()

    sigma0 = sigma.detach().to(dtype=torch.float64).clamp_min(0.0)
    x = sigma0 / torch.linalg.vector_norm(sigma0).clamp_min(config.eps)

    for _ in range(config.fast_steps):
        x = _polynomial_step(x, config.fast_coefficients)
    for _ in range(config.stable_steps):
        x = _polynomial_step(x, config.stable_coefficients)
    x = x.clamp_min(0.0)

    # Restore the nuclear norm of the original update.
    target_sum = sigma0.sum()
    current_sum = x.sum()
    if float(current_sum) <= config.eps:
        x = torch.full_like(x, float(target_sum) / x.numel())
    else:
        x = x * (target_sum / current_sum)

    return x.to(dtype=sigma.dtype, device=sigma.device)


def spectrum_stats(sigma: torch.Tensor, sigma_new: torch.Tensor) -> dict[str, Any]:
    """Before/after summary of one module's spectrum."""
    before = sigma.detach().to(dtype=torch.float64)
    after = sigma_new.detach().to(dtype=torch.float64)
    return {
        "rank": int(before.numel()),
        "effective_rank_before": effective_rank(before),
        "effective_rank_after": effective_rank(after),
        "nuclear_norm_before": float(before.sum()),
        "nuclear_norm_after": float(after.sum()),
        "fro_norm_before": float(torch.linalg.vector_norm(before)),
        "fro_norm_after": float(torch.linalg.vector_norm(after)),
        "sigma_before": [float(v) for v in before.tolist()],
        "sigma_after": [float(v) for v in after.tolist()],
    }


def normalize_lora_factors(
    B: torch.Tensor,
    A: torch.Tensor,
    config: LoRANormConfig | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Apply LoRA-Norm to one pair of LoRA factors.

    Args:
        B: ``lora_B`` weight, shape ``[d_out, r]``.
        A: ``lora_A`` weight, shape ``[r, d_in]``.

    Returns:
        ``(B_new, A_new, stats)`` with ``B_new = U diag(sqrt(t))`` and
        ``A_new = diag(sqrt(t)) V^T``, in the dtype of the inputs.
    """
    U, sigma, Vh = lowrank_svd_from_ba(B, A)
    sigma_new = normalize_gains(sigma, config)
    B_new, A_new = rebuild_ba_from_uv_sigma(U, Vh, sigma_new)
    return B_new.to(dtype=B.dtype), A_new.to(dtype=A.dtype), spectrum_stats(sigma, sigma_new)
