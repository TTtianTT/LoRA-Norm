"""Compact SVD of a LoRA update without forming the dense matrix."""

from __future__ import annotations

import torch


def lowrank_svd_from_ba(
    B: torch.Tensor, A: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact SVD of ``B @ A`` from two reduced QR factorizations and an ``r x r`` SVD.

        B = Qb Rb,  A^T = Qa Ra,  Rb Ra^T = Um diag(S) Vm^T
        U = Qb Um,  V = Qa Vm

    Args:
        B: shape ``[d_out, r]``.
        A: shape ``[r, d_in]``.

    Returns:
        ``(U, S, Vh)`` with shapes ``[d_out, r]``, ``[r]`` and ``[r, d_in]``.
    """
    B = B.float()
    A = A.float()

    Qb, Rb = torch.linalg.qr(B, mode="reduced")
    Qa, Ra = torch.linalg.qr(A.t(), mode="reduced")

    Um, S, Vmt = torch.linalg.svd(Rb @ Ra.t(), full_matrices=False)

    U = Qb @ Um
    Vh = (Qa @ Vmt.t()).t().contiguous()
    return U, S, Vh


def rebuild_ba_from_uv_sigma(
    U: torch.Tensor, Vh: torch.Tensor, sigma: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Balanced LoRA factors ``B = U diag(sqrt(sigma))``, ``A = diag(sqrt(sigma)) Vh``."""
    sroot = torch.sqrt(sigma.clamp_min(0.0))
    B = U * sroot.unsqueeze(0)
    A = sroot.unsqueeze(1) * Vh
    return B, A
