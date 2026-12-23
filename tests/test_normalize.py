from __future__ import annotations

import pytest
import torch

from lora_norm.normalize import (
    LoRANormConfig,
    effective_rank,
    normalize_gains,
    normalize_lora_factors,
)
from lora_norm.svd import lowrank_svd_from_ba, rebuild_ba_from_uv_sigma


def _explicit_matrix_iteration(matrix: torch.Tensor, config: LoRANormConfig) -> torch.Tensor:
    """Reference: run the Newton-Schulz iteration on the dense update itself."""
    x = matrix.to(dtype=torch.float64)
    x = x / torch.linalg.matrix_norm(x).clamp_min(config.eps)
    for steps, (a, b, c) in (
        (config.fast_steps, config.fast_coefficients),
        (config.stable_steps, config.stable_coefficients),
    ):
        for _ in range(steps):
            gram = x @ x.transpose(-2, -1)
            x = a * x + b * (gram @ x) + c * ((gram @ gram) @ x)
    target = torch.linalg.svdvals(matrix.to(dtype=torch.float64)).sum()
    return x * (target / torch.linalg.svdvals(x).sum())


def test_default_config_is_four_plus_one():
    config = LoRANormConfig()
    assert (config.fast_steps, config.stable_steps) == (4, 1)
    assert config.fast_coefficients == (3.4445, -4.7750, 2.0315)
    assert config.stable_coefficients == (2.0, -1.5, 0.5)


def test_gains_are_rebalanced_and_nuclear_norm_is_restored():
    sigma = torch.tensor([8.0, 1.0, 0.2, 0.02])
    gains = normalize_gains(sigma)

    assert gains.dtype == sigma.dtype
    assert torch.all(gains >= 0)
    assert float(gains.sum()) == pytest.approx(float(sigma.sum()), rel=1e-6)
    assert effective_rank(gains) > effective_rank(sigma)


def test_zero_steps_is_the_identity():
    sigma = torch.tensor([3.0, 2.0, 0.5])
    gains = normalize_gains(sigma, LoRANormConfig(fast_steps=0, stable_steps=0))
    assert torch.allclose(gains, sigma, atol=1e-6)


def test_degenerate_spectra():
    assert normalize_gains(torch.zeros(0)).numel() == 0
    assert torch.equal(normalize_gains(torch.zeros(4)), torch.zeros(4))
    assert effective_rank(torch.zeros(4)) == 0.0


def test_gain_update_matches_dense_matrix_iteration():
    torch.manual_seed(0)
    B = torch.randn(6, 3)
    A = torch.randn(3, 5)
    config = LoRANormConfig(fast_steps=3, stable_steps=1)

    B_new, A_new, _ = normalize_lora_factors(B, A, config)

    expected = _explicit_matrix_iteration(B @ A, config)
    assert torch.allclose((B_new @ A_new).double(), expected, atol=1e-5, rtol=1e-5)


def test_directions_are_kept_and_only_gains_change():
    torch.manual_seed(0)
    B = torch.randn(32, 4)
    A = torch.randn(4, 24)

    B_new, A_new, stats = normalize_lora_factors(B, A)

    assert B_new.shape == B.shape and A_new.shape == A.shape
    U, sigma, Vh = lowrank_svd_from_ba(B, A)
    U_new, sigma_new, Vh_new = lowrank_svd_from_ba(B_new, A_new)
    # Every singular direction survives (up to sign and re-ordering of the gains).
    for overlap in ((U.T @ U_new).abs(), (Vh @ Vh_new.T).abs()):
        assert torch.allclose(overlap.max(dim=0).values, torch.ones(4), atol=1e-4)
        assert torch.allclose(overlap.sum(dim=0), torch.ones(4), atol=1e-3)
        assert torch.allclose(overlap.sum(dim=1), torch.ones(4), atol=1e-3)
    assert float(sigma_new.sum()) == pytest.approx(float(sigma.sum()), rel=1e-5)
    assert stats["rank"] == 4
    assert stats["effective_rank_after"] > stats["effective_rank_before"]
    assert stats["nuclear_norm_after"] == pytest.approx(stats["nuclear_norm_before"], rel=1e-5)


def test_factors_are_balanced():
    torch.manual_seed(0)
    B_new, A_new, _ = normalize_lora_factors(torch.randn(16, 4), torch.randn(4, 12))
    assert torch.allclose(B_new.norm(dim=0), A_new.norm(dim=1), atol=1e-5)


def test_qr_svd_reconstructs_the_update():
    torch.manual_seed(0)
    B = torch.randn(10, 3)
    A = torch.randn(3, 7)
    U, sigma, Vh = lowrank_svd_from_ba(B, A)
    B_rebuilt, A_rebuilt = rebuild_ba_from_uv_sigma(U, Vh, sigma)
    assert torch.allclose(B_rebuilt @ A_rebuilt, B @ A, atol=1e-5)


def test_negative_step_counts_are_rejected():
    with pytest.raises(ValueError):
        LoRANormConfig(fast_steps=-1)
