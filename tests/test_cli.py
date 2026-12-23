from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

safetensors_torch = pytest.importorskip("safetensors.torch")

from lora_norm import normalize_adapter  # noqa: E402
from lora_norm.adapter_io import collect_lora_pairs, parse_lora_key  # noqa: E402
from lora_norm.cli import META_FILE_NAME, main  # noqa: E402

MODULES = [
    "base_model.model.model.layers.0.self_attn.q_proj",
    "base_model.model.model.layers.0.self_attn.o_proj",
    "base_model.model.model.layers.1.mlp.down_proj",
]


def _write_adapter(path: Path, rank: int = 4) -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    state_dict = {}
    for prefix in MODULES:
        state_dict[f"{prefix}.lora_A.weight"] = torch.randn(rank, 12)
        state_dict[f"{prefix}.lora_B.weight"] = torch.randn(16, rank)
    path.mkdir(parents=True)
    safetensors_torch.save_file(state_dict, str(path / "adapter_model.safetensors"))
    (path / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": 2 * rank}))
    (path / "tokenizer_config.json").write_text("{}")
    (path / "checkpoint-10").mkdir()
    (path / "checkpoint-10" / "adapter_model.safetensors").write_text("stale")
    return state_dict


def _spectrum(state_dict: dict[str, torch.Tensor], prefix: str) -> torch.Tensor:
    update = state_dict[f"{prefix}.lora_B.weight"] @ state_dict[f"{prefix}.lora_A.weight"]
    return torch.linalg.svdvals(update)


def test_parse_lora_key():
    assert parse_lora_key("m.layers.0.q_proj.lora_A.weight") == ("m.layers.0.q_proj", "A")
    assert parse_lora_key("m.layers.0.q_proj.lora_B.default.weight") == ("m.layers.0.q_proj", "B")
    assert parse_lora_key("m.layers.0.q_proj.lora_embedding_A") is None
    assert parse_lora_key("m.layers.0.q_proj.weight") is None


def test_collect_lora_pairs_filters_by_suffix(tmp_path):
    state_dict = _write_adapter(tmp_path / "lora")
    assert list(collect_lora_pairs(state_dict)) == sorted(MODULES)
    assert list(collect_lora_pairs(state_dict, ["all"])) == sorted(MODULES)
    assert list(collect_lora_pairs(state_dict, ["o_proj"])) == [MODULES[1]]
    with pytest.raises(RuntimeError, match="q_proj"):
        collect_lora_pairs(state_dict, ["missing_proj"])


def test_normalize_adapter_writes_a_complete_adapter(tmp_path):
    original = _write_adapter(tmp_path / "lora")
    out_dir = tmp_path / "lora-norm"

    meta = normalize_adapter(str(tmp_path / "lora"), str(out_dir))

    assert sorted(path.name for path in out_dir.iterdir()) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        META_FILE_NAME,
        "tokenizer_config.json",
    ]
    edited = safetensors_torch.load_file(str(out_dir / "adapter_model.safetensors"))
    assert edited.keys() == original.keys()
    for prefix in MODULES:
        assert edited[f"{prefix}.lora_A.weight"].shape == original[f"{prefix}.lora_A.weight"].shape
        assert edited[f"{prefix}.lora_A.weight"].dtype == original[f"{prefix}.lora_A.weight"].dtype
        before, after = _spectrum(original, prefix), _spectrum(edited, prefix)
        assert float(after.sum()) == pytest.approx(float(before.sum()), rel=1e-4)
        assert float(after.max() / after.min()) < float(before.max() / before.min())

    saved_meta = json.loads((out_dir / META_FILE_NAME).read_text())
    assert saved_meta["num_modules"] == meta["num_modules"] == len(MODULES)
    assert (saved_meta["fast_steps"], saved_meta["stable_steps"]) == (4, 1)
    assert saved_meta["mean_effective_rank_after"] > saved_meta["mean_effective_rank_before"]
    # The source adapter is left untouched.
    reloaded = safetensors_torch.load_file(str(tmp_path / "lora" / "adapter_model.safetensors"))
    assert all(torch.equal(reloaded[key], original[key]) for key in original)


def test_target_modules_restricts_the_edit(tmp_path):
    original = _write_adapter(tmp_path / "lora")
    out_dir = tmp_path / "lora-norm"

    normalize_adapter(str(tmp_path / "lora"), str(out_dir), target_modules=["o_proj"])

    edited = safetensors_torch.load_file(str(out_dir / "adapter_model.safetensors"))
    for prefix in MODULES:
        unchanged = torch.equal(edited[f"{prefix}.lora_A.weight"], original[f"{prefix}.lora_A.weight"])
        assert unchanged == (not prefix.endswith("o_proj"))


def test_existing_output_is_protected(tmp_path):
    _write_adapter(tmp_path / "lora")
    out_dir = tmp_path / "lora-norm"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("keep")

    with pytest.raises(ValueError, match="must differ"):
        normalize_adapter(str(tmp_path / "lora"), str(tmp_path / "lora"))
    with pytest.raises(FileExistsError):
        normalize_adapter(str(tmp_path / "lora"), str(out_dir))

    normalize_adapter(str(tmp_path / "lora"), str(out_dir), overwrite=True)
    assert (out_dir / "keep.txt").read_text() == "keep"
    assert (out_dir / "adapter_model.safetensors").exists()


def test_cli_entry_point(tmp_path, monkeypatch, capsys):
    _write_adapter(tmp_path / "lora")
    out_dir = tmp_path / "out"
    monkeypatch.setattr(
        "sys.argv",
        ["lora-norm", "--lora_path", str(tmp_path / "lora"), "--out_dir", str(out_dir),
         "--fast_steps", "8", "--stable_steps", "2"],
    )

    main()

    meta = json.loads((out_dir / META_FILE_NAME).read_text())
    assert (meta["fast_steps"], meta["stable_steps"]) == (8, 2)
    assert "normalized 3 modules" in capsys.readouterr().out
