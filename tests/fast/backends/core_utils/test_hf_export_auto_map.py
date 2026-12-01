"""Verify HF export bundles all local auto_map model modules for dynamic reload."""

import json
from pathlib import Path

import pytest
import torch
from transformers import PretrainedConfig
from transformers.dynamic_module_utils import get_class_from_dynamic_module

pytest.importorskip("olmo_core")

from olmo_core.nn.moe.v2.hf.configuration_olmo3moe import Olmo3MoeConfig

from miles.backends.core_utils import models


class _GenericAutoMapConfig(PretrainedConfig):
    model_type = "generic_auto_map_test"


def test_save_hf_config_olmo3moe_bundles_modeling_and_reloads_dynamically(tmp_path: Path):
    cfg = Olmo3MoeConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        layer_types=["linear_attention", "full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
    )
    original_auto_map = getattr(cfg, "auto_map", None)

    out_dir = tmp_path / "exported_hf"
    models.save_hf_config(cfg, out_dir)

    assert getattr(cfg, "auto_map", None) == original_auto_map
    for name in ("config.json", "configuration_olmo3moe.py", "modeling_olmo3moe.py", "moe_numerics.py"):
        assert (out_dir / name).is_file(), f"Expected {name} in exported HF directory"

    saved = json.loads((out_dir / "config.json").read_text())
    assert saved["auto_map"]["AutoConfig"] == "configuration_olmo3moe.Olmo3MoeConfig"
    assert saved["auto_map"]["AutoModelForCausalLM"] == "modeling_olmo3moe.Olmo3MoeForCausalLM"

    model_cls = get_class_from_dynamic_module(saved["auto_map"]["AutoModelForCausalLM"], str(out_dir))
    with torch.device("meta"):
        model = model_cls(cfg)
    assert model is not None


def test_save_hf_config_copies_missing_auto_map_modules_from_source(tmp_path: Path):
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    (source_dir / "helper_custom.py").write_text("VALUE = 42\n")
    (source_dir / "modeling_custom.py").write_text(
        "from .helper_custom import VALUE\n\nclass CustomForCausalLM:\n    v = VALUE\n"
    )

    cfg = _GenericAutoMapConfig(auto_map={"AutoModelForCausalLM": "modeling_custom.CustomForCausalLM"})
    out_dir = tmp_path / "exported"
    models.save_hf_config(cfg, out_dir, source=source_dir)

    assert (out_dir / "modeling_custom.py").is_file()
    assert (out_dir / "helper_custom.py").is_file()


def test_save_hf_config_raises_on_missing_local_auto_map_module(tmp_path: Path):
    cfg = _GenericAutoMapConfig(auto_map={"AutoModelForCausalLM": "modeling_missing.MissingForCausalLM"})
    out_dir = tmp_path / "exported"
    with pytest.raises(FileNotFoundError, match="modeling_missing.py"):
        models.save_hf_config(cfg, out_dir)


def test_save_hf_config_ignores_remote_hub_auto_map_references(tmp_path: Path):
    cfg = _GenericAutoMapConfig(
        auto_map={"AutoModelForCausalLM": "allenai/example--modeling_remote.RemoteForCausalLM"}
    )
    out_dir = tmp_path / "exported"
    models.save_hf_config(cfg, out_dir)
    assert (out_dir / "config.json").is_file()
