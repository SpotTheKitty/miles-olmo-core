"""Sharded HF snapshot writing used by the Core trainer's export_hf."""

import json

import pytest
import torch
from safetensors import safe_open
from safetensors import torch as safetensors_torch

from miles.backends.core_utils import hf_snapshot


def _state():
    torch.manual_seed(0)
    return {
        "model.embed_tokens.weight": torch.randn(64, 16, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "model.layers.0.mlp.experts.0.up_proj.weight": torch.randn(32, 16, dtype=torch.bfloat16),
        "model.layers.0.linear_attn.A_log": torch.randn(4, dtype=torch.float32),
        "model.norm.weight": torch.ones(16, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(64, 16, dtype=torch.bfloat16),
    }


def _plan(state, num_shards):
    plan = hf_snapshot.ShardPlan(num_shards)
    owners = {name: plan.assign(name, value) for name, value in state.items()}
    return plan, owners


def _write_all_ranks(target, state, num_shards):
    """Run every rank's side of the export: each rank plans all tensors, keeps its own."""
    target.mkdir()
    for rank in range(num_shards):
        plan, owners = _plan(state, num_shards)
        local = {name: value for name, value in state.items() if owners[name] == rank}
        hf_snapshot.write_shard(target, plan, shard=rank, state=local)


def _read_with_index(target):
    index = json.loads((target / hf_snapshot.INDEX_NAME).read_text())
    loaded = {}
    for name, file_name in index["weight_map"].items():
        with safe_open(target / file_name, framework="pt", device="cpu") as source:
            assert source.metadata() == {"format": "pt"}
            loaded[name] = source.get_tensor(name)
    return index, loaded


def test_plan_balances_bytes_and_is_identical_on_every_rank():
    state = {f"w{index}": torch.empty(size, dtype=torch.bfloat16) for index, size in enumerate([8, 1, 1, 4, 2, 2, 6])}
    first, owners = _plan(state, 3)
    second, again = _plan(state, 3)
    assert owners == again
    assert first.index() == second.index()
    loads = [sum(state[name].nbytes for name in first.names(shard)) for shard in range(3)]
    # Greedy least-loaded assignment: no shard exceeds the lightest one by more than the largest tensor.
    assert max(loads) - min(loads) <= max(value.nbytes for value in state.values())
    assert sum(loads) == first.index()["metadata"]["total_size"] == sum(value.nbytes for value in state.values())


def test_plan_names_files_like_huggingface_and_skips_empty_shards():
    plan, owners = _plan({"a": torch.empty(4), "b": torch.empty(2)}, 4)
    assert owners == {"a": 0, "b": 1}
    assert plan.file_names() == {0: "model-00001-of-00002.safetensors", 1: "model-00002-of-00002.safetensors"}
    assert plan.names(3) == set()
    assert plan.index()["weight_map"] == {
        "a": "model-00001-of-00002.safetensors",
        "b": "model-00002-of-00002.safetensors",
    }


def test_plan_rejects_duplicate_names_and_empty_worlds():
    plan = hf_snapshot.ShardPlan(2)
    plan.assign("a", torch.empty(1))
    with pytest.raises(ValueError, match="twice"):
        plan.assign("a", torch.empty(1))
    with pytest.raises(ValueError, match="positive"):
        hf_snapshot.ShardPlan(0)


@pytest.mark.parametrize("num_shards", [1, 3, 16])
def test_ranks_write_a_sharded_snapshot_that_round_trips(tmp_path, num_shards):
    state = _state()
    target = tmp_path / "snapshot"
    _write_all_ranks(target, state, num_shards)

    index, loaded = _read_with_index(target)
    shards = sorted(path.name for path in target.glob("*.safetensors"))
    assert shards == sorted(set(index["weight_map"].values()))
    assert len(shards) == min(num_shards, len(state))
    assert index["metadata"]["total_size"] == sum(value.nbytes for value in state.values())
    assert loaded.keys() == state.keys()
    for name, value in state.items():
        assert loaded[name].dtype == value.dtype
        torch.testing.assert_close(loaded[name], value, rtol=0, atol=0)


def test_huggingface_loads_the_sharded_snapshot(tmp_path):
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    source = transformers.LlamaForCausalLM(config)
    state = {name: value.detach().clone() for name, value in source.state_dict().items()}
    target = tmp_path / "snapshot"
    _write_all_ranks(target, state, 3)
    config.save_pretrained(target)

    loaded = transformers.LlamaForCausalLM.from_pretrained(target)
    for name, value in loaded.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)


def test_sglang_selects_every_indexed_shard(tmp_path):
    weight_utils = pytest.importorskip("sglang.srt.model_loader.weight_utils")
    state = _state()
    target = tmp_path / "snapshot"
    _write_all_ranks(target, state, 4)
    files = sorted(str(path) for path in target.glob("*.safetensors"))
    selected = weight_utils.filter_duplicate_safetensors_files(files, str(target), hf_snapshot.INDEX_NAME)
    assert sorted(selected) == files
    loaded = dict(weight_utils.safetensors_weights_iterator(selected))
    assert loaded.keys() == state.keys()
    for name, value in state.items():
        torch.testing.assert_close(loaded[name], value, rtol=0, atol=0)


def test_write_shard_keeps_fresh_tensors_and_copies_only_views_and_aliases():
    fused = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    query, key = fused.split((4, 2))
    fresh = torch.arange(4, dtype=torch.float32)
    transposed = torch.arange(6, dtype=torch.float32).reshape(2, 3).T
    owned = hf_snapshot._owned_tensors(
        {"fresh": fresh, "query": query, "key": key, "alias": fresh, "transposed": transposed}
    )
    assert owned["fresh"].data_ptr() == fresh.data_ptr()
    for name in ("query", "key", "alias", "transposed"):
        assert owned[name].untyped_storage().nbytes() == owned[name].nbytes
        assert owned[name].data_ptr() != fresh.data_ptr()
    torch.testing.assert_close(owned["query"], query)
    torch.testing.assert_close(owned["transposed"], transposed)
    # safetensors refuses views and shared storage; the owned set writes as-is.
    safetensors_torch.save(owned)


def test_write_shard_rejects_a_state_that_does_not_match_the_plan(tmp_path):
    plan, _ = _plan({"a": torch.empty(2), "b": torch.empty(2)}, 2)
    with pytest.raises(RuntimeError, match="plan assigns"):
        hf_snapshot.write_shard(tmp_path, plan, shard=0, state={"b": torch.empty(2)})


def test_write_shard_requires_the_directory_only_where_a_file_is_written(tmp_path):
    plan, _ = _plan({"a": torch.empty(2), "b": torch.empty(2)}, 2)
    with pytest.raises(FileNotFoundError, match="not visible"):
        hf_snapshot.write_shard(tmp_path / "missing", plan, shard=1, state={"b": torch.empty(2)})
    # Rank-0-only fallback: a rank that owns no shard never touches the (node-local) directory.
    single, _ = _plan({"a": torch.empty(2), "b": torch.empty(2)}, 1)
    hf_snapshot.write_shard(tmp_path / "missing", single, shard=1, state={})


def test_rank_without_tensors_writes_nothing_and_empty_export_fails(tmp_path):
    plan, _ = _plan({"a": torch.empty(2)}, 2)
    hf_snapshot.write_shard(tmp_path, plan, shard=1, state={})
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(RuntimeError, match="no weights"):
        hf_snapshot.write_shard(tmp_path, hf_snapshot.ShardPlan(2), shard=0, state={})


def test_probe_matches_only_the_directory_rank_zero_created(tmp_path):
    shared = tmp_path / "shared"
    shared.mkdir()
    hf_snapshot.write_probe(shared, "token-a")
    assert hf_snapshot.probe_matches(shared, "token-a")
    assert not hf_snapshot.probe_matches(shared, "token-b")
    other = tmp_path / "other-node"
    other.mkdir()
    assert not hf_snapshot.probe_matches(other, "token-a")
    assert not hf_snapshot.probe_matches(tmp_path / "absent", "token-a")
    (other / hf_snapshot.PROBE_NAME).write_bytes(b"\xff\xfe not utf-8")
    assert not hf_snapshot.probe_matches(other, "token-a")
    (other / hf_snapshot.PROBE_NAME).unlink()
    (other / hf_snapshot.PROBE_NAME).mkdir()
    assert not hf_snapshot.probe_matches(other, "token-a")


def test_commit_removes_the_probe_then_marks_complete(tmp_path):
    hf_snapshot.write_probe(tmp_path, "token")
    hf_snapshot.commit(tmp_path)
    assert not (tmp_path / hf_snapshot.PROBE_NAME).exists()
    assert (tmp_path / ".complete").is_file()
