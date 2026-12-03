"""Core trainer HF snapshot export across real Gloo ranks."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from torch import distributed as dist
from torch import multiprocessing as mp
from torch.distributed.distributed_c10d import default_pg_timeout

pytest.importorskip("olmo_core")

from miles.backends.core_utils import actor, hf_snapshot, models
from miles.utils import distributed_utils
from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER


def _state():
    torch.manual_seed(0)
    return {
        "model.embed_tokens.weight": torch.randn(32, 8, dtype=torch.bfloat16),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(8, 8, dtype=torch.bfloat16),
        "model.layers.0.linear_attn.A_log": torch.randn(4, dtype=torch.float32),
        "model.norm.weight": torch.ones(8, dtype=torch.bfloat16),
        "lm_head.weight": torch.randn(32, 8, dtype=torch.bfloat16),
    }


def _worker(tmp_path):
    worker = object.__new__(actor.OLMoCoreTrainRayActor)
    worker.args = SimpleNamespace(hf_checkpoint=str(tmp_path / "base"))
    worker.train_module = object()
    worker.hf_config = object()
    worker.clock = SimpleNamespace(completed_steps=50)
    return worker


def _patch_exports(monkeypatch, written):
    def iter_export_state(module, hf):
        # Like the collective export: every rank sees every full tensor in the same order.
        yield from _state().items()

    def write_shard(target, plan, *, shard, state):
        written.append(sorted(state))
        return original_write_shard(target, plan, shard=shard, state=state)

    original_write_shard = hf_snapshot.write_shard
    monkeypatch.setattr(models, "iter_export_state", iter_export_state)
    monkeypatch.setattr(
        models, "save_hf_config", lambda hf, path, *, source=None: (path / "config.json").write_text("{}")
    )
    monkeypatch.setattr(
        actor,
        "load_tokenizer",
        lambda path: SimpleNamespace(
            save_pretrained=lambda target: (Path(target) / "tokenizer.json").write_text("{}")
        ),
    )
    monkeypatch.setattr(hf_snapshot, "write_shard", write_shard)


def _single_rank(monkeypatch):
    monkeypatch.setattr(actor.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(actor.dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(actor.dist, "broadcast_object_list", lambda objects, src=0, group=None: None)
    monkeypatch.setattr(
        actor.dist, "all_gather_object", lambda errors, error, group=None: errors.__setitem__(0, error)
    )
    monkeypatch.setattr(distributed_utils, "get_gloo_group", lambda: None)


def _export_rank(rank, world_size, tmp_path, fail_rank, hidden_rank, hidden_exists):
    monkeypatch = pytest.MonkeyPatch()
    dist.init_process_group(
        backend="gloo", store=dist.FileStore(str(tmp_path / "store"), world_size), rank=rank, world_size=world_size
    )
    try:
        distributed_utils.init_gloo_group()
        worker = _worker(tmp_path)
        worker._export_gloo_group = dist.new_group(backend="gloo", timeout=actor.HF_EXPORT_WRITE_TIMEOUT)
        written, agreed_groups = [], []
        _patch_exports(monkeypatch, written)
        if rank == fail_rank:
            monkeypatch.setattr(
                hf_snapshot, "write_shard", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full"))
            )
        if rank == hidden_rank:
            # The same pathname is a different (empty or absent) directory on this node.
            elsewhere = tmp_path / f"node-local-{rank}" / "snapshot"
            if hidden_exists:
                # A stale, malformed probe from an unrelated export must still vote "no".
                elsewhere.mkdir(parents=True)
                (elsewhere / hf_snapshot.PROBE_NAME).write_bytes(b"\xff\xfe")
            probe_matches = hf_snapshot.probe_matches
            monkeypatch.setattr(hf_snapshot, "probe_matches", lambda target, token: probe_matches(elsewhere, token))
        agree = worker._agree
        worker._agree = lambda operation, *, group=None: agreed_groups.append(group) or agree(operation, group=group)
        (tmp_path / "base").mkdir(exist_ok=True)

        worker.capture_evaluation_snapshot(49, tmp_path / "snapshot")

        result = {
            "written": written,
            # Directory setup, shard writes and commit all wait on the export group's timeout.
            "export_phases_use_export_group": all(group is worker._export_gloo_group for group in agreed_groups),
            "export_phases": len(agreed_groups),
            "blocking": worker.consume_blocking_export_pause(),
        }
        (tmp_path / f"rank{rank}.json").write_text(json.dumps(result))
    finally:
        monkeypatch.undo()
        dist.destroy_process_group()


def _run(tmp_path, *, world_size=2, fail_rank=-1, hidden_rank=-1, hidden_exists=False):
    mp.spawn(
        _export_rank,
        args=(world_size, tmp_path, fail_rank, hidden_rank, hidden_exists),
        nprocs=world_size,
        join=True,
    )
    return [json.loads((tmp_path / f"rank{rank}.json").read_text()) for rank in range(world_size)]


def test_every_rank_writes_its_own_shard_and_rank_zero_commits(tmp_path):
    results = _run(tmp_path)
    target = tmp_path / "snapshot"

    assert (target / HF_EXPORT_COMPLETE_MARKER).is_file()
    assert not (target / hf_snapshot.PROBE_NAME).exists()
    assert (target / "config.json").is_file() and (target / "tokenizer.json").is_file()
    assert sorted(path.name for path in target.glob("*.safetensors")) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    index = json.loads((target / hf_snapshot.INDEX_NAME).read_text())
    state = _state()
    assert index["weight_map"].keys() == state.keys()
    for name, file_name in index["weight_map"].items():
        with safe_open(target / file_name, framework="pt", device="cpu") as source:
            torch.testing.assert_close(source.get_tensor(name), state[name], rtol=0, atol=0)

    # Each rank kept only its own share in host memory, and the shares cover the model once.
    shares = [set(result["written"][0]) for result in results]
    assert shares[0] and shares[1] and not shares[0] & shares[1]
    assert shares[0] | shares[1] == set(state)
    for result in results:
        assert result["export_phases_use_export_group"]
        assert result["export_phases"] == 3
        assert result["blocking"] is True


def test_a_failed_shard_write_is_an_evaluation_gap_on_every_rank(tmp_path):
    results = _run(tmp_path, fail_rank=1)
    target = tmp_path / "snapshot"

    # Both ranks returned from capture_evaluation_snapshot; rank 0 wrote its shard, then
    # removed the uncommitted directory so partial shards do not accumulate.
    assert [len(result["written"]) for result in results] == [1, 0]
    assert not target.exists()
    assert [result["blocking"] for result in results] == [True, True]


@pytest.mark.parametrize("hidden_exists", [False, True], ids=["absent", "same-path-other-directory"])
def test_a_directory_other_ranks_do_not_share_falls_back_to_a_rank_zero_writer(tmp_path, hidden_exists):
    results = _run(tmp_path, hidden_rank=1, hidden_exists=hidden_exists)
    if hidden_exists:
        elsewhere = tmp_path / "node-local-1" / "snapshot"
        assert [path.name for path in elsewhere.iterdir()] == [hf_snapshot.PROBE_NAME]
    target = tmp_path / "snapshot"

    assert (target / HF_EXPORT_COMPLETE_MARKER).is_file()
    assert [path.name for path in target.glob("*.safetensors")] == ["model-00001-of-00001.safetensors"]
    state = _state()
    assert results[0]["written"] == [sorted(state)]
    assert results[1]["written"] == [[]]
    index = json.loads((target / hf_snapshot.INDEX_NAME).read_text())
    assert set(index["weight_map"].values()) == {"model-00001-of-00001.safetensors"}
    with safe_open(target / "model-00001-of-00001.safetensors", framework="pt", device="cpu") as source:
        for name, value in state.items():
            torch.testing.assert_close(source.get_tensor(name), value, rtol=0, atol=0)


def test_a_failed_metadata_write_removes_the_new_directory_so_the_export_can_retry(tmp_path, monkeypatch):
    _patch_exports(monkeypatch, [])
    worker = _worker(tmp_path)
    worker._export_gloo_group = None
    _single_rank(monkeypatch)
    (tmp_path / "base").mkdir()
    saved = models.save_hf_config

    def failing_config(hf, path, *, source=None):
        raise OSError("quota exceeded")

    monkeypatch.setattr(models, "save_hf_config", failing_config)
    with pytest.raises(actor.AgreedError, match="quota exceeded"):
        worker.export_hf(49, str(tmp_path / "snapshot"))
    assert not (tmp_path / "snapshot").exists()

    monkeypatch.setattr(models, "save_hf_config", saved)
    worker.export_hf(49, str(tmp_path / "snapshot"))
    assert (tmp_path / "snapshot" / HF_EXPORT_COMPLETE_MARKER).is_file()


def test_direct_export_still_raises_agreed_failures(tmp_path, monkeypatch):
    _patch_exports(monkeypatch, [])
    worker = _worker(tmp_path)
    worker._export_gloo_group = None
    _single_rank(monkeypatch)
    (tmp_path / "base").mkdir()
    (tmp_path / "snapshot").mkdir()

    (tmp_path / "snapshot" / "keep.txt").write_text("pre-existing")

    # An existing directory is refused before any collective export starts, and left alone.
    with pytest.raises(actor.AgreedError, match="FileExistsError"):
        worker.export_hf(49, str(tmp_path / "snapshot"))
    assert (tmp_path / "snapshot" / "keep.txt").read_text() == "pre-existing"


def test_failed_direct_export_removes_its_partial_directory(tmp_path, monkeypatch):
    _patch_exports(monkeypatch, [])
    worker = _worker(tmp_path)
    worker._export_gloo_group = None
    _single_rank(monkeypatch)
    (tmp_path / "base").mkdir()

    def full_disk(target, plan, *, shard, state):
        (target / "model-00001-of-00001.safetensors").write_bytes(b"partial")
        raise OSError("No space left on device")

    monkeypatch.setattr(hf_snapshot, "write_shard", full_disk)
    with pytest.raises(actor.AgreedError, match="No space left"):
        worker.export_hf(49, str(tmp_path / "snapshot"))
    assert not (tmp_path / "snapshot").exists()


def test_non_agreed_export_errors_still_stop_training(tmp_path, monkeypatch):
    _patch_exports(monkeypatch, [])
    worker = _worker(tmp_path)
    worker._export_gloo_group = None
    _single_rank(monkeypatch)

    def broken_collective(module, hf):
        raise RuntimeError("NCCL gather failed")
        yield

    monkeypatch.setattr(models, "iter_export_state", broken_collective)
    (tmp_path / "base").mkdir()
    with pytest.raises(RuntimeError, match="NCCL gather failed") as raised:
        worker.capture_evaluation_snapshot(49, tmp_path / "snapshot")
    assert not isinstance(raised.value, actor.AgreedError)
    # Rank 0 removed the directory it created, so a later export can use the path.
    assert not (tmp_path / "snapshot").exists()


def test_export_write_timeout_exceeds_the_default_gloo_timeout():
    assert actor.HF_EXPORT_WRITE_TIMEOUT > default_pg_timeout


def test_a_failed_cleanup_is_logged_with_its_path(tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(actor.shutil, "rmtree", lambda path: (_ for _ in ()).throw(PermissionError("read-only")))
    monkeypatch.setattr(actor.logger, "warning", lambda message, *args: warnings.append(message % args))
    actor._remove_failed_snapshot(tmp_path / "snapshot")
    assert warnings == [f"Could not remove failed HF snapshot {tmp_path / 'snapshot'}: read-only"]
