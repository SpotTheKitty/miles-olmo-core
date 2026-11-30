"""Unit tests for failure-only non-finite forward and policy loss forensics."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import distributed as dist
from torch import multiprocessing as mp
from torch import nn

from miles.backends.core_utils import nonfinite_forensics
from miles.backends.training_utils import parallel
from miles.backends.training_utils.loss.hub import corrections
from miles.utils import distributed_utils
from miles.utils.ft_utils.process_group_utils import GroupInfo


class _NaNBlock(nn.Module):
    def __init__(self, *, inject_nan: bool = True, corrupt_weight: bool = False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4, 4))
        if corrupt_weight:
            with torch.no_grad():
                self.weight[0, 0] = float("nan")
        self.inject_nan = inject_nan

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x @ self.weight
        if self.inject_nan:
            out = out.clone()
            out[0, 5, 1] = float("nan")
        return out


class _ToyModel(nn.Module):
    def __init__(self, *, inject_nan: bool = True, corrupt_weight: bool = False):
        super().__init__()
        self.stem = nn.Linear(4, 4, bias=False)
        self.kda = _NaNBlock(inject_nan=inject_nan, corrupt_weight=corrupt_weight)
        self.lm_head = nn.Linear(4, 6, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.kda(self.stem(x)))


def _sample_batch() -> dict:
    # Match packing.py:49 where max_doc_lens is a single-element list [max(lengths)].
    return {
        "tokens": torch.arange(7, dtype=torch.long).unsqueeze(0),
        "doc_lens": torch.tensor([3, 4], dtype=torch.int32),
        "max_doc_lens": [4],
        "total_lengths": [3, 4],
        "response_lengths": [2, 2],
        "loss_masks": [torch.ones(2), torch.ones(2)],
        "advantages": [torch.tensor([0.5, -0.5]), torch.tensor([0.2, -0.2])],
        "rollout_log_probs": [torch.tensor([-1.0, -1.2]), torch.tensor([-0.8, -0.9])],
    }


def test_healthy_microbatch_skips_replay_and_dump(tmp_path):
    model = _ToyModel(inject_nan=False)
    x = torch.randn(1, 7, 4)
    logits = model(x)
    replay_calls = {"count": 0}

    def forward_fn():
        replay_calls["count"] += 1
        return model(x)

    nonfinite_forensics.check_microbatch_and_diagnose(
        args=SimpleNamespace(save=str(tmp_path)),
        model=model,
        forward_fn=forward_fn,
        batch=_sample_batch(),
        logits=logits,
        loss=torch.tensor(0.25),
        step=10,
        rollout_id=9,
        microbatch_index=0,
        num_microbatches=4,
    )
    assert replay_calls["count"] == 0
    assert not (tmp_path / "nonfinite-dumps").exists()


def test_nonfinite_logits_pinpoints_layer_and_persists_json_without_raw_bundle_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv(nonfinite_forensics.DUMP_BATCH_ENV, raising=False)
    model = _ToyModel(inject_nan=True, corrupt_weight=False)
    x = torch.randn(1, 7, 4)
    logits = model(x)
    # Simulate losses.py nan_to_num masking a forward NaN into a finite scalar loss.
    masked_loss = torch.tensor(0.123)

    with pytest.raises(RuntimeError) as exc_info:
        nonfinite_forensics.check_microbatch_and_diagnose(
            args=SimpleNamespace(save=str(tmp_path)),
            model=model,
            forward_fn=lambda: model(x),
            batch=_sample_batch(),
            logits=logits,
            loss=masked_loss,
            step=369,
            rollout_id=368,
            microbatch_index=17,
            num_microbatches=33,
        )

    message = str(exc_info.value)
    assert "Non-finite forward logits" in message
    assert "first_module=kda [_NaNBlock]" in message
    assert "inputs_finite=True, params_finite=True" in message
    assert "first_token=5, doc=1+2" in message

    report_path = tmp_path / "nonfinite-dumps" / "step-000369-rank-00-mb-17.json"
    batch_path = tmp_path / "nonfinite-dumps" / "step-000369-rank-00-mb-17.pt"
    assert report_path.is_file()
    assert not batch_path.exists()

    report = json.loads(report_path.read_text())
    assert report["event"] == "non_finite_forward"
    assert report["batch"]["max_doc_lens"] == [4]
    assert report["batch_dump_path"] is None
    assert report["logits_location"] == {"first_nonfinite_token": 5, "first_nonfinite_doc": 1, "offset_in_doc": 2}
    assert report["replay_bisection"]["replay_logits_finite"] is False
    first_mod = report["replay_bisection"]["first_nonfinite_module"]
    assert first_mod["module"] == "kda"
    assert first_mod["inputs_finite"] is True
    assert first_mod["params_finite"] is True
    assert first_mod["nonfinite_params"] == []
    assert report["batch"]["rollout_log_probs_finite"] is True
    assert report["batch"]["advantages_finite"] is True


def test_opt_in_env_persists_raw_batch_bundle(tmp_path, monkeypatch):
    monkeypatch.setenv(nonfinite_forensics.DUMP_BATCH_ENV, "1")
    model = _ToyModel(inject_nan=True)
    x = torch.randn(1, 7, 4)
    logits = model(x)

    with pytest.raises(RuntimeError):
        nonfinite_forensics.check_microbatch_and_diagnose(
            args=SimpleNamespace(save=str(tmp_path)),
            model=model,
            forward_fn=lambda: model(x),
            batch=_sample_batch(),
            logits=logits,
            loss=torch.tensor(float("nan")),
            step=1,
            rollout_id=0,
            microbatch_index=0,
            num_microbatches=1,
        )

    batch_path = tmp_path / "nonfinite-dumps" / "step-000001-rank-00-mb-00.pt"
    assert batch_path.is_file()
    bundle = torch.load(batch_path, weights_only=False)
    assert bundle["total_lengths"] == [3, 4]
    assert bundle["max_doc_lens"] == [4]
    assert bundle["tokens"].shape == (1, 7)


def test_corrupted_weight_flags_nonfinite_params(tmp_path):
    model = _ToyModel(inject_nan=False, corrupt_weight=True)
    x = torch.randn(1, 7, 4)
    logits = model(x)

    with pytest.raises(RuntimeError) as exc_info:
        nonfinite_forensics.check_microbatch_and_diagnose(
            args=SimpleNamespace(save=str(tmp_path)),
            model=model,
            forward_fn=lambda: model(x),
            batch=_sample_batch(),
            logits=logits,
            loss=torch.tensor(float("nan")),
            step=12,
            rollout_id=11,
            microbatch_index=2,
            num_microbatches=8,
        )

    assert "params_finite=False" in str(exc_info.value)
    report = json.loads((tmp_path / "nonfinite-dumps" / "step-000012-rank-00-mb-02.json").read_text())
    first_mod = report["replay_bisection"]["first_nonfinite_module"]
    assert first_mod["module"] == "kda"
    assert first_mod["params_finite"] is False
    assert first_mod["nonfinite_params"] == ["weight"]


def test_finite_replay_reports_finiteness_without_claiming_nondeterminism(tmp_path):
    model = _ToyModel(inject_nan=False)
    x = torch.randn(1, 7, 4)
    bad_logits = model(x).clone()
    bad_logits[0, 2, 0] = float("inf")

    with pytest.raises(RuntimeError) as exc_info:
        nonfinite_forensics.check_microbatch_and_diagnose(
            args=SimpleNamespace(save=str(tmp_path)),
            model=model,
            forward_fn=lambda: model(x),
            batch=_sample_batch(),
            logits=bad_logits,
            loss=torch.tensor(float("nan")),
            step=5,
            rollout_id=4,
            microbatch_index=1,
            num_microbatches=2,
        )

    message = str(exc_info.value)
    assert "replay_logits_finite=True" in message
    assert "non-deterministic" not in message
    report = json.loads((tmp_path / "nonfinite-dumps" / "step-000005-rank-00-mb-01.json").read_text())
    assert report["logits_stats"]["inf_count"] == 1
    assert report["replay_bisection"]["replay_logits_finite"] is True
    assert report["replay_bisection"]["first_nonfinite_module"] is None


def test_nonfailing_rank_participates_in_symmetric_replay_without_dump(tmp_path, monkeypatch):
    model = _ToyModel(inject_nan=False)
    x = torch.randn(1, 7, 4)
    logits = model(x)
    replay_calls = {"count": 0}
    gather_responses = iter(
        [[None, "Non-finite forward logits"], [None, "rank 1: ValueError: Non-finite forward logits"]]
    )

    monkeypatch.setattr(nonfinite_forensics, "_all_gather_objects", lambda value: next(gather_responses))

    def forward_fn():
        replay_calls["count"] += 1
        return model(x)

    with pytest.raises(RuntimeError, match="rank 1: ValueError: Non-finite forward logits"):
        nonfinite_forensics.check_microbatch_and_diagnose(
            args=SimpleNamespace(save=str(tmp_path)),
            model=model,
            forward_fn=forward_fn,
            batch=_sample_batch(),
            logits=logits,
            loss=torch.tensor(0.5),
            step=369,
            rollout_id=368,
            microbatch_index=0,
            num_microbatches=4,
        )

    assert replay_calls["count"] == 1
    assert not (tmp_path / "nonfinite-dumps").exists()


def test_hook_error_is_contained_before_later_collective_and_report_error_still_gathers(tmp_path, monkeypatch):
    collective_entered = {"count": 0}

    class _CollectiveTail(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            collective_entered["count"] += 1
            return x

    class _TwoStageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.stage1 = _NaNBlock(inject_nan=True)
            self.collective_stage2 = _CollectiveTail()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.collective_stage2(self.stage1(x))

    model = _TwoStageModel()
    x = torch.randn(1, 7, 4)
    logits = model(x)
    collective_entered["count"] = 0

    # Inject a recoverable diagnostic failure inside the stage1 hook before stage2 runs.
    monkeypatch.setattr(
        nonfinite_forensics,
        "_module_params_finiteness",
        lambda mod: (_ for _ in ()).throw(RuntimeError("simulated OOM in hook")),
    )
    # Also inject a failure during batch summary to prove the final gather is still reached.
    monkeypatch.setattr(
        nonfinite_forensics,
        "_summarize_batch",
        lambda batch: (_ for _ in ()).throw(TypeError("unexpected batch field")),
    )

    gather_calls = []

    def fake_gather(value):
        gather_calls.append(value)
        return [value, None]

    monkeypatch.setattr(nonfinite_forensics, "_all_gather_objects", fake_gather)

    with pytest.raises(RuntimeError) as exc_info:
        nonfinite_forensics.check_microbatch_and_diagnose(
            args=SimpleNamespace(save=str(tmp_path)),
            model=model,
            forward_fn=lambda: model(x),
            batch=_sample_batch(),
            logits=logits,
            loss=torch.tensor(float("nan")),
            step=20,
            rollout_id=19,
            microbatch_index=0,
            num_microbatches=2,
        )

    # Stage 2 collective ran to completion despite the stage 1 hook error.
    assert collective_entered["count"] == 1
    # Both initial reason gather and final error gather were reached.
    assert len(gather_calls) == 2
    assert "Non-finite forward logits" in str(exc_info.value)
    assert "diagnostic_error=TypeError: unexpected batch field" in str(exc_info.value)


def test_finite_logits_nonfinite_loss_reports_loss_failure(tmp_path):
    model = _ToyModel(inject_nan=False)
    x = torch.randn(1, 7, 4)
    logits = model(x)

    with pytest.raises(RuntimeError) as exc_info:
        nonfinite_forensics.check_microbatch_and_diagnose(
            args=SimpleNamespace(save=str(tmp_path)),
            model=model,
            forward_fn=lambda: model(x),
            batch=_sample_batch(),
            logits=logits,
            loss=torch.tensor(float("nan")),
            step=7,
            rollout_id=6,
            microbatch_index=3,
            num_microbatches=4,
        )

    message = str(exc_info.value)
    assert "Non-finite policy loss" in message
    assert "non-deterministic" not in message
    report = json.loads((tmp_path / "nonfinite-dumps" / "step-000007-rank-00-mb-03.json").read_text())
    assert report["event"] == "non_finite_loss"
    assert report["logits_stats"]["finite"] is True
    assert report["loss_value"] == "nan"
    assert Path(report["report_path"]).is_file()


@pytest.mark.parametrize("fn", [corrections.vanilla_tis_function, corrections.icepop_function])
def test_tis_corrections_mask_excluded_tokens_before_multiplying_pg_loss(fn):
    args = SimpleNamespace(tis_clip_low=0.0, tis_clip=2.0, qkv_format="thd")
    pg_loss = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    # Token 1 is excluded (loss_mask=0) with non-finite log-ratio (-inf - -inf = nan).
    train_log_probs = [torch.tensor([-0.5, float("-inf"), -0.2])]
    rollout_log_probs = [torch.tensor([-0.5, float("-inf"), -0.2])]
    loss_masks = [torch.tensor([1.0, 0.0, 1.0])]

    weighted, masks, metrics = fn(
        args,
        pg_loss=pg_loss,
        train_log_probs=train_log_probs,
        rollout_log_probs=rollout_log_probs,
        loss_masks=loss_masks,
    )
    assert masks is loss_masks
    total = (weighted * loss_masks[0]).sum()
    assert bool(torch.isfinite(total))
    assert float(total.item()) == pytest.approx(4.0)
    total.backward()
    assert bool(torch.isfinite(pg_loss.grad).all())
    assert pg_loss.grad.tolist() == pytest.approx([1.0, 0.0, 1.0])
    for name, value in metrics.items():
        assert bool(torch.isfinite(value).all()), f"metric {name} poisoned by excluded token"


@pytest.mark.parametrize("fn", [corrections.vanilla_tis_function, corrections.icepop_function])
@pytest.mark.parametrize("cp_rank", [0, 1])
def test_tis_corrections_align_masks_with_cp2_and_unequal_response_lengths(fn, cp_rank, monkeypatch):
    one = GroupInfo(rank=0, size=1, group=None)
    cp = GroupInfo(rank=cp_rank, size=2, group=None)
    monkeypatch.setattr(
        parallel,
        "_parallel_state",
        parallel.ParallelState(intra_dp=one, intra_dp_cp=cp, cp=cp, tp=one, pp=one, ep=one, etp=one, indep_dp=one),
    )
    args = SimpleNamespace(tis_clip_low=0.0, tis_clip=2.0, qkv_format="thd")
    # Two packed sequences with unequal prompt/response lengths under CP=2 zigzag slicing:
    # Sample 0: total=8, response=4 -> mask indices [0,1,2,3]; CP=2 puts tokens [0,1] on rank 1 and [2,3] on rank 0
    # Sample 1: total=12, response=6 -> mask indices [0..5]
    total_lengths = [8, 12]
    response_lengths = [4, 6]
    loss_masks = [
        torch.tensor([1.0, 0.0, 1.0, 0.0]),
        torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
    ]
    local_masks = corrections.get_local_response_loss_masks(
        total_lengths, response_lengths, loss_masks, args.qkv_format, None
    )
    local_cat = torch.cat(local_masks, dim=0)
    # Put NaN on every excluded local token and finite logprob on every active local token.
    train_local = [
        torch.where(m.bool(), torch.full_like(m, -0.5), torch.full_like(m, float("-inf"))) for m in local_masks
    ]
    rollout_local = [
        torch.where(m.bool(), torch.full_like(m, -0.5), torch.full_like(m, float("-inf"))) for m in local_masks
    ]
    pg_loss = torch.ones(local_cat.shape, requires_grad=True)

    weighted, masks, metrics = fn(
        args,
        pg_loss=pg_loss,
        train_log_probs=train_local,
        rollout_log_probs=rollout_local,
        loss_masks=loss_masks,
        total_lengths=total_lengths,
        response_lengths=response_lengths,
        max_seq_lens=None,
    )
    assert masks is loss_masks
    total = (weighted * local_cat).sum()
    assert bool(torch.isfinite(total))
    assert float(total.item()) == pytest.approx(float(local_cat.sum().item()))
    total.backward()
    assert bool(torch.isfinite(pg_loss.grad).all())
    assert pg_loss.grad.tolist() == pytest.approx(local_cat.tolist())
    for name, value in metrics.items():
        assert bool(torch.isfinite(value).all()), f"CP={cp_rank} metric {name} poisoned by excluded token"


def test_forensics_distinguishes_active_vs_excluded_token_finiteness(tmp_path):
    model = _ToyModel(inject_nan=False)
    x = torch.randn(1, 7, 4)
    logits = model(x)
    batch = _sample_batch()
    batch["loss_masks"] = [torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0])]
    batch["rollout_log_probs"] = [torch.tensor([-1.0, float("nan")]), torch.tensor([-0.8, -0.9])]
    batch["training_log_probs"] = [torch.tensor([-1.0, -1.1]), torch.tensor([-0.8, -0.9])]

    with pytest.raises(RuntimeError, match="Non-finite policy loss"):
        nonfinite_forensics.check_microbatch_and_diagnose(
            args=SimpleNamespace(save=str(tmp_path)),
            model=model,
            forward_fn=lambda: model(x),
            batch=batch,
            logits=logits,
            loss=torch.tensor(float("nan")),
            step=9,
            rollout_id=8,
            microbatch_index=0,
            num_microbatches=1,
        )

    report = json.loads((tmp_path / "nonfinite-dumps" / "step-000009-rank-00-mb-00.json").read_text())
    assert report["batch"]["rollout_log_probs_by_mask"] == {"active_finite": True, "excluded_finite": False}
    assert report["batch"]["training_log_probs_by_mask"] == {"active_finite": True, "excluded_finite": True}


class _DistributedCollectiveModel(nn.Module):
    def __init__(self, *, inject_nan: bool):
        super().__init__()
        self.stage1 = _NaNBlock(inject_nan=inject_nan)
        self.stage2 = nn.Linear(4, 4, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.stage1(x)
        # Simulate a downstream EP/FSDP collective that every rank must reach.
        sync = torch.ones(1, dtype=torch.float32)
        dist.all_reduce(sync, op=dist.ReduceOp.SUM)
        return self.stage2(hidden) + sync * 0.0


def _gloo_hook_error_worker(rank: int, world_size: int, store_path: str, save_dir: str) -> None:
    store = dist.FileStore(store_path, world_size)
    dist.init_process_group(
        backend="gloo",
        store=store,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=15),
    )
    distributed_utils.GLOO_GROUP = None
    distributed_utils.init_gloo_group()
    original_param_check = nonfinite_forensics._module_params_finiteness
    try:
        model = _DistributedCollectiveModel(inject_nan=(rank == 0))
        x = torch.randn(1, 7, 4)
        logits = model(x)
        loss = torch.tensor(float("nan") if rank == 0 else 0.5)
        if rank == 0:
            nonfinite_forensics._module_params_finiteness = lambda mod: (_ for _ in ()).throw(
                RuntimeError("simulated rank-0 hook failure")
            )
        with pytest.raises(RuntimeError) as exc_info:
            nonfinite_forensics.check_microbatch_and_diagnose(
                args=SimpleNamespace(save=save_dir),
                model=model,
                forward_fn=lambda: model(x),
                batch=_sample_batch(),
                logits=logits,
                loss=loss,
                step=21,
                rollout_id=20,
                microbatch_index=0,
                num_microbatches=1,
            )
        # Both the failing rank (0) and the healthy peer (1) reach final agreement
        # with rank 0's failure reason without hanging on stage2's all_reduce.
        assert "rank 0: ValueError: Non-finite forward logits" in str(exc_info.value)
        if rank == 0:
            report = json.loads((Path(save_dir) / "nonfinite-dumps" / "step-000021-rank-00-mb-00.json").read_text())
            assert report["batch"]["max_doc_lens"] == [4]
            assert any("simulated rank-0 hook failure" in err for err in report["replay_bisection"]["hook_errors"])
    finally:
        nonfinite_forensics._module_params_finiteness = original_param_check
        distributed_utils.GLOO_GROUP = None
        dist.destroy_process_group()


def test_gloo_distributed_hook_error_does_not_strand_peer_collective(tmp_path):
    store_path = str(tmp_path / "gloo.store")
    save_dir = str(tmp_path / "save")
    mp.spawn(
        _gloo_hook_error_worker,
        args=(2, store_path, save_dir),
        nprocs=2,
        join=True,
    )
