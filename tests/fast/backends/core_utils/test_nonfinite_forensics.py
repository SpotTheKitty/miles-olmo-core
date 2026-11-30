"""Unit tests for failure-only non-finite forward and policy loss forensics."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from miles.backends.core_utils import nonfinite_forensics
from miles.backends.training_utils.loss.hub import corrections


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
    return {
        "tokens": torch.arange(7, dtype=torch.long).unsqueeze(0),
        "doc_lens": torch.tensor([3, 4], dtype=torch.int32),
        "max_doc_lens": 4,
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


def test_nonfinite_logits_pinpoints_layer_and_persists_dump_even_with_finite_loss(tmp_path):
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
    assert batch_path.is_file()

    report = json.loads(report_path.read_text())
    assert report["event"] == "non_finite_forward"
    assert report["logits_location"] == {"first_nonfinite_token": 5, "first_nonfinite_doc": 1, "offset_in_doc": 2}
    assert report["replay_bisection"]["replay_logits_finite"] is False
    first_mod = report["replay_bisection"]["first_nonfinite_module"]
    assert first_mod["module"] == "kda"
    assert first_mod["inputs_finite"] is True
    assert first_mod["params_finite"] is True
    assert first_mod["nonfinite_params"] == []
    assert report["batch"]["rollout_log_probs_finite"] is True
    assert report["batch"]["advantages_finite"] is True

    bundle = torch.load(batch_path, weights_only=False)
    assert bundle["total_lengths"] == [3, 4]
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


def test_ephemeral_fault_reports_nondeterministic_replay(tmp_path):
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

    assert "replay_logits_finite=True (non-deterministic)" in str(exc_info.value)
    report = json.loads((tmp_path / "nonfinite-dumps" / "step-000005-rank-00-mb-01.json").read_text())
    assert report["logits_stats"]["inf_count"] == 1
    assert report["replay_bisection"]["replay_logits_finite"] is True
    assert report["replay_bisection"]["first_nonfinite_module"] is None


def test_nonfailing_rank_participates_in_symmetric_replay_without_dump(tmp_path, monkeypatch):
    model = _ToyModel(inject_nan=False)
    x = torch.randn(1, 7, 4)
    logits = model(x)
    replay_calls = {"count": 0}
    gather_responses = iter([[None, "Non-finite forward logits"], [None, "rank 1: ValueError: Non-finite forward logits"]])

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


def test_finite_logits_nonfinite_loss_reports_loss_failure(tmp_path):
    model = _ToyModel(inject_nan=False)
    x = torch.randn(1, 7, 4)
    logits = model(x)

    with pytest.raises(RuntimeError, match="Non-finite policy loss"):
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
