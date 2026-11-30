"""Failure-only forensics for non-finite forward passes and policy losses.

Healthy microbatches pay only a zero-allocation finiteness check plus the
existing rank agreement gather. Only when at least one rank observes non-finite
logits or loss do all ranks participate in a symmetric ``torch.no_grad()``
replay of the failing microbatch (preserving EP/FSDP collectives) while failing
ranks attach exception-contained, zero-allocation module forward hooks to
pinpoint the first offending layer, verify parameter finiteness, and write a
structural JSON report under ``<save>/nonfinite-dumps/``.

Raw microbatch ``.pt`` bundles (which contain token IDs and training metadata)
are opt-in via ``OI_MILES_NONFINITE_DUMP_BATCH=1`` so shared checkpoint roots
do not persist raw prompt/completion content by default.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any

import torch
from torch import distributed as dist

from miles.backends.core_utils import data
from miles.utils import distributed_utils, logger_utils

logger = logger_utils.setup_logger(__name__)

DUMP_BATCH_ENV = "OI_MILES_NONFINITE_DUMP_BATCH"


def _iter_tensors(obj: Any):
    if isinstance(obj, torch.Tensor):
        yield obj
    elif isinstance(obj, (tuple, list)):
        for item in obj:
            yield from _iter_tensors(item)
    elif isinstance(obj, dict):
        for value in obj.values():
            yield from _iter_tensors(value)


def _to_local_detached(tensor: torch.Tensor) -> torch.Tensor:
    detached = tensor.detach()
    return detached.to_local() if hasattr(detached, "to_local") else detached


def _is_finite_zero_alloc(tensor: torch.Tensor) -> bool:
    """Check finiteness via local amin/amax reductions without allocating a boolean mask."""
    detached = _to_local_detached(tensor)
    if detached.numel() == 0:
        return True
    if not detached.is_floating_point() and not detached.is_complex():
        return True
    if detached.is_complex():
        return bool(torch.isfinite(detached).all())
    lo = detached.amin()
    hi = detached.amax()
    return bool(torch.isfinite(lo) and torch.isfinite(hi))


def _tensor_stats(tensor: torch.Tensor, *, chunk_rows: int = 4096) -> dict[str, Any]:
    detached = _to_local_detached(tensor)
    stats: dict[str, Any] = {
        "shape": list(detached.shape),
        "dtype": str(detached.dtype),
        "numel": int(detached.numel()),
        "finite": _is_finite_zero_alloc(detached),
        "nan_count": 0,
        "inf_count": 0,
        "max_abs_finite": None,
    }
    if detached.numel() == 0 or not detached.is_floating_point():
        return stats
    flat_rows = detached.reshape(-1, detached.shape[-1]) if detached.ndim >= 2 else detached.reshape(-1, 1)
    nan_count = 0
    inf_count = 0
    max_abs = None
    for start in range(0, flat_rows.shape[0], chunk_rows):
        chunk = flat_rows[start : start + chunk_rows]
        finite_mask = torch.isfinite(chunk)
        nan_count += int(torch.isnan(chunk).sum().item())
        inf_count += int(torch.isinf(chunk).sum().item())
        if bool(finite_mask.any()):
            chunk_max = float(chunk[finite_mask].float().abs().max().item())
            max_abs = chunk_max if max_abs is None else max(max_abs, chunk_max)
    stats["nan_count"] = nan_count
    stats["inf_count"] = inf_count
    stats["max_abs_finite"] = max_abs
    return stats


def _first_nonfinite_token(
    logits: torch.Tensor, total_lengths: list[int] | None, *, chunk_rows: int = 4096
) -> dict[str, Any]:
    detached = _to_local_detached(logits)
    token_index = None
    if detached.ndim >= 2:
        rows = detached.reshape(-1, detached.shape[-1])
        for start in range(0, rows.shape[0], chunk_rows):
            chunk = rows[start : start + chunk_rows]
            bad = (~torch.isfinite(chunk)).any(dim=-1)
            if bool(bad.any()):
                token_index = start + int(bad.nonzero(as_tuple=False)[0].item())
                break
    else:
        bad = (~torch.isfinite(detached)).reshape(-1)
        if bool(bad.any()):
            token_index = int(bad.nonzero(as_tuple=False)[0].item())
    if token_index is None:
        return {"first_nonfinite_token": None, "first_nonfinite_doc": None, "offset_in_doc": None}
    doc_index = None
    offset = None
    if total_lengths:
        cursor = 0
        for idx, length in enumerate(total_lengths):
            if token_index < cursor + length:
                doc_index = idx
                offset = token_index - cursor
                break
            cursor += length
    return {
        "first_nonfinite_token": token_index,
        "first_nonfinite_doc": doc_index,
        "offset_in_doc": offset,
    }


def _module_params_finiteness(module: torch.nn.Module) -> dict[str, Any]:
    checked = 0
    nonfinite = []
    for name, param in module.named_parameters(recurse=False):
        checked += 1
        local = param.to_local() if hasattr(param, "to_local") else param
        if not _is_finite_zero_alloc(local):
            nonfinite.append(name)
    return {
        "params_checked": checked,
        "params_finite": not nonfinite,
        "nonfinite_params": nonfinite[:16],
    }


def _list_finite(values: Any) -> bool | None:
    if values is None:
        return None
    if isinstance(values, torch.Tensor):
        return _is_finite_zero_alloc(values)
    if isinstance(values, (list, tuple)):
        return all(_is_finite_zero_alloc(torch.as_tensor(item)) for item in values)
    return None


def _normalize_int_list(value: Any) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return [int(x) for x in value.detach().cpu().reshape(-1).tolist()]
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            if isinstance(item, torch.Tensor):
                result.extend(int(x) for x in item.detach().cpu().reshape(-1).tolist())
            else:
                result.append(int(item))
        return result
    return [int(value)]


def _gpu_uuid() -> str | None:
    if not torch.cuda.is_available():
        return None
    try:
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        return str(props.uuid) if getattr(props, "uuid", None) is not None else None
    except Exception:
        return None


def _cpu_clone(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, list):
        return [_cpu_clone(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_clone(item) for item in value)
    if isinstance(value, dict):
        return {k: _cpu_clone(v) for k, v in value.items()}
    return value


def _masked_finiteness(values: Any, masks: Any) -> dict[str, bool | None]:
    if values is None or masks is None:
        return {"active_finite": None, "excluded_finite": None}
    if not isinstance(values, (list, tuple)) or not isinstance(masks, (list, tuple)) or len(values) != len(masks):
        return {"active_finite": None, "excluded_finite": None}
    active_ok = True
    excluded_ok = True
    saw_excluded = False
    for val, mask in zip(values, masks, strict=True):
        vt = torch.as_tensor(val).detach()
        mt = torch.as_tensor(mask, device=vt.device).detach().bool()
        if vt.shape != mt.shape:
            return {"active_finite": None, "excluded_finite": None}
        if bool(mt.any()):
            active_ok = active_ok and _is_finite_zero_alloc(vt[mt])
        if bool((~mt).any()):
            saw_excluded = True
            excluded_ok = excluded_ok and _is_finite_zero_alloc(vt[~mt])
    return {
        "active_finite": active_ok,
        "excluded_finite": excluded_ok if saw_excluded else True,
    }


def _summarize_batch(batch: dict[str, Any]) -> dict[str, Any]:
    total_lengths = _normalize_int_list(batch.get("total_lengths"))
    response_lengths = _normalize_int_list(batch.get("response_lengths"))
    try:
        behavior_versions = sorted(set(data.policy_versions(batch)))
    except Exception:
        behavior_versions = None
    loss_masks = batch.get("loss_masks")
    return {
        "tokens_shape": list(batch["tokens"].shape) if isinstance(batch.get("tokens"), torch.Tensor) else None,
        "doc_lens": _normalize_int_list(batch.get("doc_lens")),
        "max_doc_lens": _normalize_int_list(batch.get("max_doc_lens")),
        "total_lengths": total_lengths,
        "response_lengths": response_lengths,
        "behavior_versions": behavior_versions,
        "rollout_log_probs_finite": _list_finite(batch.get("rollout_log_probs")),
        "rollout_log_probs_by_mask": _masked_finiteness(batch.get("rollout_log_probs"), loss_masks),
        "training_log_probs_by_mask": _masked_finiteness(batch.get("training_log_probs"), loss_masks),
        "advantages_finite": _list_finite(batch.get("advantages")),
        "advantages_by_mask": _masked_finiteness(batch.get("advantages"), loss_masks),
        "loss_masks_finite": _list_finite(loss_masks),
    }


def bisect_forward(model: torch.nn.Module, forward_fn) -> dict[str, Any]:
    """Re-run one microbatch under ``torch.no_grad()`` and record the first non-finite module.

    Hooks perform only zero-allocation finiteness checks and contain any
    diagnostic exception so a failing rank never aborts mid-forward before
    later EP or FSDP collectives execute across peers.
    """
    capture: dict[str, Any] = {"first_nonfinite": None, "hook_errors": []}
    handles = []

    def make_hook(module_name: str):
        def hook(mod: torch.nn.Module, inputs: tuple[Any, ...], output: Any):
            if capture["first_nonfinite"] is not None:
                return
            try:
                out_tensors = list(_iter_tensors(output))
                bad_output = next((t for t in out_tensors if not _is_finite_zero_alloc(t)), None)
                if bad_output is None:
                    return
                in_tensors = list(_iter_tensors(inputs))
                inputs_finite = all(_is_finite_zero_alloc(t) for t in in_tensors)
                capture["first_nonfinite"] = {
                    "module": module_name or "<root>",
                    "class": type(mod).__name__,
                    "inputs_finite": inputs_finite,
                    **_module_params_finiteness(mod),
                    "output_shape": list(bad_output.detach().shape),
                    "output_dtype": str(bad_output.detach().dtype),
                }
            except Exception as exc:
                if len(capture["hook_errors"]) < 8:
                    capture["hook_errors"].append(f"{module_name or '<root>'}: {type(exc).__name__}: {exc}")

        return hook

    for name, submodule in model.named_modules():
        handles.append(submodule.register_forward_hook(make_hook(name)))
    try:
        with torch.no_grad():
            replay_logits = forward_fn()
        replay_finite = _is_finite_zero_alloc(replay_logits)
        return {
            "replay_error": None,
            "replay_logits_finite": replay_finite,
            "replay_logits_stats": None if replay_finite else _tensor_stats(replay_logits),
            "first_nonfinite_module": capture["first_nonfinite"],
            "hook_errors": capture["hook_errors"],
        }
    except Exception as exc:
        return {
            "replay_error": f"{type(exc).__name__}: {exc}",
            "replay_logits_finite": None,
            "replay_logits_stats": None,
            "first_nonfinite_module": capture["first_nonfinite"],
            "hook_errors": capture["hook_errors"],
        }
    finally:
        for handle in handles:
            handle.remove()


def _persist_dump(
    save_dir: str | None,
    step: int,
    rank: int,
    microbatch_index: int,
    report: dict[str, Any],
    batch: dict[str, Any],
) -> dict[str, str | None]:
    if not save_dir:
        return {"report_path": None, "batch_path": None}
    dump_dir = Path(save_dir) / "nonfinite-dumps"
    stem = f"step-{step:06d}-rank-{rank:02d}-mb-{microbatch_index:02d}"
    report_path = dump_dir / f"{stem}.json"
    batch_path = dump_dir / f"{stem}.pt"
    saved_report = None
    saved_batch = None
    if os.environ.get(DUMP_BATCH_ENV) == "1":
        try:
            dump_dir.mkdir(parents=True, exist_ok=True)
            bundle_keys = (
                "tokens",
                "doc_lens",
                "max_doc_lens",
                "total_lengths",
                "response_lengths",
                "loss_masks",
                "advantages",
                "rollout_log_probs",
                "rollout_routed_experts",
                "train_metadata",
            )
            bundle = {key: _cpu_clone(batch[key]) for key in bundle_keys if key in batch}
            torch.save(bundle, batch_path)
            saved_batch = str(batch_path)
        except Exception as exc:
            logger.warning("Failed to save non-finite microbatch bundle %s: %s", batch_path, exc)
    try:
        dump_dir.mkdir(parents=True, exist_ok=True)
        payload = {**report, "report_path": str(report_path), "batch_dump_path": saved_batch}
        report_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
        saved_report = str(report_path)
    except Exception as exc:
        logger.warning("Failed to save non-finite diagnostic JSON %s: %s", report_path, exc)
    return {"report_path": saved_report, "batch_path": saved_batch}


def _format_concise_error(rank: int, reason: str, report: dict[str, Any], report_path: str | None) -> str:
    parts = [f"rank {rank}: ValueError: {reason}"]
    logits_stats = report.get("logits_stats") or {}
    if not logits_stats.get("finite", True):
        token_info = report.get("logits_location") or {}
        parts.append(
            f"logits(nan={logits_stats.get('nan_count')}, inf={logits_stats.get('inf_count')}, first_token={token_info.get('first_nonfinite_token')}, doc={token_info.get('first_nonfinite_doc')}+{token_info.get('offset_in_doc')})"
        )
    replay = report.get("replay_bisection") or {}
    if replay.get("replay_logits_finite") is True:
        parts.append("replay_logits_finite=True")
    elif replay.get("first_nonfinite_module"):
        mod = replay["first_nonfinite_module"]
        parts.append(
            f"first_module={mod['module']} [{mod['class']}] (inputs_finite={mod['inputs_finite']}, params_finite={mod['params_finite']})"
        )
    elif replay.get("replay_error"):
        parts.append(f"replay_error={replay['replay_error']}")
    if report_path:
        parts.append(f"dump={report_path}")
    return " | ".join(parts)


def _all_gather_objects(value: Any) -> list[Any]:
    if not (dist.is_available() and dist.is_initialized()):
        return [value]
    results = [None] * dist.get_world_size()
    dist.all_gather_object(results, value, group=distributed_utils.get_gloo_group())
    return results


def check_microbatch_and_diagnose(
    *,
    args: Any,
    model: torch.nn.Module,
    forward_fn,
    batch: dict[str, Any],
    logits: torch.Tensor,
    loss: torch.Tensor | None,
    step: int,
    rollout_id: int,
    microbatch_index: int,
    num_microbatches: int,
    logits_finite: bool | None = None,
) -> None:
    """Validate logits and policy loss across ranks; run EP-safe forensics only on failure."""
    if logits_finite is None:
        logits_finite = _is_finite_zero_alloc(logits)
    loss_finite = True if loss is None else _is_finite_zero_alloc(loss)
    local_reason = None
    if not logits_finite:
        local_reason = "Non-finite forward logits"
    elif not loss_finite:
        local_reason = "Non-finite policy loss"

    reasons = _all_gather_objects(local_reason)
    if not any(reasons):
        return

    rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else 0
    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

    # Every rank must participate in the 1-pack no_grad replay so EP/FSDP
    # collectives stay symmetric. Only failing ranks attach module hooks.
    replay_result: dict[str, Any] | None = None
    if local_reason is not None:
        replay_result = bisect_forward(model, forward_fn)
    else:
        try:
            with torch.no_grad():
                forward_fn()
        except Exception as exc:
            logger.warning("Non-failing rank %d diagnostic replay raised: %s", rank, exc)

    local_error: str | None = None
    if local_reason is not None:
        # Keep report construction best-effort so every rank always reaches the
        # final agreement gather even if an unexpected batch shape or I/O error occurs.
        try:
            batch_summary = _summarize_batch(batch)
            logits_stats = _tensor_stats(logits)
            logits_location = _first_nonfinite_token(logits, batch_summary.get("total_lengths"))
            report = {
                "schema_version": 1,
                "event": "non_finite_forward" if not logits_finite else "non_finite_loss",
                "reason": local_reason,
                "rank": rank,
                "world_size": world_size,
                "hostname": socket.gethostname(),
                "gpu_uuid": _gpu_uuid(),
                "step": step,
                "rollout_id": rollout_id,
                "microbatch_index": microbatch_index,
                "num_microbatches": num_microbatches,
                "logits_stats": logits_stats,
                "logits_location": logits_location,
                "loss_value": None if loss is None else repr(float(loss.detach().item())),
                "batch": batch_summary,
                "replay_bisection": replay_result,
            }
            paths = _persist_dump(getattr(args, "save", None), step, rank, microbatch_index, report, batch)
            report["report_path"] = paths["report_path"]
            report["batch_dump_path"] = paths["batch_path"]
            logger.error("Core non-finite diagnostic: %s", json.dumps(report, sort_keys=True))
            local_error = _format_concise_error(rank, local_reason, report, paths["report_path"])
        except Exception as exc:
            logger.exception("Core non-finite diagnostic reporting failed on rank %d", rank)
            local_error = f"rank {rank}: ValueError: {local_reason} | diagnostic_error={type(exc).__name__}: {exc}"

    errors = _all_gather_objects(local_error)
    raise RuntimeError("Core RL validation failed: " + "; ".join(err for err in errors if err))
