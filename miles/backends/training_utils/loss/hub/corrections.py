from argparse import Namespace
from typing import Any

import torch

from miles.backends.training_utils.data.context_parallel import get_local_response_loss_masks


def _active_token_mask(
    args: Namespace,
    loss_masks: list[torch.Tensor],
    reference: torch.Tensor,
    kwargs: dict[str, Any],
) -> torch.Tensor:
    total_lengths = kwargs.get("total_lengths")
    response_lengths = kwargs.get("response_lengths")
    if total_lengths is not None and response_lengths is not None:
        local_masks = get_local_response_loss_masks(
            total_lengths,
            response_lengths,
            loss_masks,
            getattr(args, "qkv_format", "thd"),
            kwargs.get("max_seq_lens"),
        )
        return torch.cat(local_masks, dim=0).to(device=reference.device).bool()
    return torch.cat(loss_masks, dim=0).to(device=reference.device).bool()


def vanilla_tis_function(
    args: Namespace,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    """Truncated importance sampling: clamp `exp(train - rollout)` to
    `[tis_clip_low, tis_clip]` and multiply into `pg_loss`. `loss_masks` is
    passed through unchanged; metrics report the pre-clamp ratio.
    Excluded tokens (`loss_mask == 0`) are zeroed before multiplying `pg_loss`
    so non-finite log-ratios on masked tokens cannot produce `0 * NaN = NaN`.
    """
    rollout_log_probs = torch.cat(rollout_log_probs, dim=0)
    old_log_probs = torch.cat(train_log_probs, dim=0)
    active_tokens = _active_token_mask(args, loss_masks, pg_loss, kwargs)
    zeros = torch.zeros_like(old_log_probs)
    log_ratio = torch.where(active_tokens, old_log_probs - rollout_log_probs, zeros)
    tis = torch.where(active_tokens, torch.exp(log_ratio), zeros)
    tis_abs = torch.where(active_tokens, (tis - 1).abs(), zeros)
    tis_weights = torch.where(active_tokens, torch.clamp(tis, min=args.tis_clip_low, max=args.tis_clip), zeros)
    tis_clipfrac = torch.where(active_tokens, (tis_weights != tis).float(), zeros)
    metrics = {
        "tis": tis.clone().detach(),
        "tis_clipfrac": tis_clipfrac.clone().detach(),
        "tis_abs": tis_abs.clone().detach(),
    }
    pg_loss = pg_loss * tis_weights
    return pg_loss, loss_masks, metrics


def icepop_function(
    args: Namespace,
    *,
    pg_loss: torch.Tensor,
    train_log_probs: list[torch.Tensor],
    rollout_log_probs: list[torch.Tensor],
    loss_masks: list[torch.Tensor],
    **kwargs: Any,
) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, torch.Tensor]]:
    """IS clip-or-pop: zero out tokens whose `exp(train - rollout)` is outside
    `[tis_clip_low, tis_clip]` and pass the in-range ratio through unweighted.
    Same return shape as `vanilla_tis_function`.
    """
    rollout_log_probs = torch.cat(rollout_log_probs, dim=0)
    old_log_probs = torch.cat(train_log_probs, dim=0)
    active_tokens = _active_token_mask(args, loss_masks, pg_loss, kwargs)
    zeros = torch.zeros_like(old_log_probs)
    log_ratio = torch.where(active_tokens, old_log_probs - rollout_log_probs, zeros)
    ice_ratio = torch.where(active_tokens, torch.exp(log_ratio), zeros)
    ice_abs = torch.where(active_tokens, (ice_ratio - 1).abs(), zeros)
    ice_weight = torch.where(
        active_tokens & (ice_ratio >= args.tis_clip_low) & (ice_ratio <= args.tis_clip),
        ice_ratio,
        zeros,
    )
    ice_clipfrac = torch.where(active_tokens, (ice_weight != ice_ratio).float(), zeros)
    metrics = {
        "tis": ice_ratio.clone().detach(),
        "tis_clipfrac": ice_clipfrac.clone().detach(),
        "tis_abs": ice_abs.clone().detach(),
    }
    pg_loss = pg_loss * ice_weight
    return pg_loss, loss_masks, metrics
