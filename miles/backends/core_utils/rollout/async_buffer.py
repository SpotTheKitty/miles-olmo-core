"""MILES async buffer with homogeneous groups and an optimizer-step lag budget."""

import time
from copy import copy
from dataclasses import is_dataclass, replace

from miles.backends.core_utils.data import policy_versions
from miles.backends.core_utils.publication import policy_refresh
from miles.backends.core_utils.rollout.queue_metrics import QueueMetrics
from miles.ray.rollout.train_data_conversion import excluded_from_reward_baseline
from miles.rollout.filter_hub.base_types import call_dynamic_filter, iter_samples
from miles.rollout.filter_hub.common_filters import apply_aborted_filter, apply_missing_reward_filter
from miles.rollout.fully_async_data_buffer import DefaultDataBuffer
from miles.utils.function_registry import load_function
from miles.utils.types import Sample


def baseline_members(group):
    """The group without rows excluded from its reward baseline (partial-group dummies)."""
    if not isinstance(group, list) or not all(isinstance(sample, Sample) for sample in group):
        return group
    kept = [sample for sample in group if not excluded_from_reward_baseline(sample)]
    return kept if len(kept) != len(group) else group


class MeasuredDataBuffer(DefaultDataBuffer):
    supports_retained_group_accounting = True

    def __init__(self, input):
        if not hasattr(DefaultDataBuffer, "on_dequeue"):
            raise RuntimeError("Completed-queue metrics require the pinned MILES runtime with on_dequeue support")
        super().__init__(input)
        # Run the native filter here so the producer can distinguish an intentional
        # drop from an enqueued group and retire its checkpoint retry ledger entry.
        self._group_filter = self._dynamic_filter
        self._dynamic_filter = None
        self._queue_metrics = QueueMetrics()
        self._consumer_wait_seconds = 0.0
        core = getattr(self._args, "olmo_core", None)
        factory = getattr(self._args, "core_records_factory", None)
        if getattr(core, "records_root", None) and factory is None:
            raise ValueError("records_root requires core_records_factory")
        self._records = load_function(factory)(self._args) if getattr(core, "records_root", None) else None

    # The managed producer consumes False to retire intentionally filtered groups.
    async def put(self, item):  # ty: ignore[invalid-method-override]
        """Return False only for a dynamic-filter drop that the producer must acknowledge."""
        samples = list(iter_samples(item.group))
        # Preserve upstream abort/retry handling before reward filtering.
        if any(sample.status == Sample.Status.ABORTED for sample in samples):
            if self._records is not None:
                self._records.record_group(samples, decision="aborted")
        else:
            # Filters judge the members present: a partial group's placeholders carry no reward evidence.
            group = baseline_members(item.group)
            output = apply_missing_reward_filter(self._args, group)
            if output.keep:
                self._metric_gatherer.on_group_before_dynamic_filter(self._args, group)
                output = call_dynamic_filter(self._group_filter, self._args, group)
            if self._records is not None:
                self._records.record_group(
                    samples, decision="passed" if output.keep else "filtered", reason=output.reason
                )
            if not output.keep:
                self._metric_gatherer.on_dynamic_filter_drop(reason=output.reason)
                return False
        await super().put(item)
        return True

    def _preput_filter(self, input):
        # Missing-reward filtering, unfiltered reward accounting, and dynamic filtering
        # already ran in put() so intentional drops can return False without double-counting.
        output = apply_aborted_filter(self._args, input.group)
        if not output.keep:
            self._metric_aborted_groups += 1
            self._unused_handler_fn(input.prompt_group)
            return False
        return True

    def on_dequeue(self, entry, *, staleness, accepted):
        if self._records is not None:
            self._records.record_disposition(list(iter_samples(entry.group)), accepted=accepted, staleness=staleness)
        self._queue_metrics.record(
            [sample.response_length for sample in iter_samples(entry.group)], age=staleness, accepted=accepted
        )

    async def get(self, current_version=None, **context):
        started = time.monotonic()
        try:
            return await super().get(current_version=current_version, **context)
        finally:
            self._consumer_wait_seconds += time.monotonic() - started

    def reset_consumer_wait(self) -> None:
        """Discard accumulated queue wait after an abandoned or cancelled drain."""
        self._consumer_wait_seconds = 0.0

    def get_metrics(self, trainer_model_id=None):
        waited, self._consumer_wait_seconds = self._consumer_wait_seconds, 0.0
        return {
            **super().get_metrics(),
            **self._queue_metrics.collect(),
            **(self._records.metrics() if self._records is not None else {}),
            "rollout/fully_async/completed_queue/consumer_wait_seconds": waited,
        }


class HomogeneousPolicyDataBuffer:
    supports_retained_group_accounting = True

    def __init__(self, input):
        args = copy(input.args)
        collection = args.rollout_batch_size * args.n_samples_per_prompt
        if collection % args.global_batch_size:
            raise ValueError("Rollout collection must contain complete optimizer batches")
        args.max_weight_staleness -= collection // args.global_batch_size - 1
        if args.max_weight_staleness < 0:
            raise ValueError("Policy lag budget cannot cover the last optimizer step")
        if is_dataclass(input):
            delegate_input = replace(input, args=args)
        else:
            delegate_input = copy(input)
            delegate_input.args = args
        self._delegate = MeasuredDataBuffer(delegate_input)
        self._unused = input.unused_handler_fn
        self._samples = args.n_samples_per_prompt
        self._rejected = self._incomplete = self._mixed = 0

    # The managed producer consumes False to retire intentionally filtered groups.
    async def put(self, item):  # ty: ignore[invalid-method-override]
        incomplete = len(item.group) != self._samples
        try:
            versions = policy_versions(
                {"weight_versions": [sample.weight_versions for sample in iter_samples(item.group)]}
            )
            mixed = len(set(versions)) != 1
        except ValueError:
            # Missing provenance cannot show that one behavior policy produced the group.
            mixed = True
        if not (incomplete or mixed):
            return await self._delegate.put(item)
        # A group can fail both checks, so the reason counters may sum past the total.
        self._rejected += 1
        self._incomplete += incomplete
        self._mixed += mixed
        self._unused(item.prompt_group)

    async def get(self, current_version=None, **context):
        return await self._delegate.get(current_version=current_version, **context)

    async def get_ready(self, current_version=None):
        """Use the same stale-data/disposition checks without waiting for new work."""
        return await self._delegate.get(current_version=current_version, wait=False)

    def retained_group_count(self) -> int:
        return self._delegate.retained_group_count()

    def drain_event(self):
        return self._delegate.drain_event()

    def reset_consumer_wait(self) -> None:
        self._delegate.reset_consumer_wait()

    def get_metrics(self, trainer_model_id=None):
        rejected, incomplete, mixed = self._rejected, self._incomplete, self._mixed
        self._rejected = self._incomplete = self._mixed = 0
        return {
            **self._delegate.get_metrics(),
            "rollout/fully_async/rejected_policy_groups": rejected,
            "rollout/fully_async/rejected_incomplete_groups": incomplete,
            "rollout/fully_async/rejected_mixed_policy_groups": mixed,
        }

    def retain_prepared_capacity(self):
        """A reserved group still occupies its old completed-buffer slot.

        Called immediately after dequeue, on the same producer event loop, with
        no intervening yield. A full batch can reduce capacity to zero until it
        is consumed; this prevents prefetch from adding another batch of depth.
        """
        if self._delegate._capacity <= 0:
            raise RuntimeError("Prepared batch exceeds completed-buffer capacity")
        self._delegate._capacity -= 1

    async def release_prepared_capacity(self, count):
        async with self._delegate._cond:
            self._delegate._capacity += count
            if hasattr(self._delegate, "_drain_event"):
                self._delegate._drain_event.set()
            self._delegate._cond.notify_all()

    async def reserve_drain_capacity(self, additional):
        """Allow only already-owned completions through a quiescent lifecycle barrier."""
        if type(additional) is not int or additional < 0:
            raise ValueError("drain capacity must be nonnegative")
        delegate = self._delegate
        async with delegate._cond:
            original = delegate._capacity
            delegate._capacity = max(original, len(delegate._buffer)) + additional
            delegate._cond.notify_all()
        return original

    async def restore_capacity(self, capacity):
        async with self._delegate._cond:
            self._delegate._capacity = capacity
            self._delegate._cond.notify_all()


class RefreshPolicyDataBuffer(HomogeneousPolicyDataBuffer):
    """Keep complete mixed-policy groups with validated token-level provenance.

    The delegate still uses the oldest behavior version for the lag limit and
    FIFO consumption. A refreshed suffix never conceals an old prefix.
    """

    supports_retained_group_accounting = True

    # The managed producer consumes False to retire intentionally filtered groups.
    async def put(self, item):  # ty: ignore[invalid-method-override]
        samples = list(iter_samples(item.group))
        if len(item.group) != self._samples or len(samples) != self._samples:
            raise ValueError("Policy refresh requires complete single-turn prompt groups")
        if len({sample.group_index for sample in samples}) != 1:
            raise ValueError("Policy refresh cannot combine unrelated prompt groups")
        policy_refresh.validate_batch(
            {
                "metadata": [s.train_metadata for s in samples],
                "response_lengths": [s.response_length for s in samples],
                "weight_versions": [s.weight_versions for s in samples],
                "total_lengths": [len(s.tokens) for s in samples],
            }
        )
        return await self._delegate.put(item)
