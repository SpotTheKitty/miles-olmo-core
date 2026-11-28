"""One owned, future-version batch prepared while the current update trains."""

import asyncio
import time
from contextlib import suppress

from miles.rollout.fully_async_rollout import preceding_rollout_exported_snapshot
from miles.utils import async_utils, logger_utils
from miles.utils.data import remove_rollout_data_refs
from miles.utils.metric_utils import compute_rollout_step
from miles.utils.tracking_utils import tracking

logger = logger_utils.setup_logger(__name__)


def enabled(args):
    """Only the single-update, disaggregated refresh schedule predicts v + 1."""
    return disabled_reason(args) is None


def disabled_reason(args):
    """Return the first failed gate, in evaluation order, or None if eligible."""
    core = getattr(args, "olmo_core", None)
    if not getattr(core, "prepared_batch_overlap", False):
        return "core.prepared_batch_overlap is false"
    if getattr(core, "publication_mode", None) != "refresh":
        return "core.publication_mode must be refresh"
    if not args.fully_async:
        return "fully_async must be true"
    if args.offload_rollout:
        return "offload_rollout must be false"
    if getattr(args, "colocate", False):
        return "colocate must be false"
    if args.rollout_batch_size * args.n_samples_per_prompt != args.global_batch_size:
        return "rollout_batch_size * n_samples_per_prompt must equal global_batch_size (one update per collection)"
    if args.update_weights_interval != 1:
        return "update_weights_interval must be 1"
    if not args.async_data_buffer_capacity_factor >= 1:
        return "async_data_buffer_capacity_factor must be at least 1"
    for name in ("debug_train_only", "debug_rollout_only", "debug_skip_weight_update", "load_debug_rollout_data"):
        if getattr(args, name, False):
            return f"{name} must be disabled"
    return None


class PreparedBatch:
    """Executor-loop ownership; producer reservations stay on the producer loop."""

    def __init__(self, executor, rollout_id):
        if not enabled(executor.args):
            raise ValueError("Prepared batches require one-update, disaggregated Core refresh")
        current = executor._weight_versions_of_model_id.get(None)
        if type(current) is not int:
            raise RuntimeError("Prepared batches require a published numeric policy version")
        self.executor = executor
        self.rollout_id = rollout_id
        self.version = current + 1
        self.started = time.monotonic()
        self.finished = None
        self._release = None
        self.task = asyncio.create_task(self._prepare())

    async def _prepare(self):
        try:
            return await self.executor._prepare_rollout(self.rollout_id, weight_version=self.version, reserve=True)
        finally:
            self.finished = time.monotonic()

    async def consume(self, rollout_id):
        if rollout_id != self.rollout_id:
            raise RuntimeError(f"Prepared rollout {self.rollout_id} cannot serve rollout {rollout_id}")
        waited_at = time.monotonic()
        pacer = getattr(self.executor.generate_rollout, "_jit_pacer", None)
        if pacer is not None and pacer.target_batches < pacer.config.max_batches and not self.task.done():
            escape_after = pacer.config.wait_escape_seconds
            _, pending = await asyncio.wait({self.task}, timeout=escape_after)
            if pending:
                elapsed = max(time.monotonic() - waited_at, escape_after)
                await asyncio.wrap_future(
                    async_utils.submit(self.executor.generate_rollout.trigger_jit_escape(elapsed))
                )
        batch = await asyncio.shield(self.task)
        # Publication may have progressed while collection waited for generations.
        actual = self.executor._weight_versions_of_model_id.get(None)
        if actual != self.version:
            raise RuntimeError(f"Prepared batch expected policy {self.version}, published policy is {actual}")
        # Keep the transfer result even if this consumer is cancelled. Prompts
        # remain in the checkpoint ledger until the no-await commit below.
        if pacer is not None:
            consumer_wait = max(0.0, self.finished - waited_at) if self.finished is not None else 0.0
            ready_before = max(0.0, waited_at - self.finished) if self.finished is not None else 0.0
            release_coro = self.executor.generate_rollout.release_reservation(
                consume=True,
                trainer_wait_seconds=consumer_wait,
                ready_before_consumer_seconds=ready_before,
                paused=preceding_rollout_exported_snapshot(self.executor.args, rollout_id),
            )
        else:
            release_coro = self.executor.generate_rollout.release_reservation(consume=True)
        self._release = asyncio.wrap_future(async_utils.submit(release_coro))
        groups = await asyncio.shield(self._release)
        self._log_timings(rollout_id, waited_at)
        # The data source serializes ledger mutations with its cursor lock.
        # No await may separate acknowledgement from executor ownership handoff.
        self.executor.data_source.acknowledge_groups(groups)
        return batch

    def _log_timings(self, rollout_id, waited_at):
        # Lightweight timing metrics remain enabled independently of diagnostic
        # payload writing. Telemetry must never discard an otherwise ready batch.
        try:
            self._write_timings(rollout_id, waited_at)
        except Exception:
            with suppress(Exception):
                logger.warning("Could not record prepared-batch timings for rollout %s", rollout_id, exc_info=True)

    def _write_timings(self, rollout_id, waited_at):
        timings = {
            "preparation_seconds": self.finished - self.started,
            "consumer_wait_seconds": time.monotonic() - waited_at,
            "ready_before_consumer_seconds": max(0.0, waited_at - self.finished),
            "expected_policy_version": self.version,
        }
        pacer = getattr(self.executor.generate_rollout, "_jit_pacer", None)
        pacer_metrics = pacer.metrics() if pacer is not None else {}
        logger.info("Prepared batch timing: rollout_id=%s %s", rollout_id, timings)
        tracking.log(
            self.executor.args,
            {
                "rollout/step": compute_rollout_step(self.executor.args, rollout_id),
                **{f"rollout/prepared_batch/{key}": value for key, value in timings.items()},
                **pacer_metrics,
            },
            step_key="rollout/step",
        )

    async def close(self):
        """Cancel collection, join it on both loops, then recover prompts and refs."""
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)
        try:
            # Cancelling the cross-thread future signals cancellation; this call
            # joins the actual producer task before touching its reservation.
            if self._release is not None:
                groups = await asyncio.shield(self._release)
                self.executor.data_source.requeue_pending_groups([g[0].group_index for g in groups])
            else:
                await asyncio.wrap_future(
                    async_utils.submit(self.executor.generate_rollout.release_reservation(consume=False))
                )
        finally:
            if not self.task.cancelled() and self.task.exception() is None:
                remove_rollout_data_refs(self.executor.args, self.task.result())
