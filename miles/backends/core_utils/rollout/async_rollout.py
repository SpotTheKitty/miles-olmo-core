# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lifecycle-safe adapter for MILES' fully asynchronous rollout producer."""

import asyncio
import time
from contextlib import suppress
from typing import Any, cast

import httpx

from miles.backends.core_utils import async_capacity, infra_timeouts
from miles.backends.core_utils.rollout import observation_io, pipeline_observer, rollout_errors
from miles.backends.core_utils.rollout.errors import FINITE_POOL_PROVIDERS, GenerationInterrupted, PromptPoolExhausted
from miles.rollout.fully_async_rollout import FullyAsyncRolloutFn, _buffered_group_count
from miles.rollout.inference_rollout.inference_rollout_train import get_worker_urls
from miles.rollout.submission_scheduler import make_submission_scheduler
from miles.utils import logger_utils
from miles.utils.http_utils import post

logger = logger_utils.setup_logger(__name__)

_QUIESCE_LOG_INTERVAL_SECONDS = 30.0
# A producer join that outlives the health-check budget gets one retry after the
# engines abort their in-flight requests, which is what releases a generation
# task still waiting on a response.
_PUBLICATION_JOIN_RETRY_SECONDS = 180.0


class ManagedFullyAsyncRolloutFn(FullyAsyncRolloutFn):
    """Track, quiesce, and close all background generation tasks.

    MILES' producer intentionally outlives individual rollout calls, but the
    pinned implementation has no disposal protocol and keeps its active child
    tasks in a local variable. This adapter makes ownership explicit so the
    rollout manager can wait for terminal request outcomes before Ray teardown.
    """

    # Core buffers extend the native plugin interface with publication controls.
    _output: Any

    def __init__(self, input: Any) -> None:
        """Construct the MILES producer and its lifecycle signals."""
        super().__init__(input)
        capacity = async_capacity.report(
            vars(self.args), getattr(getattr(self.args, "olmo_core", None), "max_policy_lag", None)
        )
        logger.info("Async pipeline capacity: %s", capacity)
        for warning in capacity["warnings"]:
            logger.warning("Async capacity: %s", warning)
        self._pool_exposure = (
            getattr(getattr(self.args, "olmo_core", None), "prompt_provider", None) in FINITE_POOL_PROVIDERS
        )
        self._active_tasks: set[asyncio.Task[Any]] = set()
        self._producer_idle = asyncio.Event()
        self._producer_idle.set()
        self._stop_requested = asyncio.Event()
        self._stopping = False
        self._shutdown_complete = False
        self._producing_groups: dict[int, Any] = {}
        # Group tasks keyed for failure bookkeeping; a transport failure on one
        # request discards its whole group and requeues the pristine prompts.
        self._task_groups: dict[asyncio.Task[Any], int] = {}
        self._errors = rollout_errors.from_args(self.args)
        self._retry_after = 0.0
        self._ready_completion_counts: dict[int, dict[str, int]] = {}
        self._shutdown_unqueued_counts = dict(groups=0, samples=0, response_tokens=0)
        self._completed_put_wait_seconds = 0.0
        self._completed_put_started = None
        self._draining_groups: list[Any] | None = None
        self._reserved_groups: list[Any] | None = None
        self._reserved_queue_wait_seconds = 0.0
        self._reservation_task: asyncio.Task[Any] | None = None
        self._interrupted_groups: list[int] = []
        self._publication_paused = False
        self._drain_yield_at = 0.0
        if getattr(self.args, "async_unused_samples_handler", None) == "drop":
            # Unused work is terminal under drop, unlike groups acknowledged
            # after draining a training batch. Feedback providers need that distinction.
            discard = getattr(self.data_source, "discard_groups", self.data_source.acknowledge_groups)
            self._handle_unused = lambda group: discard([group])

    async def dispose(self):
        try:
            await super().dispose()
        finally:
            await observation_io.close(self)

    def _interrupted(self) -> bool:
        return bool(
            getattr(self.args, "_olmo_rollout_generation_interrupted", False)
            or getattr(self.args, "_olmo_rollout_pool_exhausted", False)
        )

    async def __call__(self, input: Any) -> Any:
        """Commit prompt consumption only after a complete training batch drains."""
        if input.evaluation:
            return await super().__call__(input)

        if self._publication_paused or self._interrupted():
            raise GenerationInterrupted("async producer requires recovery and current-weight publication")
        if self._worker is None and self._output is not None:
            self._worker = asyncio.create_task(self._worker_loop())
        reserved = self._reserved_groups is not None
        if self._draining_groups is not None or (reserved and asyncio.current_task() is not self._reservation_task):
            raise RuntimeError("Only one async batch may drain or remain reserved")
        self._draining_groups = []
        try:
            result = await super().__call__(input)
            # A partial dequeue is not consumed training data. Commit the entire
            # batch only after the upstream drain and filtering complete.
            if reserved:
                self._reserved_queue_wait_seconds = float(
                    (result.metrics or {}).get("rollout/fully_async/completed_queue/consumer_wait_seconds", 0.0)
                )
            else:
                self.data_source.acknowledge_groups(self._draining_groups)
            result.metrics.update(self._errors.metrics())
            return result
        except BaseException:
            if not reserved:
                self._interrupted_groups.extend(g[0].group_index for g in self._draining_groups)
            if (reset_wait := getattr(self._output, "reset_consumer_wait", None)) is not None:
                reset_wait()
            raise
        finally:
            self._draining_groups = None

    async def reserve(self, input):
        """Drain at the future consuming version without committing prompt use."""
        if self._reserved_groups is not None or self._draining_groups is not None:
            raise RuntimeError("An async batch is already draining or reserved")
        if self._output is None:
            raise RuntimeError("Prepared batches require an initialized async buffer")
        self._reserved_groups = []
        self._reserved_queue_wait_seconds = 0.0
        task = asyncio.create_task(self(input))
        self._reservation_task = task
        try:
            # Only release_reservation cancels the owned drain. Cancelling the
            # cross-thread wrapper cannot interrupt its cleanup a second time.
            return await asyncio.shield(task)
        finally:
            # A completed task retains its large sample result. Keep only the
            # pristine prompt reservation once the executor owns that result.
            if task.done() and self._reservation_task is task:
                self._reservation_task = None

    async def release_reservation(
        self,
        *,
        consume,
        trainer_wait_seconds=None,
        ready_before_consumer_seconds=0.0,
    ):
        """Transfer reserved prompts to the consumer, or regenerate unused work.

        Consumption leaves the checkpoint ledger pending. The executor commits
        it synchronously with its final handoff, after this cross-loop await.
        """
        if self._reserved_groups is None:
            if consume:
                raise RuntimeError("No prepared batch reservation to consume")
            return
        task = self._reservation_task
        if task is not None and not task.done():
            if consume:
                raise RuntimeError("Cannot consume a batch still being prepared")
            # reserve shields this task from its caller; cleanup owns the
            # cancellation, including on Python 3.10 (no Task.cancelling API).
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        groups = self._reserved_groups
        queue_wait_seconds = float(getattr(self, "_reserved_queue_wait_seconds", 0.0))
        self._reserved_queue_wait_seconds = 0.0
        if not consume:
            if groups:
                self.data_source.requeue_pending_groups([g[0].group_index for g in groups])
            if (reset_wait := getattr(self._output, "reset_consumer_wait", None)) is not None:
                reset_wait()
        if consume and trainer_wait_seconds is not None and (pacer := getattr(self, "_jit_pacer", None)) is not None:
            self._jit_cold_start_pending = False
            pacer.observe_step(
                trainer_wait_seconds=trainer_wait_seconds,
                queue_groups_after_drain=_buffered_group_count(self._output),
                ready_before_consumer_seconds=ready_before_consumer_seconds,
                queue_wait_seconds=queue_wait_seconds,
                now=time.monotonic(),
            )
        self._reserved_groups = None
        self._reservation_task = None
        await self._output.release_prepared_capacity(len(groups))
        return groups

    async def _next_group(self, current_version: int | None, trainer_model_id: str | None = None) -> Any:
        if trainer_model_id is not None:
            raise ValueError("Core rollout does not support multi-policy training")
        # Ready work must not queue a task behind unrelated payload callbacks for
        # every prompt. Bound the uninterrupted drain to 8 ms for producer fairness.
        if (get_ready := getattr(self._output, "get_ready", None)) is not None:
            if time.monotonic() >= getattr(self, "_drain_yield_at", 0.0):
                await asyncio.sleep(0)
                self._drain_yield_at = time.monotonic() + 0.008
            if self._worker.done():
                self._worker.result()
                raise RuntimeError("fully-async worker exited unexpectedly")
            entry = await get_ready(current_version=current_version)
            if entry is not None:
                self._record_dequeued(entry)
                return entry
        # Own both outcomes: if the worker fails just as a dequeue succeeds,
        # that prompt must remain part of the interrupted batch's retry ledger.
        recorded = False

        async def dequeue() -> Any:
            nonlocal recorded
            entry = await self._output.get(current_version=current_version)
            if self._reserved_groups is not None:
                # Transfer prepared-batch ownership synchronously on the dequeue turn
                # before any producer wakeup can observe a freed buffer slot.
                self._record_dequeued(entry)
                recorded = True
            return entry

        queue_get = asyncio.create_task(dequeue())
        try:
            while True:
                done, _ = await asyncio.wait(
                    {queue_get, cast(asyncio.Task, self._worker)},
                    timeout=0.5 if getattr(self, "_pool_exposure", False) else 30,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if self._worker in done:
                    self._worker.result()
                    raise RuntimeError("fully-async worker exited unexpectedly")
                if queue_get in done:
                    entry = queue_get.result()
                    if not recorded:
                        recorded = True
                        self._record_dequeued(entry)
                    return entry
                if (
                    getattr(self.data_source, "pool_exhausted", lambda: False)()
                    and not self._active_tasks
                    and not self._ready_completion_counts
                ):
                    raise PromptPoolExhausted("All named prompt pools exhausted")
                if not getattr(self, "_pool_exposure", False):
                    logger.warning("No completed async rollout groups for 30 seconds")
        finally:
            if not queue_get.done():
                queue_get.cancel()
            await asyncio.gather(queue_get, return_exceptions=True)
            if not recorded and not queue_get.cancelled() and queue_get.exception() is None:
                if self._reserved_groups is not None:
                    self._record_dequeued(queue_get.result())
                else:
                    self._interrupted_groups.append(queue_get.result().prompt_group[0].group_index)

    def _record_dequeued(self, entry):
        if self._reserved_groups is not None:
            try:
                self._output.retain_prepared_capacity()
            except RuntimeError:
                # The dequeue already happened. Preserve prompt recovery even
                # when the capacity invariant fails, without crediting a slot.
                self.data_source.requeue_pending_groups([entry.prompt_group[0].group_index])
                raise
            self._reserved_groups.append(entry.prompt_group)
        if self._draining_groups is None:
            self.data_source.acknowledge_groups([entry.prompt_group])
        else:
            self._draining_groups.append(entry.prompt_group)

    def _retained_group_count(self, producer_owned: int | None = None) -> int:
        reserved_groups = getattr(self, "_reserved_groups", None) or ()
        if producer_owned is None:
            producing = getattr(self, "_producing_groups", {})
            reserved_ids = {g[0].group_index for g in reserved_groups if g and hasattr(g[0], "group_index")}
            owned = len(producing) - sum(1 for group_index in producing if group_index in reserved_ids)
        else:
            owned = producer_owned
        return owned + _buffered_group_count(getattr(self, "_output", None)) + len(reserved_groups)

    def _submit_managed_group(self) -> asyncio.Task:
        [group] = self.data_source.get_samples(1)
        self._producing_groups[cast(int, group[0].group_index)] = group
        self._scheduler.on_submit([group])
        task = asyncio.create_task(self._generate_group(group))
        self._task_groups[task] = cast(int, group[0].group_index)
        return task

    def _requeue_generation_failure(self, group_index: int | None, error: BaseException) -> bool:
        """Retry pristine groups on known serving failures, never partial responses."""
        category = rollout_errors.recovery_category(error)
        if category is None or group_index is None:
            return False
        self._producing_groups.pop(group_index, None)
        self.data_source.requeue_pending_groups([group_index])
        self._errors.record(failures=[category])
        # Count and retain the final failed group before a retry-limit stop.
        # It remains pristine in the pending ledger; no partial output trains.
        retry = self._errors.check_group_retry(group_index, error)
        # Pause new submissions briefly; already-active groups continue. In
        # particular, do not spin on queue-full or no-healthy-worker responses.
        self._retry_after = time.monotonic() + rollout_errors.RETRY_DELAY_SECONDS
        logger.warning(
            "Async group %s generation failed: category=%s detail=%s; pristine prompts requeued for regeneration (isolated_group_retry=%d/%d requeued_groups=%d)",
            group_index,
            category,
            rollout_errors.failure_description(error),
            retry,
            self._errors.max_group_retries,
            self._errors.failures.total(),
        )
        return True

    async def _abort_engine_requests(self, timeout: float) -> None:
        """Ask every engine to abort its in-flight requests; unreachable engines are logged."""
        urls = await infra_timeouts.wait_for(
            get_worker_urls(self.args), timeout, operation="discover engines to abort"
        )

        async def abort(url):
            try:
                await infra_timeouts.wait_for(
                    post(f"{url}/abort_request", {"abort_all": True}, max_retries=1),
                    timeout,
                    operation=f"abort engine requests {url}",
                )
            except (httpx.HTTPError, TimeoutError):
                logger.warning("Async publication abort could not reach worker=%s", url)

        await asyncio.gather(*(abort(url) for url in urls))

    async def _join_worker(self, timeout: float) -> list[Any]:
        assert self._worker is not None
        self._worker.cancel()
        return list(
            await infra_timeouts.wait_for(
                asyncio.gather(self._worker, return_exceptions=True), timeout, operation="join rollout producer"
            )
        )

    async def prepare_publication(self) -> list[int]:
        """Cancel/join unfinished groups; keep completed buffered groups intact."""
        self._publication_paused = True
        self._producer_resumed.clear()
        self.state.aborted = True
        timeout = self.args.rollout_health_check_timeout
        aborted_engines = False
        if self._worker is not None:
            started = time.monotonic()
            try:
                results = await self._join_worker(timeout)
            except TimeoutError:
                logger.warning(
                    "Async producer join exceeded %.0fs with %d active group(s); aborting engine requests and retrying",
                    timeout,
                    len(self._active_tasks),
                )
                await self._abort_engine_requests(timeout)
                aborted_engines = True
                results = await self._join_worker(_PUBLICATION_JOIN_RETRY_SECONDS)
            logger.info("Async producer joined for publication in %.2fs", time.monotonic() - started)

            for result in results:
                if isinstance(result, BaseException) and not isinstance(
                    result, (asyncio.CancelledError, GenerationInterrupted)
                ):
                    raise result
            self._worker = None
        identities = list(dict.fromkeys([*self._producing_groups, *self._interrupted_groups]))
        if identities:
            if not aborted_engines:
                await self._abort_engine_requests(timeout)
            self.data_source.requeue_pending_groups(identities)
        self._producing_groups.clear()
        self._interrupted_groups.clear()
        if (pacer := getattr(self, "_jit_pacer", None)) is not None:
            pacer.on_pause()

        self._scheduler = make_submission_scheduler(self.args, default="sample")
        self.state.reset()
        return identities

    async def finish_publication(self) -> None:
        """Resume the producer after recovered engines receive current weights."""
        if self._interrupted():
            raise RuntimeError("cannot resume async generation before engine recovery")
        self._publication_paused = False
        self._producer_resumed.set()
        if self._output is not None and self._worker is None and not self._stopping:
            self._worker = asyncio.create_task(self._worker_loop())

    async def _put_or_stop(self, item: Any) -> bool:
        """Put one completion unless final shutdown makes the buffer unreachable."""
        self._completed_put_started = time.monotonic()
        put_task = asyncio.create_task(self._output.put(item))
        stop_waiter = asyncio.create_task(self._stop_requested.wait())
        try:
            while True:
                self._errors.check()
                if self._interrupted():
                    raise GenerationInterrupted("engine retired while async output buffer was full")
                done, _ = await asyncio.wait({put_task, stop_waiter}, timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
                if done:
                    break
            if put_task in done:
                put_task.result()
                return True
            put_task.cancel()
            # Observe child cancellation without catching cancellation directed
            # at this producer task while the child is retiring.
            await asyncio.wait({put_task})
            if not put_task.cancelled():
                put_task.result()
            return False
        finally:
            self._completed_put_wait_seconds += time.monotonic() - self._completed_put_started
            self._completed_put_started = None
            if not put_task.done():
                put_task.cancel()
            stop_waiter.cancel()
            # return_exceptions absorbs child cancellation, while cancellation
            # of the caller still propagates after both children are joined.
            await asyncio.gather(put_task, stop_waiter, return_exceptions=True)
            if not put_task.cancelled() and put_task.exception() is None:
                if put_task.result() is False:
                    self.data_source.acknowledge_groups([item.prompt_group])
                self._producing_groups.pop(item.prompt_group[0].group_index, None)

    async def _refill(self, active):
        """Bound a refill wave and let delivery/publication callbacks run."""
        for submitted in range(self._max_in_flight_groups()):
            if (
                not self._producer_resumed.is_set()
                or self._stopping
                or self._interrupted()
                or time.monotonic() < self._retry_after
                or not self._has_retained_capacity()
                or not self._scheduler.has_capacity(
                    pending_groups=len(active), group_budget=self._max_in_flight_groups()
                )
            ):
                break
            try:
                active.add(self._submit_managed_group())
            except StopIteration:
                if not getattr(self, "_pool_exposure", False):
                    raise
                # Finite providers may need completions to update eligibility.
                break
            if (submitted + 1) % 4 == 0:
                await asyncio.sleep(0)

    async def _worker_loop(self) -> None:
        """Generate continuously while retaining ownership of every child task."""
        observers = [
            asyncio.create_task(rollout_errors.observe(self)),
            asyncio.create_task(pipeline_observer.observe(self)),
            asyncio.create_task(pipeline_observer.observe_engines(self, get_worker_urls)),
        ]
        active: set[asyncio.Task[Any]] = set()
        self._active_tasks = active
        self._producer_idle.clear()
        fatal = None
        try:
            while True:
                self._errors.check()
                if self._interrupted():
                    raise GenerationInterrupted("rollout engine retired during async production")
                if self._producer_resumed.is_set() and not self._stopping and time.monotonic() >= self._retry_after:
                    await self._refill(active)
                    self._active_tasks = active

                if not active:
                    self._producer_idle.set()
                    if self._stopping:
                        return
                    if self._producer_resumed.is_set():
                        if not self._has_retained_capacity():
                            await self._wait_for_retained_capacity(set())
                        else:
                            await asyncio.sleep(0.5)
                    else:
                        await self._producer_resumed.wait()
                    self._producer_idle.clear()
                    continue

                # Under a busy uvloop, the timeout can fire before the scheduled
                # waiter observes even already-completed tasks. Never put ready
                # groups behind that wait: repeated timeouts can starve training.
                done = {task for task in active if task.done()}
                if done:
                    active -= done
                elif self._stopping:
                    done, active = await asyncio.wait(active, timeout=0.5, return_when=asyncio.FIRST_COMPLETED)
                    if not done:
                        self._active_tasks = active
                        continue
                elif not self._has_retained_capacity():
                    done, active = await self._wait_for_retained_capacity(active)
                    if not done:
                        self._active_tasks = active
                        continue
                else:
                    try:
                        done, active = await asyncio.wait_for(self._scheduler.wait_for_progress(active), timeout=0.5)
                    except TimeoutError:
                        continue
                self._active_tasks = active
                completions = []
                # Observe successes before checking failed retries, regardless
                # of iteration order within this batch of completed tasks.
                self._errors.record(successes=sum(not task.cancelled() and task.exception() is None for task in done))
                for task in done:
                    group_index = self._task_groups.pop(task, None)
                    error = None if task.cancelled() else task.exception()
                    if error is not None and self._requeue_generation_failure(group_index, error):
                        continue
                    if error is None and not task.cancelled():
                        self._errors.group_succeeded(cast(int, group_index))
                    completions.append(
                        self._collect_group_result(task, self._producing_groups[cast(int, group_index)])
                        if task.cancelled()
                        else task.result()
                    )
                self._errors.check()
                self._ready_completion_counts.update(
                    (id(completion), pipeline_observer.completion_counts([completion])) for completion in completions
                )
                for completion in completions:
                    accepted = await self._put_or_stop(completion) if not self._stopping else False
                    counts = self._ready_completion_counts.pop(id(completion))
                    if not accepted:
                        for key, value in counts.items():
                            self._shutdown_unqueued_counts[key] += value
        except GenerationInterrupted:
            raise
        except Exception as error:
            fatal = rollout_errors.failure_description(error)
            raise
        finally:
            for observer in observers:
                observer.cancel()
            await asyncio.gather(*observers, return_exceptions=True)
            self._errors.report(self.args, fatal=fatal)
            unfinished = [task for task in active if not task.done()]
            if unfinished:
                (logger.info if self._publication_paused or self._stopping else logger.warning)(
                    "Joining %d unfinished async generation task(s): publication_paused=%s stopping=%s",
                    len(unfinished),
                    self._publication_paused,
                    self._stopping,
                )
                for task in unfinished:
                    task.cancel()
            await asyncio.gather(*active, return_exceptions=True)
            self._task_groups.clear()
            self._active_tasks = set()
            self._producer_idle.set()

    async def _wait_until_idle(self) -> None:
        """Wait for terminal child outcomes, periodically reporting useful state."""
        assert self._worker is not None
        while not self._producer_idle.is_set():
            idle_waiter = asyncio.create_task(self._producer_idle.wait())
            try:
                done, _ = await asyncio.wait(
                    {idle_waiter, self._worker},
                    timeout=_QUIESCE_LOG_INTERVAL_SECONDS,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if self._worker in done:
                    self._worker.result()
                    if not self._producer_idle.is_set():
                        raise RuntimeError("fully-async producer exited before reaching an idle state")
                if not done:
                    logger.warning(
                        "Waiting for fully-async producer shutdown: active_groups=%d worker_done=%s",
                        len(self._active_tasks),
                        self._worker.done(),
                    )
            finally:
                idle_waiter.cancel()
                with suppress(asyncio.CancelledError):
                    await idle_waiter

    async def shutdown(self) -> None:
        """Stop submissions, drain active requests, and join the producer task."""
        if self._shutdown_complete:
            return
        if self._worker is None:
            self._shutdown_complete = True
            logger.info("Fully-async producer shutdown skipped: worker was never started")
            return

        logger.info("Stopping fully-async producer: active_groups=%d", len(self._active_tasks))
        self._stopping = True
        self._stop_requested.set()
        self._producer_resumed.clear()
        await pipeline_observer.write_lifecycle(self, "shutdown_start")
        await self._wait_until_idle()
        if not self._worker.done():
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
        else:
            self._worker.result()
        self._shutdown_complete = True
        await pipeline_observer.write_lifecycle(self, "shutdown_complete")
        logger.info("Fully-async producer shutdown complete: active_groups=0")

    async def _call_eval(self, input: Any) -> Any:
        """Run MILES eval and stop permanently after the scheduled final eval."""
        output = await super()._call_eval(input)
        num_rollout = getattr(self.args, "num_rollout", None)
        if num_rollout is not None and input.rollout_id >= int(num_rollout) - 1:
            logger.info("Final evaluation completed; leaving fully-async producer stopped")
            await self.shutdown()
        return output
