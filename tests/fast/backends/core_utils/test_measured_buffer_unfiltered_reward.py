"""Regression tests for unfiltered reward accounting in MeasuredDataBuffer."""

import asyncio
from types import SimpleNamespace

import pytest

from miles.backends.core_utils.rollout import partial_groups
from miles.backends.core_utils.rollout.async_buffer import HomogeneousPolicyDataBuffer, MeasuredDataBuffer
from miles.rollout.fully_async_data_buffer import DataBufferConstructorInput, DataBufferInput
from miles.utils.types import Sample, WeightVersionsPerCall

ZERO_STD_FILTER = "miles.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std"


def _make_args(*, dynamic_filter_path: str | None = ZERO_STD_FILTER, n_samples: int = 2) -> SimpleNamespace:
    return SimpleNamespace(
        rollout_batch_size=4,
        n_samples_per_prompt=n_samples,
        global_batch_size=4 * n_samples,
        max_weight_staleness=2,
        async_data_buffer_capacity_factor=4,
        dynamic_sampling_filter_path=dynamic_filter_path,
        reward_key=None,
    )


def _make_sample(
    group_index: int,
    index: int,
    *,
    reward: float | None,
    status: Sample.Status = Sample.Status.COMPLETED,
    version: int = 0,
) -> Sample:
    return Sample(
        index=index,
        group_index=group_index,
        tokens=[1, 2],
        response_length=1,
        reward=reward,
        weight_versions=[WeightVersionsPerCall.from_dicts([dict(version=str(version), abs_start=1, abs_end=2)])],
        status=status,
    )


def _make_entry(group_index: int, rewards: list[float | None], *, status: Sample.Status = Sample.Status.COMPLETED):
    group = [
        _make_sample(group_index, group_index * 10 + i, reward=reward, status=status)
        for i, reward in enumerate(rewards)
    ]
    return DataBufferInput(prompt_group=group, group=group)


def test_measured_buffer_unfiltered_reward_includes_dynamically_filtered_groups_without_double_counting():
    async def scenario():
        unused = []
        buffer = MeasuredDataBuffer(DataBufferConstructorInput(_make_args(), unused.extend))

        # Kept mixed group: [0.0, 1.0] -> mean 0.5 (2 samples, sum 1.0)
        assert await buffer.put(_make_entry(0, [0.0, 1.0])) is True
        # Dropped all-one group: [1.0, 1.0] -> sum 2.0 (2 samples)
        assert await buffer.put(_make_entry(1, [1.0, 1.0])) is False
        # Dropped all-zero group: [0.0, 0.0] -> sum 0.0 (2 samples)
        assert await buffer.put(_make_entry(2, [0.0, 0.0])) is False
        # Another dropped all-one group: [1.0, 1.0] -> sum 2.0 (2 samples)
        assert await buffer.put(_make_entry(3, [1.0, 1.0])) is False

        assert len(buffer._buffer) == 1
        assert unused == []
        return buffer.get_metrics()

    metrics = asyncio.run(scenario())
    # True unfiltered mean across all 8 graded samples: (1 + 2 + 0 + 2) / 8 = 0.625.
    # If kept groups were double-counted, it would be (2 + 2 + 0 + 2) / 10 = 0.6.
    # Previously, dropped groups were omitted, yielding 0.5 (identical to kept reward).
    assert metrics["rollout/raw_reward_unfiltered"] == pytest.approx(5 / 8)
    assert metrics["rollout/dynamic_filter/drop_zero_std_1.0"] == 2
    assert metrics["rollout/dynamic_filter/drop_zero_std_0.0"] == 1


def test_measured_buffer_excludes_missing_reward_and_aborted_groups_from_unfiltered_reward():
    async def scenario():
        unused = []
        buffer = MeasuredDataBuffer(DataBufferConstructorInput(_make_args(), unused.extend))

        # Dropped by missing-reward filter before dynamic filter -> excluded from unfiltered mean.
        assert await buffer.put(_make_entry(0, [None, 1.0])) is False
        # Aborted group -> returned via unused_handler_fn, excluded from unfiltered mean.
        assert await buffer.put(_make_entry(1, [1.0, 1.0], status=Sample.Status.ABORTED)) is True
        # Dynamically dropped all-one group -> included in unfiltered mean.
        assert await buffer.put(_make_entry(2, [1.0, 1.0])) is False

        assert len(buffer._buffer) == 0
        assert len(unused) == 2
        return buffer.get_metrics()

    metrics = asyncio.run(scenario())
    assert metrics["rollout/raw_reward_unfiltered"] == pytest.approx(1.0)
    assert metrics["rollout/dynamic_filter/drop_group_has_missing_reward"] == 1
    assert metrics["rollout/dynamic_filter/drop_zero_std_1.0"] == 1
    assert metrics["rollout/fully_async/aborted_groups_filtered"] == 1


def test_measured_buffer_partial_group_dropped_by_filter_excludes_dummy_from_unfiltered_reward():
    async def scenario():
        buffer = MeasuredDataBuffer(DataBufferConstructorInput(_make_args(n_samples=3), lambda g: None))
        group = [_make_sample(0, i, reward=1.0) for i in range(3)]
        failure = SimpleNamespace(reason="router_http_500")
        resolved = partial_groups.resolve(
            group, {id(group[2]): failure}, min_size=2, stats=partial_groups.PartialGroupStats()
        )
        # Placeholder slot has reward 0.0, while the 2 real members are both 1.0 -> dropped as zero_std_1.0.
        assert resolved[2].reward == 0.0
        assert await buffer.put(DataBufferInput(prompt_group=group, group=resolved)) is False
        assert len(buffer._buffer) == 0
        return buffer.get_metrics()

    metrics = asyncio.run(scenario())
    assert metrics["rollout/raw_reward_unfiltered"] == pytest.approx(1.0)
    assert metrics["rollout/dynamic_filter/drop_zero_std_1.0"] == 1


def test_homogeneous_buffer_reports_unfiltered_reward_distinct_from_kept_reward():
    async def scenario():
        buffer = HomogeneousPolicyDataBuffer(DataBufferConstructorInput(_make_args(), lambda g: None))
        assert await buffer.put(_make_entry(0, [0.0, 1.0])) is True
        assert await buffer.put(_make_entry(1, [1.0, 1.0])) is False
        kept = await buffer.get(current_version=0)
        assert kept is not None
        kept_mean = sum(s.reward for s in kept.group) / len(kept.group)
        metrics = buffer.get_metrics()
        return kept_mean, metrics

    kept_mean, metrics = asyncio.run(scenario())
    assert kept_mean == pytest.approx(0.5)
    assert metrics["rollout/raw_reward_unfiltered"] == pytest.approx(0.75)
