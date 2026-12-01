"""MILES TrainRayActor implemented with OLMo-core train modules."""

import contextlib
import json
import os
import shutil
import time
import uuid
from datetime import timedelta
from pathlib import Path
from typing import cast

import ray
import torch
from torch import distributed as dist

from miles.backends.core_utils import checkpoint, contract, data, expert_schedule, hf_snapshot, layer_profile
from miles.backends.core_utils import metrics as training_metrics
from miles.backends.core_utils import (
    models,
    nonfinite_forensics,
    observability,
    packing,
    performance,
    replay_diagnostics,
    router_load,
    router_objective,
    scheduler,
)
from miles.backends.core_utils import scoring as config
from miles.backends.core_utils import stopping
from miles.backends.core_utils.publication import (
    cache_protocol,
    engine_delivery,
    policy_refresh,
    publication,
    transport,
)
from miles.backends.core_utils.publication.state import PolicyClock
from miles.backends.core_utils.timing import startup_stage
from miles.backends.core_utils.weight_dtypes import needs_new_bucket, publication_dtype
from miles.backends.training_utils import parallel
from miles.backends.training_utils.data import rollout as miles_data
from miles.backends.training_utils.loss import objective as miles_loss
from miles.backends.training_utils.types import TrainStepOutcome, TrainStepOutput
from miles.backends.training_utils.weight_update import session
from miles.ray.train_actor import TrainRayActor
from miles.utils import async_utils, distributed_utils, logger_utils
from miles.utils.ft_utils.process_group_utils import GroupInfo
from miles.utils.function_registry import load_function
from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER
from miles.utils.processing_utils import load_tokenizer

logger = logger_utils.setup_logger(__name__)

# Bounds the waits on HF snapshot filesystem work (directory setup, the slowest rank's
# shard write, commit). The default Gloo timeout (30 min) killed training when a slow
# shared filesystem stretched one write.
HF_EXPORT_WRITE_TIMEOUT = timedelta(hours=2)


def _remove_failed_snapshot(target):
    try:
        shutil.rmtree(target)
    except OSError as error:
        # A leftover directory makes later captures at this path skip the export.
        logger.warning("Could not remove failed HF snapshot %s: %s", target, error)


class AgreedError(RuntimeError):
    """A failure every rank observed at the same agreement point."""


class OLMoCoreTrainRayActor(TrainRayActor):
    def init(
        self,
        args,
        role,
        with_ref=False,
        with_opd_teacher=False,
        *,
        recv_ckpt_src_rank=None,
        indep_dp_info=None,
        indep_dp_store_addr=None,
    ):
        policy_refresh.validate_pause_mode(args)
        if role != "actor" or with_opd_teacher or recv_ckpt_src_rank is not None:
            raise ValueError("Core backend supports the policy actor without trainer-cell recovery")
        if indep_dp_store_addr is not None or (indep_dp_info is not None and indep_dp_info.quorum_id != 0):
            raise ValueError("Core backend does not support independent-DP recovery")
        with startup_stage(args, "distributed_init"):
            super()._init_common(args, role, with_ref=with_ref, with_opd_teacher=False)
            self._export_gloo_group = dist.new_group(backend="gloo", timeout=HF_EXPORT_WRITE_TIMEOUT)
        self._agree(lambda: training_metrics.init_tracking(args))
        self._observed_response_tokens = 0
        torch.manual_seed(args.seed)
        world = dist.get_world_size()
        rank = dist.get_rank()
        # Expert parallel ranks own different prompt samples, like Megatron's EP-inside-DP layout.
        dp = GroupInfo(rank=rank, size=world, group=dist.group.WORLD, gloo_group=distributed_utils.get_gloo_group())
        trivial = GroupInfo(rank=0, size=1, group=None)
        parallel.set_parallel_state(
            parallel.ParallelState(
                intra_dp=dp,
                intra_dp_cp=dp,
                cp=trivial,
                tp=trivial,
                pp=trivial,
                ep=trivial,
                etp=trivial,
                indep_dp=trivial,
            )
        )
        self.train_parallel_config = {"dp_size": world}
        self.train_module, self.hf_config, self.model_config = models.build_train_module(args)
        self.model = self.train_module.model
        self.optimizer = self.train_module.optim
        self.lr_scheduler = scheduler.CoreLRScheduler(args, self.optimizer)
        self.clock = PolicyClock()
        self.ref_module = (
            models.build_train_module(args, source=args.ref_load, reference=True)[0] if with_ref else None
        )
        with startup_stage(args, "native_restore", device=torch.cuda):
            checkpoint.restore(self)
        self.train_module._trainer.global_step = self.clock.completed_steps
        updater = transport.TensorUpdater if args.colocate else transport.DistributedUpdater
        if not args.colocate and args.olmo_core.weight_sync_mode == "flattened":
            updater = publication.FlattenedDistributedUpdater
        self.weight_updater = updater(args, self.model)
        self._scoring_pass()
        return self.clock.next_rollout_id

    def _scoring_pass(self):
        """Resolve once whether every update runs the standalone scoring pass."""
        decision = getattr(self, "_scoring_decision", None)
        if decision is not None:
            return decision
        args = self.args
        decision = config.scoring_pass(
            args.olmo_core,
            {
                "global_batch_size": args.global_batch_size,
                "rollout_batch_size": getattr(args, "rollout_batch_size", None) or 0,
                "n_samples_per_prompt": getattr(args, "n_samples_per_prompt", None) or 1,
                "kl_coef": getattr(args, "kl_coef", 0) or 0,
                "use_rollout_logprobs": bool(getattr(args, "use_rollout_logprobs", False)),
            },
        )
        hf_config = getattr(self, "hf_config", None)
        if not decision.standalone and hf_config is not None:
            stochastic = config.stochastic_fields(hf_config.to_dict())
            if stochastic:
                decision = config.ScoringPass(
                    True,
                    "stochastic model configuration: " + ", ".join(stochastic),
                    decision.optimizer_steps_per_collection,
                )
        logger.info("Core scoring pass: %s", json.dumps(decision.as_dict(), sort_keys=True))
        self._scoring_decision = decision
        self._scoring_checks = 0
        return decision

    def _scoring_check_due(self, decision):
        if decision.standalone:
            return False
        return config.scoring_check_due(self.args.olmo_core, self._scoring_checks, self.clock.completed_steps)

    @contextlib.contextmanager
    def _actor_forward_skipped(self, skipped):
        """Let MILES take old log-probabilities from the training forward for this update.

        MILES' parser only accepts its native flag for the Megatron backend; this
        adapter implements the same contract, so the attribute is set here for the
        duration of the update and restored afterwards, including on failure.
        """
        previous = getattr(self.args, "skip_actor_forward_only", False)
        self.args.skip_actor_forward_only = skipped
        try:
            yield
        finally:
            self.args.skip_actor_forward_only = previous

    def _training_log_probs(self, logits, batch):
        with torch.no_grad():
            result = miles_loss.get_log_probs_and_entropy(
                logits.detach(),
                args=self.args,
                unconcat_tokens=batch["unconcat_tokens"],
                total_lengths=batch["total_lengths"],
                response_lengths=batch["response_lengths"],
                max_seq_lens=batch["max_seq_lens"],
            )
        return [value.detach() for value in result["log_probs"]]

    def _score_contract(self, rollout, rollout_id, source):
        """Validate the behavior-policy agreement gate and profile before any weight change."""
        self._agree(lambda: contract.validate_training_data(rollout))
        agreement = self._agree(lambda: data.score_agreement(rollout))
        dist.all_reduce(agreement)
        difference = self._agree(
            lambda: data.validate_score_agreement(agreement, self.args.olmo_core.max_train_rollout_logprob_abs_diff)
        )
        logger.info("Core behavior-policy agreement: mean_abs=%s active_tokens=%s", difference, int(agreement[1]))
        profile = contract.probability_profile(rollout)
        logger.info(
            "Core score contract: %s",
            contract.record(self.args, {"event": "scores", "rollout_id": rollout_id, "source": source, **profile}),
        )
        if self.args.olmo_core.publication_mode == "refresh":
            self._agree(lambda: policy_refresh.validate_batch(rollout))
            profile["behavior_metrics"] = observability.behavior_metrics(
                rollout,
                current_version=self.clock.completed_steps,
                clip_low=self.args.tis_clip_low,
                clip_high=self.args.tis_clip,
            )
            refresh_profile = policy_refresh.score_metrics(
                rollout,
                current_version=self.clock.completed_steps,
                clip_low=self.args.tis_clip_low,
                clip_high=self.args.tis_clip,
            )
            logger.info(
                "Core refresh scores: %s",
                contract.record(self.args, {"event": "refresh_scores", "rollout_id": rollout_id, **refresh_profile}),
            )
        return difference, agreement, profile

    def _check_training_scores(self, rollout, training_scores):
        # Agree on local shape/finite-value failures before entering tensor collectives.
        sums, maximum = self._agree(
            lambda: contract.scoring_check(rollout["log_probs"], training_scores, rollout["loss_masks"])
        )
        dist.all_reduce(sums)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
        return self._agree(
            lambda: contract.validate_scoring_check(sums, maximum, self.args.olmo_core.scoring_check_tolerance)
        )

    def _get_parallel_config(self):
        return self.train_parallel_config

    def _agree(self, operation, *, group=None):
        error = None
        result = None
        try:
            result = operation()
        except Exception as exc:
            error = f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}"
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error, group=group if group is not None else distributed_utils.get_gloo_group())
        if any(errors):
            raise AgreedError("Core RL validation failed: " + "; ".join(e for e in errors if e))
        return result

    @contextlib.contextmanager
    def _replay_context(self, module, batch):
        context = models.replay_context(
            module, batch, enabled=self.args.use_rollout_routing_replay and "stopping_context" not in batch
        )
        if getattr(self.args.olmo_core, "replay_diagnostics", False) and "stopping_context" not in batch:
            context = replay_diagnostics.checked_context(self, module, batch, context)
        with router_objective.batch_context(batch, module.model), context:
            yield

    def _forward(self, module, batch):
        forward = getattr(module, "model_forward_no_pipeline", None) or module.model_forward
        boundaries = {key: batch[key] for key in ("doc_lens", "max_doc_lens") if key in batch}
        return forward(
            batch["tokens"], loss_div_factor=batch.get("aux_loss_div_factor", batch["tokens"].numel()), **boundaries
        )

    def _batch_steps(self, rollout):
        samples = self._agree(lambda: data.sample_batches(rollout, self.args.olmo_core.max_sequence_length))
        local_batch = self.args.global_batch_size // dist.get_world_size()
        self._agree(lambda: self._validate_step_batches(samples, local_batch))
        contract.validate_batch_schedule(len(samples), local_batch, samples[0]["tokens"].device)
        steps = [samples[i : i + local_batch] for i in range(0, len(samples), local_batch)]
        if not self.args.olmo_core.sequence_packing:
            return steps
        budget = self.args.olmo_core.packing_max_tokens or self.args.olmo_core.max_sequence_length
        result = []
        for step in steps:
            plan = self._agree(lambda step=step: packing.plan([b["tokens"].numel() for b in step], budget))
            count = torch.tensor(len(plan), device=step[0]["tokens"].device, dtype=torch.int64)
            dist.all_reduce(count, op=dist.ReduceOp.MAX)
            result.append(
                self._agree(
                    lambda step=step, plan=plan, count=int(count): [
                        packing.combine(step, indices) for indices in packing.equalize(plan, count)
                    ]
                )
            )
        return result

    def _score(self, module, batches, *, use_replay):
        scores = []
        module.model.eval()
        with torch.no_grad():
            for batch in batches:
                with self._replay_context(module, batch) if use_replay else contextlib.nullcontext():
                    logits = self._forward(module, batch)
                    result = miles_loss.get_log_probs_and_entropy(
                        logits,
                        args=self.args,
                        unconcat_tokens=batch["unconcat_tokens"],
                        total_lengths=batch["total_lengths"],
                        response_lengths=batch["response_lengths"],
                        max_seq_lens=batch["max_seq_lens"],
                    )
                    scores.extend(result["log_probs"])
        return scores

    def train(self, rollout_id, rollout_data_ref, external_data=None, *, witness_info=None, attempt=0):
        if attempt or witness_info is not None or external_data is not None:
            raise ValueError("Trainer retry, witnesses, and external critic data are not supported")
        preparation_started = time.perf_counter()
        rollout, store = miles_data.get_rollout_data(self.args, rollout_data_ref)
        fetched_at = time.perf_counter()
        with store:
            steps = self._batch_steps(rollout)
            prepared_at = time.perf_counter()
            batches = [batch for step in steps for batch in step]
            local_batch = self.args.global_batch_size // dist.get_world_size()
            if self.args.use_rollout_routing_replay:
                self._agree(lambda: self._validate_replay_batches(batches))
            if self.args.olmo_core.publication_mode == "refresh":
                self._agree(lambda: policy_refresh.validate_batch(rollout))
            versions = self._agree(lambda: data.policy_versions(rollout))
            self._agree(
                lambda: (
                    self.clock.validate_versions(versions, self.args.olmo_core.max_policy_lag) if versions else None
                )
            )
            contract.record(
                self.args,
                {
                    "event": "batch_preparation",
                    "rollout_id": rollout_id,
                    "fetch_seconds": fetched_at - preparation_started,
                    "prepare_seconds": prepared_at - fetched_at,
                    "validate_seconds": time.perf_counter() - prepared_at,
                    "prepared_packs": sum(map(len, steps)),
                },
            )
            decision = self._scoring_pass()
            checked = self._scoring_check_due(decision)
            standalone = decision.standalone or checked
            if not decision.standalone and len(steps) != 1:
                raise ValueError("Skipping the standalone scoring pass requires one optimizer step per collection")
            difference = agreement = profile = None
            if standalone:
                torch.cuda.synchronize()
                score_started = time.perf_counter()
                rollout["log_probs"] = self._score(self.train_module, batches, use_replay=True)
                torch.cuda.synchronize()
                contract.record(
                    self.args,
                    {
                        "event": "score_timing",
                        "rollout_id": rollout_id,
                        "seconds": time.perf_counter() - score_started,
                        "model_tokens": sum(batch["tokens"].numel() for batch in batches),
                        "row_specialization": self.args.olmo_core.row_specialization,
                    },
                )
                difference, agreement, profile = self._score_contract(rollout, rollout_id, "standalone")
            if self.ref_module is not None:
                rollout["ref_log_probs"] = self._score(self.ref_module, batches, use_replay=False)
            with self._actor_forward_skipped(not standalone):
                self._train_steps(
                    rollout, rollout_id, local_batch, decision, checked, difference, agreement, profile, steps
                )
            self.clock.next_rollout_id = rollout_id + 1
        self._heartbeat.bump()
        return TrainStepOutput(outcome=cast(TrainStepOutcome, TrainStepOutcome.NORMAL))

    def _train_steps(self, rollout, rollout_id, local_batch, decision, checked, difference, agreement, profile, steps):
        # Without the standalone pass, old log-probabilities come from the training
        # forward itself. That is exact only at unchanged weights, which the caller
        # guarantees by admitting exactly one optimizer step per collection.
        capture = not decision.standalone
        scoring_mode = "standalone" if decision.standalone else ("checked" if checked else "skipped")
        miles_loss.compute_advantages_and_returns(self.args, rollout)
        self._agree(lambda: contract.validate_training_data(rollout))
        advantages = training_metrics.advantage_metrics(rollout)
        for step_batches in packing.bind_training_fields(steps, rollout):
            expert_metrics = None
            profile_interval = getattr(self.args.olmo_core, "layer_profile_interval", 0)
            profile_due = profile_interval > 0 and self.clock.completed_steps % profile_interval == 0
            dispatch_started = time.perf_counter()
            if self.args.olmo_core.expert_balanced_packing or (profile_due and self.args.use_rollout_routing_replay):
                local_loads = self._agree(lambda batches=step_batches: expert_schedule.local_loads(self.args, batches))
                expert_metrics = expert_schedule.realized_measurements(
                    local_loads, self.args.olmo_core.expert_parallel_size
                )
                expert_metrics["layer_ids"] = expert_schedule.model_layout(
                    self.args.hf_checkpoint, self.args.olmo_core.expert_balance_layer_stride
                )[3]
                logger.info(
                    "Core expert balance: %s",
                    contract.record(
                        self.args,
                        {
                            "event": "expert_balance",
                            "step": self.clock.completed_steps + 1,
                            "rollout_id": rollout_id,
                            **expert_metrics,
                        },
                    ),
                )
            dispatch_seconds = time.perf_counter() - dispatch_started
            if self.args.olmo_core.sequence_packing:
                budget = self.args.olmo_core.packing_max_tokens or self.args.olmo_core.max_sequence_length
                logger.info(
                    "Core sequence packing: %s",
                    contract.record(
                        self.args,
                        {
                            "event": "packing",
                            "step": self.clock.completed_steps + 1,
                            "rollout_id": rollout_id,
                            **packing.measurements(step_batches, budget),
                        },
                    ),
                )
            step_versions = [version for batch in step_batches for version in data.policy_versions(batch)]
            self._agree(
                lambda current=step_versions: (
                    self.clock.validate_versions(current, self.args.olmo_core.max_policy_lag) if current else None
                )
            )
            normalization = contract.step_normalization(
                step_batches, self.args.global_batch_size, getattr(self.args, "loss_constant_token_denominator", None)
            )
            for batch in step_batches:
                batch["aux_loss_div_factor"] = normalization.auxiliary_denominator
                batch["aux_loss_response_div_factor"] = normalization.samples / normalization.world_size
            interval = self.args.olmo_core.diagnostic_interval
            diagnostic = interval > 0 and self.clock.completed_steps % interval == 0
            probe = contract.ParameterProbe(self.train_module._miles_named_parameters) if diagnostic else None
            lr_used = self.lr_scheduler.get_last_lr()
            self._agree(lambda: contract.validate_schedule(self.clock, self.lr_scheduler))
            allocator_before = torch.cuda.memory_stats()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            contract.auxiliary_metrics(self.model, reset=True)
            self.train_module.zero_grads()

            count = len(step_batches)
            probe_interval = getattr(self.args.olmo_core, "forced_exit_probe_interval", 0)
            readiness = (
                []
                if (
                    getattr(self.args.olmo_core, "forced_exit_positions", 0)
                    and probe_interval
                    and self.clock.completed_steps % probe_interval == 0
                )
                else None
            )

            stopping_batches = []
            stopping_started = time.perf_counter()
            if getattr(self.args.olmo_core, "forced_exit_positions", 0):
                candidates = self._agree(lambda step_batches=step_batches: stopping.auxiliary_batches(step_batches))
                maximum = torch.tensor(len(candidates), device=step_batches[0]["tokens"].device)
                dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
                stopping_batches = self._agree(
                    lambda step_batches=step_batches, maximum=maximum: stopping.auxiliary_batches(
                        step_batches, int(maximum)
                    )
                )
                logger.info(
                    "Core stopping scoring: %d active contexts, %d padding contexts, %d model tokens",
                    len(candidates),
                    len(stopping_batches) - len(candidates),
                    sum(b["tokens"].numel() for b in stopping_batches),
                )
                self.train_module.model.eval()
                with torch.no_grad():
                    for auxiliary in stopping_batches:
                        with self._replay_context(self.train_module, auxiliary):
                            stopping.anchor_closing_scores(auxiliary, self._forward(self.train_module, auxiliary))
                torch.cuda.synchronize()
                logger.info(
                    "Core stopping scoring complete: %s",
                    contract.record(
                        self.args,
                        {
                            "event": "stopping_scoring",
                            "step": self.clock.completed_steps,
                            "seconds": time.perf_counter() - stopping_started,
                            "contexts_per_rank": len(stopping_batches),
                            "active_contexts": len(candidates),
                            "model_tokens": sum(b["tokens"].numel() for b in stopping_batches),
                        },
                    ),
                )
            metric_template = {}
            microbatch_counter = {"index": 0}

            def objective(
                module,
                batch,
                count=count,
                normalization=normalization,
                readiness=readiness,
                metric_template=metric_template,
                microbatch_counter=microbatch_counter,
            ):
                if "stopping_context" in batch:
                    loss, values = stopping.auxiliary_loss(
                        self.args, batch, self._forward(module, batch), metric_template, normalization.world_size
                    )
                    self._agree(lambda: self._validate_loss(loss))
                    return loss, values
                mb_index = microbatch_counter["index"]
                microbatch_counter["index"] = mb_index + 1
                with stopping.capture_readiness(module.model, batch, readiness, self.args.context_parallel_size):
                    logits = self._forward(module, batch)
                if capture:
                    batch["training_log_probs"] = self._training_log_probs(logits, batch)
                loss, _, metrics = miles_loss.loss_function(
                    self.args, batch, count, logits, apply_megatron_loss_scaling=False
                )
                if self.args.calculate_per_token_loss:
                    loss = normalization.scale_token_loss(loss)
                nonfinite_forensics.check_microbatch_and_diagnose(
                    args=self.args,
                    model=module.model,
                    forward_fn=lambda: self._forward(module, batch),
                    batch=batch,
                    logits=logits,
                    loss=loss,
                    step=self.clock.completed_steps + 1,
                    rollout_id=rollout_id,
                    microbatch_index=mb_index,
                    num_microbatches=count,
                )
                values = training_metrics.loss_metrics(metrics, loss)
                if getattr(self.args.olmo_core, "forced_exit_positions", 0):
                    values.update({name: loss.detach().new_zeros(()) for name in stopping.METRICS})
                metric_template.update(values)
                return loss, values

            train_started = time.perf_counter()
            with layer_profile.LayerProfile(self.model, profile_due) as layers:
                metrics = self.train_module.train_batch_with_loss(
                    step_batches + stopping_batches, objective, self._replay_context
                )
            trained_at = time.perf_counter()
            layer_report = layer_profile.collect_across_ranks(layers)
            measured_at = time.perf_counter()
            if readiness is not None and self.args.save:
                stopping.save_readiness(self.args.save, self.clock.completed_steps, dist.get_rank(), readiness)
            if capture:
                training_scores = self._agree(
                    lambda step_batches=step_batches: [
                        score for batch in step_batches for score in batch.pop("training_log_probs")
                    ]
                )
                if checked:
                    # The standalone pass anchored this update; measure how far the
                    # gradient-enabled forward drifted from it before any weight change.
                    report = self._check_training_scores(rollout, training_scores)
                    logger.info(
                        "Core scoring check: %s",
                        contract.record(
                            self.args,
                            {
                                "event": "scoring_check",
                                "rollout_id": rollout_id,
                                "step": self.clock.completed_steps,
                                **report,
                            },
                        ),
                    )
                    self._scoring_checks += 1
                else:
                    rollout["log_probs"] = training_scores
                    difference, agreement, profile = self._score_contract(rollout, rollout_id, "training_forward")
            gradient_stats = self._agree(probe.gradients) if probe is not None else None
            aux_metrics = self._agree(lambda: contract.auxiliary_metrics(self.model))
            local_router_load = self._agree(lambda: router_load.snapshot(self.model))
            router_metrics = router_load.collect(local_router_load, self.args.olmo_core.expert_parallel_size)
            optimizer_started = time.perf_counter()
            self.train_module.optim_step()
            optimized_at = time.perf_counter()
            try:
                contract.validate_step_transition(self.clock, self.optimizer, step_batches[0]["tokens"].device)
            except ValueError:
                contract.record(
                    self.args,
                    {
                        "event": "optimizer_rejected",
                        "step": self.clock.completed_steps,
                        "local_optimizer_skipped": bool(getattr(self.optimizer, "step_skipped", False)),
                    },
                )
                raise
            self.clock.optimizer_step(True)
            self.lr_scheduler.step()
            snapshot_path = getattr(self.args, "core_evaluation_snapshot", None)
            if snapshot_path:
                target = load_function(snapshot_path)(self.args, self.clock.completed_steps)
                if target is not None:
                    self.capture_evaluation_snapshot(rollout_id, target)
            update_stats = self._agree(probe.updates) if probe is not None else None
            logger.info(
                "Core step contract: %s",
                contract.record(
                    self.args,
                    {
                        "event": "optimizer",
                        "step": self.clock.completed_steps,
                        "rollout_id": rollout_id,
                        "normalization": vars(normalization),
                        "auxiliary_denominator": normalization.auxiliary_denominator,
                        "auxiliary_response_denominator": normalization.samples / normalization.world_size,
                        "router_objective": {
                            "grouping": self.args.olmo_core.router_aux_loss_grouping,
                            "count_source": self.args.olmo_core.router_aux_count_source,
                            "balancing_reduction": self.args.olmo_core.router_aux_loss_reduction,
                            "z_reduction": self.args.olmo_core.router_z_loss_reduction,
                        },
                        "reduction": self._loss_reduction(),
                        "scoring_pass": scoring_mode,
                        "local_policy_objective": sum(float(m["normalized_policy_objective"]) for m in metrics),
                        "local_auxiliary_objective": aux_metrics,
                        "local_behavior_versions": sorted(set(step_versions)),
                        "local_microbatches": count,
                        "stopping_microbatches": len(stopping_batches),
                        "lr_used": lr_used,
                        "lr_next": self.lr_scheduler.get_last_lr(),
                        "published_step": self.clock.published_step,
                        "optimizer_skipped": False,
                        "elapsed_seconds": time.perf_counter() - started,
                        "local_pre_optimizer_gradients": gradient_stats,
                        "sampled_model_updates": update_stats,
                    },
                ),
            )
            self.train_module._trainer.global_step = self.clock.completed_steps
            losses = training_metrics.aggregate_losses(metrics)
            summary = training_metrics.step_summary(metrics, aux_metrics, time.perf_counter() - started)
            summary.update(
                performance.training_rates(
                    normalization.model_tokens,
                    normalization.active_tokens,
                    summary["step_seconds"],
                    normalization.world_size,
                )
            )
            summary.update(
                {
                    "profile/dispatch_measurement_seconds": dispatch_seconds,
                    "profile/forward_backward_host_seconds": trained_at - train_started,
                    "profile/layer_collection_seconds": measured_at - trained_at,
                    "profile/post_backward_checks_seconds": optimizer_started - measured_at,
                    "profile/optimizer_host_seconds": optimized_at - optimizer_started,
                }
            )
            if layer_report is not None:
                summary.update(layer_report["metrics"])
                contract.record(
                    self.args,
                    {
                        "event": "layer_timing",
                        "rollout_id": rollout_id,
                        "step": self.clock.completed_steps,
                        "activation_checkpointing": self.args.olmo_core.activation_checkpointing,
                        **layer_report,
                    },
                )
            if self._observed_response_tokens is not None:
                self._observed_response_tokens += normalization.active_tokens
                summary["run_consumed_response_tokens"] = self._observed_response_tokens
            summary.update(
                model_tokens=normalization.model_tokens,
                active_response_tokens=normalization.active_tokens,
            )
            summary.update(observability.allocator_metrics(allocator_before, device=step_batches[0]["tokens"].device))

            if self.args.olmo_core.sequence_packing:
                summary.update(
                    {
                        "packing/packs_per_rank": count,
                        "packing/samples_per_pack": normalization.samples / normalization.world_size / count,
                        "packing/tokens_per_pack": normalization.model_tokens / normalization.world_size / count,
                        "packing/rank0_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    }
                )
            if router_metrics is not None:
                summary.update(router_metrics["summary"])
                logger.info(
                    "Core router load: %s",
                    contract.record(
                        self.args,
                        {
                            "event": "router_load",
                            "step": self.clock.completed_steps,
                            "rollout_id": rollout_id,
                            "scope": "optimizer_update_training_dispatch",
                            "routing_replay": bool(self.args.use_rollout_routing_replay),
                            **router_metrics,
                        },
                    ),
                )
            if expert_metrics is not None:
                for layer, values in zip(expert_metrics["layer_ids"], expert_metrics["layers"], strict=True):
                    summary[f"packing/layers/{layer}/max_pack_destination_skew"] = values["max_pack_destination_skew"]
                    summary[f"packing/layers/{layer}/max_pack_destination_assignments"] = values[
                        "max_pack_destination_assignments"
                    ]
                summary.update(
                    {
                        "packing/expert_dispatch_skew_mean": expert_metrics["skew_mean"],
                        "packing/expert_dispatch_skew_max": expert_metrics["skew_max"],
                    }
                )
            logged = self._agree(
                lambda losses=losses, summary=summary, lr_used=lr_used, gradient_stats=gradient_stats, difference=difference, agreement=agreement, profile=profile: training_metrics.log_step(
                    self.args,
                    losses=losses,
                    summary=summary,
                    scores=training_metrics.score_metrics(difference, int(agreement[1]), profile),
                    clock=self.clock,
                    rollout_id=rollout_id,
                    lr_used=lr_used,
                    lr_next=self.lr_scheduler.get_last_lr(),
                    optimizer_metrics=self.train_module._trainer.metrics,
                    gradient_stats=gradient_stats,
                    advantages=advantages,
                )
            )
            if logged is not None:
                logger.info("Core optimizer step %s: %s", self.clock.completed_steps, logged)

    def _validate_replay_batches(self, batches):
        # Validate every rank's external routes before any EP forward collective.
        for batch in batches:
            with self._replay_context(self.train_module, batch):
                pass

    @staticmethod
    def _validate_step_batches(batches, local_batch):
        if not local_batch or len(batches) % local_batch:
            raise ValueError("Rollout collection must contain complete optimizer batches on every rank")

    def _loss_reduction(self):
        if not self.args.calculate_per_token_loss:
            return "response"
        return "token" if getattr(self.args, "loss_constant_token_denominator", None) is None else "token_constant"

    @staticmethod
    def _validate_loss(loss):
        if not bool(torch.isfinite(loss)):
            raise ValueError("Non-finite policy loss")

    def save_model(self, rollout_id, force_sync=False):
        checkpoint.save(self, rollout_id)

    def finalize_checkpoint(self, rollout_id):
        self._agree(lambda: checkpoint.finalize(self, rollout_id))

    @publication.diagnose_update
    def update_weights(self, info):
        if os.environ.get("OI_MILES_PUBLICATION_DIAGNOSTICS") == "1":
            device = torch.cuda.current_device()
            publication.trace(
                "trainer_identity",
                rank=dist.get_rank(),
                device=device,
                uuid=str(torch.cuda.get_device_properties(device).uuid),
            )
            if dist.get_rank() == 0:
                publication.trace(
                    "engine_inventory",
                    engines=[getattr(engine, "server_url", "unknown") for engine in info.rollout_engines],
                    gpu_counts=info.engine_gpu_counts,
                    gpu_offsets=info.engine_gpu_offsets,
                )
        torch.cuda.synchronize()
        started = time.perf_counter()
        updater = self.weight_updater
        publication.trace("connect_start", rank=dist.get_rank())
        if getattr(self, "_engine_snapshot", None) != info.snapshot_cell_id_to_hashes:
            updater.connect_rollout_engines(
                info.rollout_engines,
                engine_gpu_counts=info.engine_gpu_counts,
                engine_gpu_offsets=info.engine_gpu_offsets,
            )
            self._engine_snapshot = dict(info.snapshot_cell_id_to_hashes)
        publication.trace("connect_complete", rank=dist.get_rank())
        engines = info.rollout_engines
        verify_cache = cache_protocol.enabled(self.args)
        if dist.get_rank() == 0:
            if verify_cache:
                async_utils.wait_futures(
                    [
                        async_utils.submit(
                            cache_protocol.validate_engine(engine, self.clock.completed_steps, committed=False)
                        )
                        for engine in engines
                    ]
                )
            session.pause_engines(self.args, engines)
            async_utils.wait_futures([async_utils.submit(engine.begin_weight_update()) for engine in engines])
        publication.trace("pause_barrier_start", rank=dist.get_rank())
        dist.barrier()
        publication.trace("export_start", rank=dist.get_rank())
        pause_done = time.perf_counter()
        transfer_seconds, tensor_count, byte_count, bucket_count = 0.0, 0, 0, 0
        bucket_details = []

        def send(bucket):
            nonlocal transfer_seconds, bucket_count
            publication.trace("bucket_sync_start", rank=dist.get_rank(), bucket=bucket_count)
            torch.cuda.synchronize()
            publication.trace("bucket_send_start", rank=dist.get_rank(), bucket=bucket_count)
            before = time.perf_counter()
            updater.update_bucket_weights(bucket, weight_version=self.clock.completed_steps)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - before
            transfer_seconds += elapsed
            bucket_count += 1
            publication.trace("bucket_complete", rank=dist.get_rank(), bucket=bucket_count, seconds=elapsed)
            detail = getattr(updater, "last_bucket_timing", None)
            if detail is not None:
                bucket_details.append({**detail, "seconds": elapsed})

        bucket, size = [], 0
        for name, tensor in models.iter_export_state(
            self.train_module,
            self.hf_config,
            stream_moe=self.args.olmo_core.stream_moe_export,
            fused_experts=self.args.olmo_core.expert_publication == "fused",
        ):
            dtype = publication_dtype(name, tensor)
            nbytes = tensor.numel() * dtype.itemsize
            tensor_count += 1
            byte_count += nbytes
            if needs_new_bucket(size, nbytes, dtype, self.args.update_weight_buffer_size):
                send(bucket)
                bucket, size = [], 0
            bucket.append((name, tensor.to(device="cuda", dtype=dtype).contiguous()))
            size += nbytes
        if bucket:
            send(bucket)
        export_done = time.perf_counter()
        publication.trace("export_complete", rank=dist.get_rank(), buckets=bucket_count)
        dist.barrier()
        if dist.get_rank() == 0:
            session.end_weight_update(engines)
            async_utils.wait_futures(
                [
                    async_utils.submit(
                        # Publication preserves live decoding; barrier admission/drain
                        # is owned by the producer, and refresh must keep its prefixes.
                        engine.update_weight_version(str(self.clock.completed_steps), abort_all_requests=False)
                    )
                    for engine in engines
                ]
            )
            if verify_cache:
                async_utils.wait_futures(
                    [
                        async_utils.submit(
                            cache_protocol.validate_engine(engine, self.clock.completed_steps, committed=True)
                        )
                        for engine in engines
                    ]
                )
            async_utils.wait_futures([async_utils.submit(engine.continue_generation()) for engine in engines])
        dist.barrier()
        repeated_version = self.clock.published_step == self.clock.completed_steps
        self.clock.published()
        if dist.get_rank() == 0:
            timings = dict(
                version=self.clock.completed_steps,
                pause_mode=self.args.pause_generation_mode,
                retained_state=self.args.pause_generation_mode == "in_place",
                repeated_version=repeated_version,
                pause_connect_seconds=pause_done - started,
                export_pack_seconds=export_done - pause_done - transfer_seconds,
                transport_load_seconds=transfer_seconds,
                finalize_seconds=time.perf_counter() - export_done,
                total_seconds=time.perf_counter() - started,
                tensors=tensor_count,
                bytes=byte_count,
                buckets=bucket_count,
                transport_collectives=(
                    bucket_count
                    if self.args.colocate or self.args.olmo_core.weight_sync_mode == "flattened"
                    else tensor_count
                ),
                stream_moe_export=self.args.olmo_core.stream_moe_export,
                transport="ipc" if self.args.colocate else self.args.olmo_core.weight_sync_mode,
                buffer_bytes=self.args.update_weight_buffer_size,
                expert_publication=self.args.olmo_core.expert_publication,
            )
            if bucket_details:
                timings.update(
                    broadcast_seconds=sum(d["broadcast_seconds"] for d in bucket_details),
                    engine_seconds=sum(d["engine_seconds"] for d in bucket_details),
                    bucket_details=bucket_details,
                )
            logger.info(
                "Core weight publication: %s",
                json.dumps({k: v for k, v in timings.items() if k != "bucket_details"}, sort_keys=True),
            )
            if self.args.save:
                path = Path(self.args.save) / "publication.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("a") as output:
                    output.write(json.dumps(timings) + "\n")

        return self.clock.completed_steps

    def capture_weight_snapshot(self):
        if self.args.olmo_core.publication_mode != "engine_drain":
            raise ValueError("snapshot capture requires core.publication_mode=engine_drain")
        return engine_delivery.capture(self)

    def delivery_location(self):
        # MILES deliberately leaves CUDA_VISIBLE_DEVICES unset in some layouts.
        # Identify the actual selected physical GPU, then expose only that GPU
        # (as local device zero) to the independent sender process.
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        if "MIG" in properties.name:
            raise ValueError("engine-drain sender placement is not qualified on MIG devices")
        identifier = str(properties.uuid)
        return {
            "node_id": ray.get_runtime_context().get_node_id(),
            "cuda_visible_devices": identifier if identifier.startswith("GPU-") else f"GPU-{identifier}",
            "device_index": 0,
            "version": self.clock.completed_steps,
        }

    def configure_publication(self, buffer_bytes):
        """Set the publication bucket size for subsequent updates; used by profiling drivers."""
        if type(buffer_bytes) is not int or buffer_bytes < 1:
            raise ValueError("Publication buffer size must be a positive integer number of bytes")
        self.args.update_weight_buffer_size = buffer_bytes
        return buffer_bytes

    def close_weight_transport(self):
        """Collectively retire the serving communicator before engines are stopped."""
        updater = getattr(self, "weight_updater", None)
        if updater is None:
            return
        updater.close()

    def consume_blocking_export_pause(self) -> bool:
        """Return True once if a blocking evaluation snapshot export ran since the last check."""
        exported = bool(getattr(self, "_blocking_export_since_sync", False))
        self._blocking_export_since_sync = False
        return exported

    def capture_evaluation_snapshot(self, rollout_id, target):
        target = Path(target)
        # All ranks make the same decision; a failed collective/export propagates. The
        # check reads the snapshot filesystem, so it waits on the export group's timeout.
        exists = [target.exists() if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(exists, src=0, group=self._export_gloo_group)
        if not exists[0]:
            self._blocking_export_since_sync = True
            try:
                self.export_hf(rollout_id, str(target))
            except AgreedError as error:
                # Every rank raised this at the same point (for example a full or unwritable
                # disk), so training continues consistently; no committed snapshot exists, so
                # nothing is evaluated. Collective failures and timeouts still propagate.
                if dist.get_rank() == 0:
                    logger.warning("BACKGROUND EVALUATION GAP: snapshot export to %s failed: %s", target, error)
                return
            if dist.get_rank() == 0:
                logger.info(
                    "Background evaluation snapshot complete: update=%s path=%s", self.clock.completed_steps, target
                )
        elif dist.get_rank() == 0 and not (target / HF_EXPORT_COMPLETE_MARKER).is_file():
            logger.warning("BACKGROUND EVALUATION GAP: incomplete snapshot retained at %s", target)

    def export_hf(self, rollout_id, path):
        """Collectively write an HF snapshot.

        When every rank sees the snapshot directory (a shared filesystem), each rank writes
        one shard in parallel; otherwise (a path local to rank 0's node) rank 0 writes the
        whole model as a single shard, as before.
        """
        target = Path(path)
        rank = dist.get_rank()
        token = [uuid.uuid4().hex if rank == 0 else None]
        # Every filesystem phase waits on the export group's longer timeout.
        export_group = self._export_gloo_group
        self._agree(lambda: self._prepare_hf_snapshot(target, token[0]) if rank == 0 else None, group=export_group)
        shared = self._snapshot_shared(target, token, group=export_group)
        if rank == 0 and not shared:
            logger.warning("HF export: %s is not shared with every rank; rank 0 writes the whole model", target)
        plan = hf_snapshot.ShardPlan(dist.get_world_size() if shared else 1)
        try:
            state = models.export_state(
                self.train_module, self.hf_config, retain=lambda name, value: plan.assign(name, value) == rank
            )
        except BaseException:
            # The error still propagates (it is not agreed); rank 0 only removes the
            # directory it created, a local action, so a later export can use the path.
            if rank == 0:
                _remove_failed_snapshot(target)
            raise
        try:
            # The slowest shard write bounds this wait.
            self._agree(lambda: hf_snapshot.write_shard(target, plan, shard=rank, state=state), group=export_group)
            self._agree(lambda: hf_snapshot.commit(target) if rank == 0 else None, group=export_group)
        except AgreedError:
            # Every rank has stopped writing, so rank 0 can remove the directory it created
            # instead of leaving partial shards to fill the filesystem.
            if rank == 0:
                _remove_failed_snapshot(target)
            raise

    @staticmethod
    def _snapshot_shared(target, token, *, group):
        """True only if every rank reads the probe rank 0 just wrote into the new directory.

        A path that merely exists on every node may still be a different directory on each.
        """
        dist.broadcast_object_list(token, src=0, group=group)
        seen = [None] * dist.get_world_size()
        dist.all_gather_object(seen, hf_snapshot.probe_matches(target, token[0]), group=group)
        return all(seen)

    def _prepare_hf_snapshot(self, target, token):
        target.mkdir(parents=True, exist_ok=False)
        try:
            hf_snapshot.write_probe(target, token)
            models.save_hf_config(self.hf_config, target, source=self.args.hf_checkpoint)
            load_tokenizer(self.args.hf_checkpoint).save_pretrained(target)
            for name in ("chat_template.jinja", "generation_config.json"):
                source = Path(self.args.hf_checkpoint) / name
                if source.is_file():
                    shutil.copyfile(source, target / name)
        except Exception:
            # Remove only the directory created here, so a later export can retry the path.
            _remove_failed_snapshot(target)
            raise

    def sleep(self, tags=None):
        raise NotImplementedError("Core trainer offload is not qualified; use --no-offload-train")

    def wake_up(self, tags=None):
        if self.args.offload_train:
            raise NotImplementedError("Core trainer offload is not qualified")

    def reconcile_adapters(self):
        if self.args.multi_lora:
            raise ValueError("Core backend does not support multi-LoRA")

    def shutdown(self):
        """Release trainer process groups after the producer and all writes have stopped."""
        if dist.is_initialized():
            dist.destroy_process_group()
