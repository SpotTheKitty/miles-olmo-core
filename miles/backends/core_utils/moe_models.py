"""Specialized OLMoDDP MoE training and Core-owned HF weight interchange."""

import copy
from pathlib import Path

import torch
from olmo_core import config as core_config
from olmo_core.distributed.parallel import DataParallelType
from olmo_core.nn import attention
from olmo_core.nn.hf import config as hf_config_utils
from olmo_core.nn.moe.v2 import olmo3, replay
from olmo_core.nn.moe.v2.hf.configuration_olmo3moe import Olmo3MoeConfig
from olmo_core.nn.moe.v2.hf.modeling_olmo3moe import Olmo3MoeForCausalLM
from olmo_core.optim import OLMoDDPOptimizerConfig
from olmo_core.train.train_module import transformer as train_transformer
from olmo_core.train.train_module.transformer import config as train_config
from transformers.dynamic_module_utils import custom_object_save, get_class_from_dynamic_module

from miles.backends.core_utils import data, fla_compat, fla_conv_compat
from miles.backends.core_utils.timing import startup_stage
from miles.backends.core_utils.weight_dtypes import KDA_FP32_WEIGHTS


def register_hf_classes():
    hf_config_utils._register_olmo3moe_auto_classes()


def save_hf_config(hf, path):
    """Save HF config plus bundled dynamic model code for olmo3moe exports."""
    register_hf_classes()
    export_config = copy.deepcopy(hf)
    auto_map = dict(getattr(export_config, "auto_map", None) or {})
    auto_map["AutoConfig"] = f"{Olmo3MoeConfig.__module__.rsplit('.', 1)[-1]}.{Olmo3MoeConfig.__name__}"
    auto_map["AutoModelForCausalLM"] = (
        f"{Olmo3MoeForCausalLM.__module__.rsplit('.', 1)[-1]}.{Olmo3MoeForCausalLM.__name__}"
    )
    export_config.auto_map = auto_map
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    export_config.save_pretrained(path)
    # PretrainedConfig.save_pretrained only bundles the config module. Bundle
    # Olmo3MoeForCausalLM (and its relative imports such as moe_numerics.py and
    # configuration_olmo3moe.py) second so every exported .py file comes from
    # the same olmo_core package that produced model.safetensors.
    custom_object_save(Olmo3MoeForCausalLM, path)


def load_kda_hf_model(source, config):
    # Older checkpoints carry their own HF class in auto_map. Apply the
    # dtype policy to that class for this load, without changing it globally.
    reference = (getattr(config, "auto_map", None) or {}).get("AutoModelForCausalLM")
    model_class = get_class_from_dynamic_module(reference, source) if reference else Olmo3MoeForCausalLM

    class KDAHFModel(model_class):
        _keep_in_fp32_modules_strict = [
            *(model_class._keep_in_fp32_modules_strict or ()),
            *KDA_FP32_WEIGHTS,
        ]

    return KDAHFModel.from_pretrained(source, config=config, torch_dtype=torch.bfloat16)


def model_config_from_hf(hf, options):
    return olmo3.build_olmo3_moe_config_from_hf_config(
        hf,
        dtype=core_config.DType.bfloat16,
        attention_backend=attention.AttentionBackendName(options.attention_backend),
        router_aux_loss_weight=options.router_aux_loss_weight,
        router_z_loss_weight=options.router_z_loss_weight,
    )


def prepare_model_config(config, hf, options):
    if "linear_attention" in (getattr(hf, "layer_types", None) or []):
        fla_compat.install_kda_triton_compat()
        fla_conv_compat.install()
    config.recompute_each_block = options.activation_checkpointing
    blocks = list(config.block.values()) if isinstance(config.block, dict) else [config.block]
    for block in [*blocks, *(config.block_overrides or {}).values()]:
        router = getattr(block, "routed_experts_router", None)
        if router is not None:
            if options.router_aux_count_source == "router_selected" and not hasattr(router, "lb_loss_count_source"):
                raise ValueError(
                    "Router-selected counts require the updated Core runtime; rebuild from runtime.lock.json"
                )
            router.lb_loss_count_source = options.router_aux_count_source
        experts = getattr(block, "routed_experts", None)
        if experts is not None:
            if not hasattr(experts, "fused_no_grad_activation"):
                raise ValueError(
                    "Eager policy scoring requires an updated Core runtime; rebuild from runtime.lock.json"
                )
            # Scoring retains no gradients but uses the same activation arithmetic
            # as training. This is a backend correctness choice, not a request knob.
            experts.fused_no_grad_activation = False
            experts.row_specialization = options.row_specialization
            # Retain the historical numerical setting for checkpoint compatibility;
            # the eager activation above does not use the fused rounding option.
            experts.match_eager_rounding = True


class HFInitializedMoETrainModule(train_transformer.OLMoDDPTrainModule):
    """Import weights after Core sharding but before optimizer master initialization."""

    _miles_checkpoint_options: dict[str, bool | int]

    def __init__(self, *, hf_config, hf_state, startup_args=None, **kwargs):
        self._startup_args = startup_args
        self._initial_hf_config = hf_config
        self._initial_hf_state = hf_state
        super().__init__(**kwargs)
        self._initial_hf_state = None

    def init_model_weights(self, model_parts, max_sequence_length, rank_microbatch_size):
        with startup_stage(self._startup_args, "native_parameter_init", device=torch.cuda):
            super().init_model_weights(model_parts, max_sequence_length, rank_microbatch_size)
        if len(model_parts) != 1:
            raise ValueError("HF import requires a non-pipeline model")
        assert self._initial_hf_state is not None
        with startup_stage(self._startup_args, "hf_to_native", device=torch.cuda):
            olmo3.load_olmo3_moe_hf_state(model_parts[0], self._initial_hf_config, self._initial_hf_state)
        model_parts[0].refresh_rowwise_fp8_cache()


def build_train_module(args, *, common, optim, hf_config, hf_state):
    # MoE clipping is optimizer-owned; the shared dense constructor still uses this keyword.
    common = {key: value for key, value in common.items() if key != "max_grad_norm"}
    module = HFInitializedMoETrainModule(
        hf_config=hf_config,
        hf_state=hf_state,
        startup_args=args,
        **common,
        optim=OLMoDDPOptimizerConfig(**optim, max_grad_norm=args.clip_grad, compile=args.olmo_core.compile_optimizer),
        dp_config=train_config.TransformerDataParallelConfig(
            name=DataParallelType.ddp, use_reduce_scatter=args.olmo_core.use_reduce_scatter
        ),
        ep_config=(
            train_config.TransformerExpertParallelConfig(degree=args.olmo_core.expert_parallel_size)
            if args.olmo_core.expert_parallel_size > 1
            else None
        ),
    )

    module._miles_checkpoint_options = args.olmo_core.checkpoint_save_options()
    return module


def iter_export_state(module, hf, *, stream_moe=True, fused_experts=False):
    if fused_experts and not stream_moe:
        raise ValueError("Fused expert publication requires the streaming MoE export")
    if stream_moe:
        yield from olmo3.iter_olmo3_moe_hf_state(module.model, hf, fused_experts=fused_experts)
    else:
        yield from olmo3.gather_olmo3_moe_hf_state(module.model, hf, cpu=True).items()


def save_native(module, path):
    return module.save_state_dict_direct(str(path), **getattr(module, "_miles_checkpoint_options", {}))


def load_native(module, path, *, optim=True):
    options = getattr(module, "_miles_checkpoint_options", {})
    load_options = {key: options[key] for key in ("constant_memory_planning", "profile") if options.get(key)}
    module.load_state_dict_direct(str(path), load_optim_state=optim, **load_options)


def validate_training_options(args):
    """MoE routing replay and expert parallelism are supported by this backend."""


def replay_context(module, batch):
    return replay.replay_routes(module.model, data.router_routes(module.model, batch))
