"""Stable model API shared by the MILES actor and both Core trainer backends."""

import json
import shutil
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from typing import Any

import torch
import transformers
from olmo_core import config as core_config
from olmo_core.nn import transformer
from olmo_core.nn.transformer import config as transformer_config
from transformers.dynamic_module_utils import get_relative_import_files

from miles.backends.core_utils import router_objective
from miles.backends.core_utils.timing import startup_stage
from miles.utils.hf_utils.config import load_hf_config


def _backend(kind):
    return import_module(f"miles.backends.core_utils.{kind}_models")


def __getattr__(name):
    # Preserve the former public subclass without importing the specialized
    # trainer when a dense model is selected.
    if name == "HFInitializedMoETrainModule":
        return _backend("moe").HFInitializedMoETrainModule
    raise AttributeError(name)


def model_config_from_hf(hf: Any, options: Any):
    if options.model_config:
        document = json.loads(Path(options.model_config).read_text())
        config = core_config.Config.from_dict(document.get("model", document))
        if not isinstance(config, transformer.TransformerConfig | transformer_config.OLMoDDPModelConfig):
            raise ValueError("core.model_config must describe a Core transformer")
    else:
        config = _backend("moe" if hf.model_type == "olmo3moe" else "standard").model_config_from_hf(hf, options)
    if getattr(options, "fp32_lm_head", False):
        if not hasattr(config.lm_head, "fp32_output"):
            raise ValueError("core.fp32_lm_head requires the updated OLMo-core runtime; rebuild the image")
        config.lm_head.fp32_output = True
    return config


class MetricSink:
    """The small trainer-facing surface used by Core's optimizer/metric methods."""

    global_step = 0
    global_train_tokens_seen = 0

    def __init__(self):
        self.metrics = {}

    def record_metric(self, name, value, *args, namespace=None, **kwargs):
        key = f"{namespace}/{name}" if namespace else name
        self.metrics[key] = float(value.detach().item() if isinstance(value, torch.Tensor) else value)


def build_train_module(args, source=None, *, reference=False):
    source = source or args.hf_checkpoint
    # AutoConfig cannot identify the custom MoE family until it is registered.
    # Read the descriptor first so ordinary Olmo 3 never loads the MoE backend.
    descriptor, _ = transformers.PretrainedConfig.get_config_dict(source)
    if descriptor.get("model_type") == "olmo3moe":
        _backend("moe").register_hf_classes()
    hf = load_hf_config(source, trust_remote_code=True)
    config = model_config_from_hf(hf, args.olmo_core)
    config.init_seed = args.seed
    kind = "moe" if isinstance(config, transformer_config.OLMoDDPModelConfig) else "standard"
    if getattr(args.olmo_core, "publication_mode", "barrier") == "engine_drain" and kind != "moe":
        raise ValueError("engine_drain currently requires the Core MoE trainer")
    backend = _backend(kind)
    backend.validate_training_options(args)
    if kind == "moe":
        backend.prepare_model_config(config, hf, args.olmo_core)
    model = config.build(init_device="meta")
    forward_capacity = args.olmo_core.packing_max_tokens or args.olmo_core.max_sequence_length
    common = dict(
        model=model,
        rank_microbatch_size=forward_capacity,
        max_sequence_length=forward_capacity,
        compile_model=args.olmo_core.compile_model,
        device=torch.device("cuda", torch.cuda.current_device()),
        max_grad_norm=args.clip_grad,
    )
    # MoE optimizer state and DDP gradient buffers are allocated eagerly.
    # Dense Core has no eval_only constructor; preserve its existing reference path.
    if reference and kind == "moe":
        common["eval_only"] = True
    optim = dict(
        lr=args.lr, betas=(args.adam_beta1, args.adam_beta2), eps=args.adam_eps, weight_decay=args.weight_decay
    )
    with startup_stage(args, "hf_read"):
        if kind == "moe" and "linear_attention" in (getattr(hf, "layer_types", None) or []):
            hf_model = backend.load_kda_hf_model(source, hf)
        else:
            hf_model = transformers.AutoModelForCausalLM.from_pretrained(
                source, trust_remote_code=True, torch_dtype=torch.bfloat16
            )
    with startup_stage(args, "native_model_optimizer_build", device=torch.cuda):
        module = backend.build_train_module(
            args, common=common, optim=optim, hf_config=hf, hf_state=hf_model.state_dict()
        )
    if reference:
        module.model.requires_grad_(False)
    router_objective.install(module.model, args.olmo_core)
    module._trainer = MetricSink()
    module._miles_model_backend = kind
    # Capture optimizer-owned parameters before any forward. FSDP temporarily
    # exposes unsharded Parameters during scoring, then releases their storage
    # after backward. Diagnostics must retain the persistent local shards.
    module._miles_named_parameters = list(module.model.named_parameters())
    del hf_model
    return module, hf, config


def iter_export_state(module, hf, *, stream_moe=True, fused_experts=False):
    """Yield HF weights through the selected trainer's native conversion path.

    ``fused_experts`` yields routed experts stacked per layer in the serving
    engine's layout, for publication only; HF exports keep per-expert slices.
    """
    kind = getattr(module, "_miles_model_backend", "moe" if hf.model_type == "olmo3moe" else "standard")
    yield from _backend(kind).iter_export_state(module, hf, stream_moe=stream_moe, fused_experts=fused_experts)


def export_state(module, hf, *, retain=True):
    """Consume every collective export on all ranks; retain CPU weights only where needed.

    ``retain`` is a bool or a ``(name, value) -> bool`` predicate called for every tensor.
    """
    state = {}
    for name, value in iter_export_state(module, hf):
        if retain(name, value) if callable(retain) else retain:
            state[name] = value.detach().cpu()
    return state


def _module_backend(module):
    kind = getattr(module, "_miles_model_backend", None)
    if kind is None:
        # Compatibility for train modules constructed outside this façade.
        kind = "moe" if hasattr(module, "save_state_dict_direct") else "standard"
    return _backend(kind)


def save_native(module, path):
    return _module_backend(module).save_native(module, path)


def load_native(module, path, *, optim=True):
    _module_backend(module).load_native(module, path, optim=optim)


def replay_context(module, batch, *, enabled):
    """Enter the selected trainer's routing context only when replay is enabled."""
    if not enabled:
        return nullcontext()
    return _module_backend(module).replay_context(module, batch)


def _local_auto_map_modules(auto_map: Any) -> list[str]:
    """Return local Python module stems referenced by a HF config's auto_map."""
    if not isinstance(auto_map, dict):
        return []
    modules: list[str] = []
    seen: set[str] = set()
    for value in auto_map.values():
        entries = value if isinstance(value, (list, tuple)) else [value]
        for entry in entries:
            # Skip Hub remote references ("org/repo--module.Class") and bare names.
            if not isinstance(entry, str) or "--" in entry or "." not in entry:
                continue
            module = entry.split(".", 1)[0]
            if module and module not in seen:
                seen.add(module)
                modules.append(module)
    return modules


def _ensure_auto_map_modules(path: Path, source: str | Path | None = None) -> None:
    """Copy any missing local auto_map modules from source and fail if any remain absent."""
    config_file = path / "config.json"
    if not config_file.is_file():
        return
    auto_map = json.loads(config_file.read_text()).get("auto_map")
    required = _local_auto_map_modules(auto_map)
    if not required:
        return
    source_dir = Path(source) if source is not None else None
    missing: list[str] = []
    for module in required:
        filename = f"{module}.py"
        target_file = path / filename
        if target_file.is_file():
            continue
        if source_dir is not None and (source_dir / filename).is_file():
            source_file = source_dir / filename
            shutil.copy2(source_file, target_file)
            for needed in get_relative_import_files(str(source_file)):
                needed_path = Path(needed)
                needed_target = path / needed_path.name
                if needed_path.is_file() and not needed_target.exists():
                    shutil.copy2(needed_path, needed_target)
            continue
        missing.append(filename)
    if missing:
        raise FileNotFoundError(
            f"Exported HF config at {path} references auto_map module(s) that are missing: {', '.join(missing)}"
        )


def save_hf_config(hf, path, *, source=None):
    target = Path(path)
    if hf.model_type == "olmo3":
        _backend("standard").save_hf_config(hf, target)
    elif hf.model_type == "olmo3moe":
        _backend("moe").save_hf_config(hf, target)
    else:
        hf.save_pretrained(target)
    _ensure_auto_map_modules(target, source=source)
