"""Write Core HF snapshots as one safetensors shard per trainer rank.

The collective export gives every rank each full HF tensor. Instead of rank 0
copying the whole model to host memory and streaming it into one file, each rank
keeps a byte-balanced share and writes it as its own shard, in parallel, into the
shared snapshot directory. Rank 0 also writes the standard HF index. A plan with
one shard is the rank-0-only fallback for a directory other ranks cannot see.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import torch as safetensors_torch

from miles.utils.hf_utils.config import HF_EXPORT_COMPLETE_MARKER

INDEX_NAME = "model.safetensors.index.json"
PROBE_NAME = ".export-probe"


class ShardPlan:
    """Assign exported tensors to shards, balancing bytes.

    Every rank sees the same sequence of names, shapes and dtypes, so every rank
    builds the same plan without communicating.
    """

    def __init__(self, num_shards: int):
        if num_shards < 1:
            raise ValueError(f"num_shards must be positive, got {num_shards}")
        self._loads = [0] * num_shards
        self._owners: dict[str, int] = {}

    def assign(self, name: str, tensor: torch.Tensor) -> int:
        """Return the shard for ``name``: the one with the fewest bytes so far (lowest index on ties)."""
        if name in self._owners:
            raise ValueError(f"HF export yielded {name!r} twice")
        shard = min(range(len(self._loads)), key=self._loads.__getitem__)
        self._loads[shard] += tensor.numel() * tensor.element_size()
        self._owners[name] = shard
        return shard

    def names(self, shard: int) -> set[str]:
        return {name for name, owner in self._owners.items() if owner == shard}

    def file_names(self) -> dict[int, str]:
        """Shard -> file name; shards that own no tensor get no file."""
        used = sorted(set(self._owners.values()))
        return {shard: f"model-{number:05d}-of-{len(used):05d}.safetensors" for number, shard in enumerate(used, 1)}

    def index(self) -> dict:
        files = self.file_names()
        return {
            "metadata": {"total_size": sum(self._loads)},
            "weight_map": {name: files[shard] for name, shard in sorted(self._owners.items())},
        }


def write_shard(target: Path, plan: ShardPlan, *, shard: int, state: Mapping[str, torch.Tensor]) -> None:
    """Write ``shard``'s tensors into ``target``; shard 0 also writes the index."""
    if set(state) != plan.names(shard):
        raise RuntimeError(f"Shard {shard} holds {len(state)} tensors but the plan assigns {len(plan.names(shard))}")
    file_name = plan.file_names().get(shard)
    if file_name is None and shard != 0:
        return
    if not target.is_dir():
        raise FileNotFoundError(f"Snapshot directory {target} is not visible on this rank")
    if file_name is not None:
        safetensors_torch.save_file(_owned_tensors(state), target / file_name, metadata={"format": "pt"})
    if shard == 0:
        index = plan.index()
        if not index["weight_map"]:
            raise RuntimeError(f"HF export to {target} produced no weights")
        (target / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n")


def write_probe(target: Path, token: str) -> None:
    (target / PROBE_NAME).write_text(token)


def probe_matches(target: Path, token: str) -> bool:
    """Whether this rank sees rank 0's probe, i.e. the same directory rank 0 created."""
    # Never raise: every rank must reach the collective vote, so anything unreadable is a "no".
    try:
        return (target / PROBE_NAME).read_bytes() == token.encode()
    except Exception:
        return False


def commit(target: Path) -> None:
    """Remove the probe and mark the snapshot complete; call after every shard is written."""
    (target / PROBE_NAME).unlink(missing_ok=True)
    (target / HF_EXPORT_COMPLETE_MARKER).touch()


def _owned_tensors(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Copy only the tensors safetensors cannot write as they are.

    Exported tensors normally arrive as fresh host copies of device tensors, which
    safetensors writes directly. A view (for example a split of a fused host tensor)
    or a tensor sharing storage with another one needs its own compact copy.
    """
    seen = set()
    owned = {}
    for name, tensor in state.items():
        tensor = tensor.detach()
        storage = tensor.untyped_storage()
        compact = tensor.is_contiguous() and tensor.storage_offset() == 0 and storage.nbytes() == tensor.nbytes
        if not compact or (tensor.nbytes and storage.data_ptr() in seen):
            tensor = tensor.clone(memory_format=torch.contiguous_format)
        if tensor.nbytes:
            seen.add(tensor.untyped_storage().data_ptr())
        owned[name] = tensor
    return owned
