# SPDX-License-Identifier: Apache-2.0
"""CPU checkpoint conversion and mmap-backed, rank-local decoder layer cache."""

import hashlib
import json
import logging
import os
import tempfile
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from torch import nn

from vllm_neuron.utils import weight_loader

# Bump when model-side checkpoint mappings or packed weight layouts change.
_FP8_WEIGHT_LAYOUT_VERSION = "qwen3_5_fp8_v2"

logger = logging.getLogger(__name__)


def _install(module, name, value):
    if name in module._parameters:
        loader = weight_loader.get_weight_loader(getattr(module, name))
        value = nn.Parameter(value, requires_grad=False)
        weight_loader.set_weight_loader(value, loader)
    setattr(module, name, value)


def _load_attention_projections(attn, base, read, rank, assign_projection_fn):
    """Split the interleaved query/gate heads and fuse this TP rank's QKV."""
    factor = 2 if attn.has_output_gate else 1
    size = factor * attn.q_size
    qg = read(base + "q_proj.weight")[rank * size : (rank + 1) * size]
    heads = qg.reshape(-1, factor * attn.head_dim, attn.hidden_size)
    query = heads[:, : attn.head_dim].reshape(attn.q_size, -1)
    if attn.has_output_gate:
        assign_projection_fn(
            attn,
            "gate_proj",
            heads[:, attn.head_dim :].reshape(attn.q_size, -1).T,
        )
    kv_rank = rank // attn.num_kv_replicas
    rows = slice(kv_rank * attn.kv_size, (kv_rank + 1) * attn.kv_size)
    kv = [read(base + proj + ".weight")[rows] for proj in ("k_proj", "v_proj")]
    assign_projection_fn(attn, "qkv_proj", torch.cat([query, *kv]).T)


def _cache_path(root, files, model, cache_dir, assign):
    from . import model_fp8

    # Custom callbacks can depend on arbitrary process state.
    if assign is not model_fp8._assign_projection:
        return None
    digest = hashlib.sha256()
    for source in (__file__, weight_loader.__file__):
        digest.update(Path(source).read_bytes())
    identity = [
        str(root.resolve()),
        _FP8_WEIGHT_LAYOUT_VERSION,
        {
            name: getattr(model.config, name)
            for name in (
                "vocab_size",
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "tie_word_embeddings",
                "num_attention_heads",
                "num_key_value_heads",
                "head_dim",
                "linear_key_head_dim",
                "linear_value_head_dim",
                "linear_num_key_heads",
                "linear_num_value_heads",
                "linear_conv_kernel_dim",
                "attn_output_gate",
                "layer_types",
            )
        },
        str(model.config.torch_dtype),
        model.rank,
        model.world_size,
        {"fp8_lm_head": isinstance(model.lm_head, model_fp8._Fp8Head)},
        torch.__version__,
        sorted(files.items()),
    ]
    for name in sorted(set(files.values())):
        stat = (root / name).stat()
        identity.append(
            (name, stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns)
        )
    digest.update(json.dumps(identity).encode())
    base = Path(cache_dir or os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "vllm-neuron-fp8" / digest.hexdigest()


def load_fp8_weights(model, checkpoint_path, device, cache_dir, assign_projection_fn):
    """Materialize the model on the host, as in the original load_weights."""
    from .model_fp8 import FP8, _BlockWeight, _Fp8Head

    root = Path(checkpoint_path)
    if not root.is_dir():
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                checkpoint_path,
                cache_dir=cache_dir,
                allow_patterns=["*.safetensors", "model.safetensors.index.json"],
            )
        )
    index = root / "model.safetensors.index.json"
    if index.exists():
        files = json.loads(index.read_text())["weight_map"]
    else:
        files = {}
        for path in root.glob("*.safetensors"):
            with safe_open(path, framework="pt") as shard:
                files.update(dict.fromkeys(shard.keys(), path.name))
    prefix = (
        "model.language_model"
        if "model.language_model.norm.weight" in files
        else "model"
    )
    groups = defaultdict(list)
    for dest, key in model._checkpoint_mappings(prefix).items():
        layer = int(dest.split(".")[2]) if dest.startswith("model.layers.") else None
        if dest == "lm_head.weight" and isinstance(model.lm_head, _Fp8Head):
            layer = "lm_head"
        groups[layer].append((dest, key))
    cache = _cache_path(root, files, model, cache_dir, assign_projection_fn)
    for layer, entries in groups.items():
        target = cache / f"{layer}.safetensors" if cache and layer is not None else None
        names = set()
        for dest, _ in entries:
            path, name = dest.rsplit(".", 1)
            module = model.get_submodule(path)
            component = getattr(module, "component_loaders", {}).get(
                name.removesuffix("_weight")
            )
            if component:
                name = component[1] + "_weight"
            elif isinstance(module, _Fp8Head):
                name = "proj_weight"
            names.add(f"{path}.{name}")
        attn = None
        if isinstance(layer, int) and model.model.layers[layer].is_full_attention:
            attn = model.model.layers[layer].self_attn
            names.add(f"model.layers.{layer}.self_attn.qkvg_proj_weight")
        names.update(
            n.removesuffix("_weight") + "_scale"
            for n in tuple(names)
            if n.endswith("_weight") and model.get_parameter(n).dtype == FP8
        )
        if target and target.is_file():
            try:
                with safe_open(target, framework="pt") as shard:
                    values = {name: shard.get_tensor(name) for name in names}
                for name, tensor in values.items():
                    path, attr = name.rsplit(".", 1)
                    _install(model.get_submodule(path), attr, tensor)
                continue
            except (SafetensorError, OSError, KeyError):
                logger.warning("Rebuilding unreadable FP8 layer cache %s", target)

        with ExitStack() as stack:
            shards = {}

            def raw(key, shards=shards):
                filename = files[key]
                if filename not in shards:
                    shards[filename] = stack.enter_context(
                        safe_open(root / filename, framework="pt")
                    )
                return shards[filename].get_slice(key)

            def read(key):
                weight = raw(key)
                if weight.get_dtype() == "F8_E4M3":
                    return _BlockWeight(weight, raw(key + "_scale_inv"))
                return weight

            for dest, key in entries:
                path, name = dest.rsplit(".", 1)
                module = model.get_submodule(path)
                component = name.removesuffix("_weight")
                if component in getattr(module, "component_loaders", {}):
                    loader = module.component_loaders[component][0]
                    assign_projection_fn(
                        module, component, loader.load([read(key)], model.rank)
                    )
                    continue
                if isinstance(module, _Fp8Head):
                    loader = weight_loader.get_weight_loader(module.proj_weight)
                    assign_projection_fn(
                        module, "proj", loader.load([read(key)], model.rank).T
                    )
                    continue
                param = getattr(module, name)
                value = weight_loader.get_weight_loader(param).load(
                    [read(key)], model.rank
                )
                if param.dtype == FP8:
                    assign_projection_fn(module, name.removesuffix("_weight"), value)
                else:
                    dtype = (
                        torch.float32 if name == "a_log" else model.config.torch_dtype
                    )
                    # Small norms and recurrent parameters can be views of the
                    # same mapping as hundreds of MiB of converted projections.
                    _install(module, name, value.to(dtype, copy=layer is not None))
                del value

            if attn is not None:
                base = f"{prefix}.layers.{layer}.self_attn."
                _load_attention_projections(
                    attn, base, read, model.rank, assign_projection_fn
                )
        if target:
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                tensors = {}
                for name in names:
                    path, attr = name.rsplit(".", 1)
                    tensors[name] = (
                        getattr(model.get_submodule(path), attr).detach().contiguous()
                    )
                with tempfile.NamedTemporaryFile(
                    dir=target.parent, delete=False
                ) as tmp:
                    temp_path = Path(tmp.name)
                try:
                    save_file(tensors, temp_path)
                    os.replace(temp_path, target)
                finally:
                    temp_path.unlink(missing_ok=True)
            except (OSError, SafetensorError) as exc:
                logger.warning("Disabling FP8 cache writes after %s", exc)
                cache = None
    model._materialize_runtime_state()
