# SPDX-License-Identifier: Apache-2.0
"""Load only the tokenizer-selected vocabulary rows for one MTP rank."""

import json
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from vllm_neuron.nn.cpl import ColumnParallelLinear

from .model_fp8 import _assign_projection, _BlockWeight, _Fp8Head


def draft_ids(root, size, vocab_size, tp):
    if not 0 < size <= vocab_size or size % (128 * tp):
        raise ValueError("Draft vocabulary must fit the target and align to TP * 128")
    tokenizer = json.loads((root / "tokenizer.json").read_text())
    ids = {t["id"] for t in tokenizer["added_tokens"] if 0 <= t["id"] < vocab_size}
    if len(ids) > size:
        raise ValueError("Added tokens exceed the draft vocabulary")
    for token in sorted(tokenizer["model"]["vocab"].values()):
        if len(ids) == size:
            break
        if 0 <= token < vocab_size:
            ids.add(token)
    if len(ids) != size:
        raise ValueError("Tokenizer contains too few distinct token IDs")
    return sorted(ids)


@torch.no_grad()
def install_head(model, target, checkpoint, size):
    root = Path(checkpoint)
    tp = model.tp_group.world_size
    ids = draft_ids(root, size, model.config.vocab_size, tp)
    source = target.lm_head
    fp8 = isinstance(source, _Fp8Head)
    parameter = source.proj_weight if fp8 else source.weight
    device = parameter.device
    with torch.device("meta"):
        linear = ColumnParallelLinear(
            model.config.hidden_size,
            size,
            bias=False,
            gather_output=False,
            dtype=model.config.torch_dtype,
            tp_group=model.tp_group.device_group,
        )
        head = _Fp8Head(linear) if fp8 else linear
    if device.type != "meta":
        index = json.loads((root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        prefix = (
            "model.language_model"
            if "model.language_model.norm.weight" in index
            else "model"
        )
        key = target._checkpoint_mappings(prefix)["lm_head.weight"]
        width = size // tp
        local = ids[model.rank * width : (model.rank + 1) * width]
        head.to_empty(device="cpu")
        with ExitStack() as stack:
            shard = stack.enter_context(safe_open(root / index[key], framework="pt"))
            raw = shard.get_slice(key)
            blocked = raw.get_dtype() == "F8_E4M3"
            if blocked:
                scale_key = key + "_scale_inv"
                scales = shard
                if index[scale_key] != index[key]:
                    scales = stack.enter_context(
                        safe_open(root / index[scale_key], framework="pt")
                    )
                raw = _BlockWeight(raw, scales.get_slice(scale_key))
            # Read contiguous runs in bounded chunks. Quantization is independent
            # per output channel and uses the same operation as the target.
            for _, group in groupby(
                enumerate(local), key=lambda pair: pair[1] - pair[0]
            ):
                run = list(group)
                for offset in range(0, len(run), 1024):
                    part = run[offset : offset + 1024]
                    dest, first = part[0]
                    stop = part[-1][1] + 1
                    if blocked:
                        start = first // 128 * 128
                        rows = raw[start : (stop + 127) // 128 * 128][
                            first - start : stop - start
                        ]
                    else:
                        rows = raw[first:stop]
                    sl = slice(dest, dest + len(part))
                    if fp8:
                        chunk = nn.Module()
                        chunk.proj_weight = nn.Parameter(
                            head.proj_weight[:, sl], requires_grad=False
                        )
                        chunk.proj_scale = head.proj_scale[:, sl]
                        _assign_projection(chunk, "proj", rows.T)
                        head.proj_weight[:, sl].copy_(chunk.proj_weight)
                        head.proj_scale[:, sl].copy_(chunk.proj_scale)
                    else:
                        head.weight[sl].copy_(rows)
    model.lm_head = head.to(device)
    model.register_buffer(
        "draft_token_ids", torch.tensor(ids, dtype=torch.int32, device=device)
    )
