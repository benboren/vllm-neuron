# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 single-layer multi-token predictor."""

from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from vllm_neuron import functional as NF
from vllm_neuron.model.kv_cache import KVSpec, LayerSpec
from vllm_neuron.model.llama3.eagle3_model import (
    compute_slot_mapping,
    extract_accepted_tokens,
)
from vllm_neuron.nn.cpl import ColumnParallelLinear
from vllm_neuron.parallel.neuron_parallel_state import shard_select
from vllm_neuron.utils.weight_loader import get_weight_loader

from . import model_bf16 as bf16
from . import model_fp8 as fp8
from .config import Qwen3_5Config
from .fp8_loader import _install, _load_attention_projections


class Qwen3_5MTPForCausalLM(nn.Module):
    layer_cls = bf16.Qwen3_5DecoderLayer

    def __init__(self, config, start_layer_idx=0):
        super().__init__()
        self.config = config
        self.tp_group = bf16.get_tp_group()
        self.rank = self.tp_group.rank_in_group
        self.num_speculative_tokens = getattr(
            config.neuron_config, "num_speculative_tokens", 1
        )
        self.layer = self.layer_cls(replace(config, layer_types=["full_attention"]), 0)
        self.layer.self_attn.layer_idx = start_layer_idx
        self.layer.self_attn.speculative_kv = True
        self.layer_name = f"layers.{start_layer_idx}.self_attn"
        h = config.hidden_size
        self.fc = ColumnParallelLinear(
            2 * h,
            h,
            bias=False,
            gather_output=True,
            dtype=config.torch_dtype,
            tp_group=self.tp_group.device_group,
        )
        for name in ("pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"):
            setattr(
                self,
                name,
                bf16.Qwen3_5RMSNorm(h, config.rms_norm_eps, config.torch_dtype),
            )
        self.rotary_emb = bf16.Qwen3_5RotaryEmbedding(config)

    @classmethod
    def from_configs(cls, config, neuron_config, start_layer_idx=0):
        quant = getattr(config, "quantization_config", None) or {}
        impl = Qwen3_5MTPForCausalLMFp8 if quant.get("quant_method") == "fp8" else cls
        return impl(Qwen3_5Config.from_configs(config, neuron_config), start_layer_idx)

    def alias_target_weights(self, target_model):
        target_model = getattr(target_model, "_orig_mod", target_model)
        self.embed_tokens = target_model.model.embed_tokens
        if getattr(self, "draft_vocab_size", 0):
            from .draft_vocab import install_head

            install_head(self, target_model, self.draft_checkpoint, self.draft_vocab_size)
        else:
            self.lm_head = target_model.lm_head

    def get_kv_spec(self):
        attn = self.layer.self_attn
        return KVSpec(
            layers=[
                LayerSpec(
                    name=self.layer_name,
                    num_kv_heads=attn.num_key_value_heads_per_rank,
                    head_size=attn.head_dim,
                    dtype=attn.dtype,
                    sliding_window_size=None,
                    chunk_size=None,
                )
            ]
        )

    def bind_kv_cache(self, kv_caches):
        attn = self.layer.self_attn
        attn.k_cache, attn.v_cache = kv_caches[self.layer_name]
        attn.kv_cache_dtype = attn.k_cache.dtype
        if attn.k_cache.ndim == 5 and attn.k_cache.dtype == torch.float8_e4m3fn:
            attn.k_scale = attn.v_scale = attn.k_cache.new_ones(
                (1, 1), dtype=attn.dtype
            )

    def load_weights(self, checkpoint_path, device, cache_dir=None):
        path = Path(checkpoint_path) / "mtp.safetensors"
        if not path.is_file():
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                checkpoint_path, "mtp.safetensors", cache_dir=cache_dir
            )
        with safe_open(path, framework="pt", device="cpu") as shard:

            def read(key):
                weight = shard.get_slice("mtp." + key)
                if weight.get_dtype() == "F8_E4M3":
                    return fp8._BlockWeight(
                        weight, shard.get_slice("mtp." + key + "_scale_inv")
                    )
                return weight

            for name in (
                "fc",
                "pre_fc_norm_hidden",
                "pre_fc_norm_embedding",
                "norm",
                "layer.input_layernorm",
                "layer.post_attention_layernorm",
                "layer.self_attn.q_norm",
                "layer.self_attn.k_norm",
            ):
                module = self.get_submodule(name)
                value = get_weight_loader(module.weight).load(
                    [read(name.replace("layer.", "layers.0.") + ".weight")], self.rank
                )
                _install(module, "weight", value.to(self.config.torch_dtype))

            def assign(module, name, value):
                if isinstance(self, Qwen3_5MTPForCausalLMFp8):
                    fp8._assign_projection(module, name, value)
                else:
                    _install(
                        module,
                        name + "_weight",
                        value.to(self.config.torch_dtype).contiguous(),
                    )

            attn = self.layer.self_attn
            for group, names in (
                ("mlp", ("gate_proj", "up_proj", "down_proj")),
                ("self_attn", ("o_proj",)),
            ):
                module = getattr(self.layer, group)
                for name in names:
                    components = getattr(module, "component_loaders", {})
                    loader = (
                        components[name][0]
                        if name in components
                        else get_weight_loader(getattr(module, name + "_weight"))
                    )
                    assign(
                        module,
                        name,
                        loader.load([read(f"layers.0.{group}.{name}.weight")], self.rank),
                    )

            _load_attention_projections(
                attn, "layers.0.self_attn.", read, self.rank, assign
            )
        bf16.Qwen3_5ForCausalLM._materialize_runtime_state(self)

    def _step(self, ids, positions, hidden, metadata, rank, sampling_positions=None):
        meta = metadata[self.layer_name]
        prefill = meta["max_query_len"] > meta["decode_token_threshold"]
        tp_rank = rank % self.tp_group.world_size if rank is not None else None
        if tp_rank is not None:
            tp_rank = torch.as_tensor(tp_rank, device=hidden.device).reshape(1)
        embed = self.embed_tokens(ids, scatter_tokens=False, rank=tp_rank)
        x = self.fc(
            torch.cat(
                (self.pre_fc_norm_embedding(embed), self.pre_fc_norm_hidden(hidden)), -1
            )
        )
        rope = self.rotary_emb(positions, x.device, x.dtype)
        if prefill and self.tp_group.world_size > 1:
            x = shard_select(x, 0, self.tp_group, rank=tp_rank)
        out = self.norm(self.layer(x, positions, rope, metadata, prefill))
        if prefill and self.tp_group.world_size > 1:
            if sampling_positions is None:
                return self.tp_group.all_gather(out, dim=0)
            shard_len = out.shape[0]
            shard_rank = self.rank if tp_rank is None else tp_rank
            local_pos = sampling_positions.long() - shard_rank * shard_len
            in_shard = (local_pos >= 0) & (local_pos < shard_len)
            picked = out[local_pos.clamp(0, shard_len - 1)]
            picked = torch.where(in_shard.unsqueeze(-1), picked, 0)
            reduced = self.tp_group.all_reduce(picked)
            return picked if reduced is None else reduced
        if sampling_positions is not None:
            return out[sampling_positions]
        return out

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        initial_target_hidden_states,
        attn_metadata,
        sampling_positions,
        rank=None,
        raw_sampled_token_ids=None,
        prev_sampled_token_ids=None,
        prev_num_draft_tokens=None,
        req_indices_per_token=None,
    ):
        base_meta = attn_metadata[self.layer_name]
        is_decode = base_meta["max_query_len"] <= base_meta["decode_token_threshold"]
        if is_decode and prev_sampled_token_ids is not None:
            positions, attn_metadata = (
                NF.correct_spec_decode_positions_and_slot_mapping(
                    positions,
                    attn_metadata,
                    prev_sampled_token_ids,
                    prev_num_draft_tokens,
                    req_indices_per_token,
                    self.config.vocab_size,
                )
            )
        if raw_sampled_token_ids is not None:
            input_ids, sampling_positions, bonus = extract_accepted_tokens(
                input_ids,
                sampling_positions,
                raw_sampled_token_ids,
                self.config.vocab_size,
                self.num_speculative_tokens,
            )
        else:
            bonus = input_ids[sampling_positions]
        out = self._step(
            input_ids,
            positions,
            initial_target_hidden_states,
            attn_metadata,
            rank,
            sampling_positions,
        )
        pos = positions[sampling_positions]
        meta = attn_metadata[self.layer_name]
        drafts = []
        for i in range(self.num_speculative_tokens):
            if i:
                pos = pos + 1
                table = meta.get("full_block_table_tensor", meta["block_table_tensor"])
                block_size = meta["block_size"]
                capacity = table.shape[1] * block_size
                valid = (pos >= 0) & (pos < capacity)
                safe_pos = pos.to(torch.int64).clamp(0, capacity - 1)
                slots = compute_slot_mapping(safe_pos, table, block_size)
                slots = torch.where(valid, slots, torch.full_like(slots, -1))
                step_meta = dict(
                    meta, max_query_len=1, decode_token_threshold=1, slot_mapping=slots
                )
                out = self._step(
                    drafts[-1], pos, out, {self.layer_name: step_meta}, rank
                )
            logits = self.lm_head(out)
            if self.tp_group.world_size > 1 and not self.lm_head.gather_output:
                local_vals, local_idx = logits.max(dim=-1, keepdim=True)
                if logits.shape[-1] <= (1 << 24):
                    # Every local token index fits exactly in float32.
                    packed = torch.cat((local_vals.float(), local_idx.float()), dim=-1)
                    gathered = self.tp_group.all_gather(packed, dim=1).reshape(
                        logits.shape[0], self.tp_group.world_size, 2
                    )
                    all_vals = gathered[:, :, 0]
                    all_idx = gathered[:, :, 1].int()
                else:
                    all_vals = self.tp_group.all_gather(local_vals, dim=1)
                    all_idx = self.tp_group.all_gather(local_idx.int(), dim=1)
                best_rank = all_vals.argmax(dim=-1, keepdim=True)
                token = all_idx.gather(1, best_rank) + best_rank.int() * logits.shape[-1]
                drafts.append(token.squeeze(1))
            else:
                drafts.append(logits.argmax(-1).to(torch.int32))
            if hasattr(self, "draft_token_ids"):
                drafts[-1] = self.draft_token_ids[drafts[-1].long()]
        return torch.stack([bonus, *drafts], 1), torch.stack(drafts, 1), None


class Qwen3_5MTPForCausalLMFp8(Qwen3_5MTPForCausalLM):
    layer_cls = fp8._DecoderLayer
