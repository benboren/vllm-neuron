# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 dense FP8 projections for Trainium2."""

import os

import torch
import torch.nn.functional as F
from nkilib.core.utils.common_types import OProjAttentionLayout, QuantizationType
from torch import nn
from torch.distributed._functional_collectives import all_gather_tensor

import vllm_neuron.functional as NF
from vllm_neuron import envs
from vllm_neuron.functional.attention.o_proj import _can_use_kernel as can_use_o_proj
from vllm_neuron.functional.mlp import _can_use_kernel as can_use_mlp
from vllm_neuron.utils.neuron_utils import can_run_kernel
from vllm_neuron.utils.weight_loader import get_weight_loader, set_weight_loader

from . import model_bf16 as bf16
from .fp8_loader import load_fp8_weights

FP8 = torch.float8_e4m3fn
FP8_MAX = 240.0


def w8a8_quant_act(x):
    scale = (x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / FP8_MAX).to(
        torch.bfloat16
    )
    return (x / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8), scale


def w8a8_matmul(x_q, x_s, w_q, w_scale_bf16):
    if x_q.device.type == "cpu" or envs.VLLM_NEURON_CPU_MODE:
        product = x_q.float() @ w_q.float()
    else:
        product = torch.matmul(x_q, w_q)
    return product.to(torch.bfloat16) * (x_s * w_scale_bf16)


def _register_projection(module, name, rows=1):
    old = getattr(module, name + "_weight")
    weight = nn.Parameter(torch.empty_like(old, dtype=FP8), requires_grad=False)
    set_weight_loader(weight, get_weight_loader(old))
    setattr(module, name + "_weight", weight)
    dtype = torch.float32 if rows == 128 else torch.bfloat16
    module.register_buffer(
        name + "_scale", old.new_empty((rows, old.shape[1]), dtype=dtype)
    )


_ENV = "VLLM_NEURON_QWEN3_5_FP8_"


def _register_fused(module, fused, names):
    # Keep the component TP loaders, but register just one runtime parameter.
    first = getattr(module, names[0] + "_weight")
    offset = 0
    module.component_loaders = {}
    for name in names:
        weight = getattr(module, name + "_weight")
        end = offset + weight.shape[1]
        module.component_loaders[name] = (get_weight_loader(weight), fused, offset, end)
        delattr(module, name + "_weight")
        offset = end
    weight = first.new_empty((first.shape[0], offset), dtype=FP8)
    setattr(module, fused + "_weight", nn.Parameter(weight, requires_grad=False))
    scales = first.new_empty((128, offset), dtype=torch.float32)
    module.register_buffer(fused + "_scale", scales)


def _linear(x, weight, scale):
    return w8a8_matmul(*w8a8_quant_act(x), weight, scale[:1].bfloat16())


def _qkv(x, weight, scale, enabled):
    if (
        enabled
        and x.device.type != "cpu"
        and can_run_kernel(x)
        and x.shape[-1] % 256 == 0  # LNC=2 shards 128-channel tiles.
        and x.shape[-1] <= 24576
        and weight.shape[1] <= 4096
    ):
        return NF.qkv_proj(
            x.unsqueeze(0), weight, quantization_type=QuantizationType.ROW,
            qkv_w_scale=scale,
        ).squeeze(0)
    return _linear(x, weight, scale)


def _output(x, weight, scale, enabled):
    if enabled and x.device.type != "cpu" and x.shape[-1] % 128 == 0:
        active = x.reshape(1, x.shape[0], -1, 128)
        layout = OProjAttentionLayout.BSNd
        if can_use_o_proj(active, weight, QuantizationType.ROW, layout):
            return NF.o_proj(
                active, weight, quantization_type=QuantizationType.ROW,
                weight_scales=scale, attention_layout=layout,
            ).squeeze(0)
    return _linear(x, weight, scale)


class Qwen3_5MLPFp8(bf16.Qwen3_5MLP):
    def __init__(self, config):
        super().__init__(config)
        _register_fused(self, "gate_up_proj", ("gate_proj", "up_proj"))
        _register_projection(self, "down_proj", rows=128)
        self.nki_min_t = int(os.getenv(_ENV + "NKI_MLP_MIN_T", "16"))
        self.nki_prefill = os.getenv(_ENV + "NKI_MLP_PREFILL", "0") == "1"

    def _project(self, hidden_states, is_prefill):
        if (
            (not is_prefill or self.nki_prefill)
            and hidden_states.shape[0] >= self.nki_min_t
            and hidden_states.device.type != "cpu"
        ):
            gate, up = self.gate_up_proj_weight.chunk(2, dim=1)
            if can_use_mlp(hidden_states, gate, quantization_type=QuantizationType.ROW):
                gate_scale, up_scale = self.gate_up_proj_scale.chunk(2, dim=1)
                return NF.mlp(
                    hidden_states, gate, up, self.down_proj_weight,
                    quantization_type=QuantizationType.ROW,
                    gate_w_scale=gate_scale, up_w_scale=up_scale,
                    down_w_scale=self.down_proj_scale,
                )
        gate, up = _linear(
            hidden_states, self.gate_up_proj_weight, self.gate_up_proj_scale
        ).chunk(2, -1)
        return _linear(F.silu(gate) * up, self.down_proj_weight, self.down_proj_scale)


class Qwen3_5DeltaNetFp8(bf16.Qwen3_5DeltaNet):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.qkv_width = self.qkv_proj_weight.shape[1]
        _register_fused(self, "qkvz_proj", ("qkv_proj", "z_proj"))
        _register_projection(self, "o_proj", rows=128)
        self.nki_qkv = os.getenv(_ENV + "NKI_QKV", "1") != "0"
        self.nki_oproj = os.getenv(_ENV + "NKI_OPROJ", "1") != "0"

    def _project_inputs(self, hidden_states):
        out = _qkv(hidden_states, self.qkvz_proj_weight, self.qkvz_proj_scale, self.nki_qkv)
        return out[:, :self.qkv_width], out[:, self.qkv_width:]

    def _project_inputs_fused(self, hidden_states):
        return _qkv(hidden_states, self.qkvz_proj_weight, self.qkvz_proj_scale, self.nki_qkv)

    def _project_output(self, output):
        return _output(output, self.o_proj_weight, self.o_proj_scale, self.nki_oproj)


class Qwen3_5FullAttentionFp8(bf16.Qwen3_5FullAttention):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.qkv_width = self.qkv_proj_weight.shape[1]
        names = ("qkv_proj", "gate_proj") if self.has_output_gate else ("qkv_proj",)
        _register_fused(self, "qkvg_proj", names)
        _register_projection(self, "o_proj", rows=128)
        self.nki_qkv = os.getenv(_ENV + "NKI_QKV", "1") != "0"
        self.nki_oproj = os.getenv(_ENV + "NKI_OPROJ", "1") != "0"

    def _project_inputs(self, hidden_states):
        out = _qkv(hidden_states, self.qkvg_proj_weight, self.qkvg_proj_scale, self.nki_qkv)
        return out[:, :self.qkv_width], out[:, self.qkv_width:]

    def _project_gate(self, gate_input):
        return gate_input

    def _project_output(self, output, is_prefill):
        if is_prefill:
            output = output.permute(2, 0, 1).reshape(output.shape[-1], -1)
        return _output(output, self.o_proj_weight, self.o_proj_scale, self.nki_oproj)


class _Fp8Head(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.tp_size = head.tp_size
        self.tp_group = head.tp_group
        self.gather_output = head.gather_output
        weight = head.weight.new_empty(head.weight.T.shape, dtype=FP8)
        self.proj_weight = nn.Parameter(weight, requires_grad=False)
        set_weight_loader(self.proj_weight, get_weight_loader(head.weight))
        self.register_buffer("proj_scale", head.weight.new_empty((1, head.weight.shape[0])))

    def forward(self, x):
        out = _linear(x, self.proj_weight, self.proj_scale)
        if self.gather_output and self.tp_size > 1:
            return all_gather_tensor(out, gather_dim=1, group=self.tp_group)
        return out


class _DecoderLayer(bf16.Qwen3_5DecoderLayer):
    full_attention_cls = Qwen3_5FullAttentionFp8
    delta_net_cls = Qwen3_5DeltaNetFp8
    mlp_cls = Qwen3_5MLPFp8


class _Model(bf16.Qwen3_5Model):
    layer_cls = _DecoderLayer


class _BlockWeight:
    """Safetensors slice adapter for the existing TP weight loaders."""

    def __init__(self, weight, scale):
        self.weight = weight
        self.scale = scale

    def get_shape(self):
        return self.weight.get_shape()

    def __getitem__(self, index):
        rows, cols = index if isinstance(index, tuple) else (index, slice(None))
        weight = self.weight[rows, cols].float()
        o, i = weight.shape

        def blocks(s, size):
            start, stop, step = s.indices(size)
            if step != 1 or start % 128 or stop % 128:
                raise ValueError("FP8 shard must align to checkpoint blocks")
            return slice(start // 128, stop // 128)

        shape = self.get_shape()
        scale = self.scale[blocks(rows, shape[0]), blocks(cols, shape[1])].float()
        return (
            weight.view(o // 128, 128, i // 128, 128)
            .mul_(scale[:, None, :, None])
            .view(o, i)
        )


def _assign_projection(module, name, weight):
    weight = weight.float()
    scale = weight.abs().amax(dim=0, keepdim=True).clamp_(min=1e-12).div_(FP8_MAX)
    quantized = (weight / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8).contiguous()
    if name in getattr(module, "component_loaders", {}):
        _, fused, start, end = module.component_loaders[name]
        target = getattr(module, fused + "_weight")
        scales = getattr(module, fused + "_scale")
        if target.is_meta:
            target = nn.Parameter(torch.empty_like(target, device=weight.device), requires_grad=False)
            scales = torch.empty_like(scales, device=weight.device)
            setattr(module, fused + "_weight", target)
            setattr(module, fused + "_scale", scales)
        target[:, start:end].copy_(quantized)
        scales[:, start:end].copy_(scale)
        return
    old = getattr(module, name + "_weight")
    param = nn.Parameter(quantized, requires_grad=False)
    set_weight_loader(param, get_weight_loader(old))
    setattr(module, name + "_weight", param)
    target = getattr(module, name + "_scale")
    setattr(
        module,
        name + "_scale",
        scale.to(target.dtype).expand(target.shape).contiguous(),
    )


class Qwen3_5ForCausalLMFp8(bf16.Qwen3_5ForCausalLM):
    model_cls = _Model

    def __init__(self, config):
        super().__init__(config)
        if os.getenv(_ENV + "LM_HEAD", "0") == "1":
            self.lm_head = _Fp8Head(self.lm_head)

    def load_weights(self, checkpoint_path, device, cache_dir):
        load_fp8_weights(self, checkpoint_path, device, cache_dir, _assign_projection)
