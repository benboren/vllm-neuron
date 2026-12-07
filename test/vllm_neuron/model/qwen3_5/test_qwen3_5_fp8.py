# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig

from vllm_neuron import envs
from vllm_neuron.model.qwen3_5 import factory, model_bf16, model_fp8
from vllm_neuron.model.qwen3_5.config import Qwen3_5Config

_MODELS_DIR = os.getenv("VLLM_NEURON_TEST_MODELS_DIR")
ROOT = Path(_MODELS_DIR) if _MODELS_DIR else None
BASE = ROOT / "Qwen3.8-27B" if ROOT is not None else None
FP8 = ROOT / "Qwen3.8-27B-FP8" if ROOT is not None else None
FLAGS = [
    "--internal-hlo2tensorizer-options=--experimental-unsafe-fp8e4m3fn-as-fp8e4m3",
    "--logical-nc-config=2",
    "-O2",
]


def cosine(actual, expected):
    return F.cosine_similarity(
        actual.float().flatten(), expected.float().flatten(), dim=0
    ).item()


@pytest.mark.parametrize(
    "path,model",
    [(BASE, model_bf16.Qwen3_5ForCausalLM), (FP8, model_fp8.Qwen3_5ForCausalLMFp8)],
)
def test_factory(path, model, monkeypatch):
    if path is None or not path.exists():
        pytest.skip("requires local Qwen checkpoint (set VLLM_NEURON_TEST_MODELS_DIR)")
    hf = AutoConfig.from_pretrained(path)
    monkeypatch.setattr(model, "from_configs", classmethod(lambda cls, *_: cls))
    assert factory.Qwen3_5ForCausalLM.from_configs(hf) is model


@pytest.mark.skipif(
    envs.VLLM_NEURON_CPU_MODE or not Path("/dev/neuron0").exists(),
    reason="requires Trainium2",
)
@pytest.mark.parametrize("tokens,prefill", [(16, False), (6, False), (256, True)])
@torch.no_grad()
def test_neuron_mlp(tokens, prefill, monkeypatch):
    torch.manual_seed(419)
    monkeypatch.setattr(
        model_bf16, "get_tp_group", lambda: SimpleNamespace(world_size=1)
    )
    config = Qwen3_5Config(intermediate_size=4352)
    mlp = model_fp8.Qwen3_5MLPFp8(config)
    for name in ("gate_proj", "up_proj", "down_proj"):
        weight = mlp.down_proj_weight if name == "down_proj" else mlp.gate_up_proj_weight.chunk(2, 1)[0]
        model_fp8._assign_projection(
            mlp, name, torch.randn(weight.shape) * weight.shape[0] ** -0.5
        )
    x = torch.randn(tokens, config.hidden_size, dtype=torch.bfloat16)
    expected = mlp(x, prefill)
    compiled = torch.compile(
        mlp.to("neuron:0"),
        backend=envs.get_compile_backend_name(),
        fullgraph=True,
        options={"compiler_args": FLAGS},
    )
    actual = compiled(x.to("neuron:0"), prefill).cpu()
    assert cosine(actual, expected) > 0.995
    assert (actual - expected).float().norm() / expected.float().norm() < 0.1


@pytest.mark.skipif(
    envs.VLLM_NEURON_CPU_MODE or not Path("/dev/neuron0").exists(),
    reason="requires Trainium2",
)
@torch.no_grad()
def test_neuron_linear():
    torch.manual_seed(27)

    def linear(x, w, scale):
        return model_fp8.w8a8_matmul(*model_fp8.w8a8_quant_act(x), w, scale)

    inputs = (
        torch.randn(6, 5120).bfloat16(),
        (torch.randn(5120, 1536) * 32).clamp(-240, 240).to(model_fp8.FP8),
        torch.rand(1, 1536).bfloat16() / 1024,
    )
    compiled = torch.compile(
        linear,
        backend=envs.get_compile_backend_name(),
        fullgraph=True,
        options={"compiler_args": FLAGS},
    )
    actual = compiled(*(t.to("neuron:0") for t in inputs)).cpu()
    expected = linear(*inputs)
    assert cosine(actual, expected) > 0.995
    assert (actual - expected).float().norm() / expected.float().norm() < 0.05


@torch.no_grad()
def test_checkpoint_decoder_layers(monkeypatch, tmp_path):
    """Compare real decoder outputs, including state updates, gating and MLP."""
    import json

    import torch.distributed as dist

    if BASE is None or FP8 is None or not BASE.exists() or not FP8.exists():
        pytest.skip("requires both local Qwen checkpoints (set VLLM_NEURON_TEST_MODELS_DIR)")
    monkeypatch.setenv("VLLM_NEURON_DISABLE_NKI_DELTANET", "1")
    group = SimpleNamespace(world_size=1, rank_in_group=0, device_group=None)
    monkeypatch.setattr(model_bf16, "get_tp_group", lambda: group)
    # Limit the BF16 pipeline's page-cache read to the shards this test uses.
    reference = tmp_path / "reference"
    reference.mkdir()
    mapping = json.loads((BASE / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for key, filename in mapping.items():
        if any(f".layers.{i}." in key for i in range(4)) or key.endswith(
            ("lm_head.weight", "embed_tokens.weight", "language_model.norm.weight")
        ):
            link = reference / filename
            if not link.exists():
                link.symlink_to(BASE / filename)
    torch.manual_seed(29)
    hidden = torch.randn(1, 5120).bfloat16()
    prefill_hidden = torch.randn(6, 5120).bfloat16()
    positions = torch.zeros(1, dtype=torch.long)
    rope = (torch.ones(1, 64).bfloat16(), torch.zeros(1, 64).bfloat16())
    metadata = {
        "layers.3.self_attn": {
            "slot_mapping": positions,
            "block_size": 1,
            "block_table_tensor": positions.view(1, 1),
            "max_query_len": 1,
            "decode_token_threshold": 1,
        }
    }
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group(
            "gloo", init_method=(tmp_path / "store").as_uri(), rank=0, world_size=1
        )
    try:
        outputs = []
        for cls, path in [
            (model_bf16.Qwen3_5ForCausalLM, reference),
            (model_fp8.Qwen3_5ForCausalLMFp8, FP8),
        ]:
            with torch.device("meta"):
                model = cls(Qwen3_5Config(num_hidden_layers=4, vocab_size=128))
            model.load_weights(str(path), torch.device("cpu"), None)
            attn = model.model.layers[3].self_attn
            attn.k_cache = torch.zeros(1, 4, 1, 256, dtype=torch.bfloat16)
            attn.v_cache = torch.zeros_like(attn.k_cache)
            outputs.append(
                [
                    model.model.layers[i](
                        hidden, positions, rope, metadata, is_prefill=False
                    )
                    for i in (0, 3)
                ]
            )
            # Multiple tokens exercise Q/K, RoPE, and the [heads, dim, tokens]
            # prefill layout before the output projection.
            prefill_positions = torch.arange(len(prefill_hidden))
            prefill_meta = {
                "layers.3.self_attn": {
                    "slot_mapping": prefill_positions,
                    "block_size": len(prefill_hidden),
                    "block_table_tensor": positions.view(1, 1),
                    "max_query_len": len(prefill_hidden),
                    "decode_token_threshold": 1,
                }
            }
            attn.k_cache = torch.zeros(
                1, 4, len(prefill_hidden), 256, dtype=torch.bfloat16
            )
            attn.v_cache = torch.zeros_like(attn.k_cache)
            outputs[-1].append(
                model.model.layers[3](
                    prefill_hidden,
                    prefill_positions,
                    model.model.rotary_emb(
                        prefill_positions, hidden.device, hidden.dtype
                    ),
                    prefill_meta,
                    is_prefill=True,
                )
            )
            if cls is model_fp8.Qwen3_5ForCausalLMFp8:
                mlp = model.model.layers[0].mlp
                assert mlp.gate_up_proj_scale.shape == (
                    128,
                    2 * mlp.intermediate_size_per_rank,
                )
                assert mlp.gate_up_proj_scale.dtype == torch.float32
                assert mlp.down_proj_weight.dtype == model_fp8.FP8
                assert attn.qkvg_proj_scale.dtype == torch.float32
                assert model.model.layers[0].self_attn.a_log.dtype == torch.float32
            del model
        for reference_output, quantized in zip(*outputs):
            assert cosine(reference_output, quantized) > 0.995
    finally:
        if owns_group:
            dist.destroy_process_group()


def test_deltanet_tp4_block_repack(tmp_path, monkeypatch):
    """Every TP rank needs its own Q, K and V rows before column scaling."""
    from safetensors import safe_open
    from safetensors.torch import save_file


    group = SimpleNamespace(world_size=4, rank_in_group=3)
    monkeypatch.setattr(model_bf16, "get_tp_group", lambda: group)
    config = Qwen3_5Config(
        hidden_size=256, linear_num_key_heads=4, linear_num_value_heads=8
    )
    with torch.device("meta"):
        attn = model_fp8.Qwen3_5DeltaNetFp8(config, layer_idx=0)
    path = tmp_path / "layer.safetensors"
    # Distinct scales along both axes, including columns of zeros. Exercise
    # checkpoint entries at 448 which have to be rescaled before device copy.
    blocks = torch.arange(1, 33).reshape(16, 2).bfloat16()
    raw = torch.full((2048, 256), 448.0)
    raw[::3] = 0
    raw[:, 128:] = -raw[:, 128:]
    save_file({"w": raw.to(model_fp8.FP8), "s": blocks}, path)
    with safe_open(path, framework="pt") as shard:
        source = model_fp8._BlockWeight(shard.get_slice("w"), shard.get_slice("s"))
        local = attn.component_loaders["qkv_proj"][0].load([source], 3)
    expected = raw * blocks.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
    expected = torch.cat([expected[384:512], expected[896:1024], expected[1792:2048]]).T
    torch.testing.assert_close(local, expected)
    model_fp8._assign_projection(attn, "qkv_proj", local)
    quantized = attn.qkvz_proj_weight[:, :attn.qkv_width].float()
    assert quantized.abs().amax().item() == 240
    assert torch.isfinite(attn.qkvz_proj_scale[:1, :attn.qkv_width]).all()
    torch.testing.assert_close(
        quantized * attn.qkvz_proj_scale[:1, :attn.qkv_width].float(), expected, rtol=0.065, atol=0
    )


@pytest.mark.parametrize("kind", ["delta", "full", "mlp"])
@pytest.mark.parametrize("tokens", [6, 16, 256])
def test_fused_cpu_matches_separate_columns(kind, tokens, monkeypatch):
    group = SimpleNamespace(world_size=4, rank_in_group=0)
    monkeypatch.setattr(model_bf16, "get_tp_group", lambda: group)
    config = Qwen3_5Config(hidden_size=256, intermediate_size=1024)
    with torch.device("meta"):
        if kind == "delta":
            module = model_fp8.Qwen3_5DeltaNetFp8(config, 0)
        elif kind == "full":
            module = model_fp8.Qwen3_5FullAttentionFp8(config, 3)
        else:
            module = model_fp8.Qwen3_5MLPFp8(config)
    gen = torch.Generator().manual_seed(631)
    x = torch.randn(tokens, config.hidden_size, generator=gen).bfloat16()
    parts = []
    for name, (_, _, start, end) in module.component_loaders.items():
        weight = torch.randn(config.hidden_size, end - start, generator=gen)
        model_fp8._assign_projection(module, name, weight)
        # Independent quantization of each original projection.
        scale = weight.abs().amax(dim=0, keepdim=True) / 240
        quant = (weight / scale).clamp(-240, 240).to(model_fp8.FP8)
        parts.append(model_fp8.w8a8_matmul(*model_fp8.w8a8_quant_act(x), quant, scale.bfloat16()))
    if kind == "mlp":
        model_fp8._assign_projection(
            module, "down_proj", torch.randn(module.down_proj_weight.shape, generator=gen)
        )
        expected = model_fp8._linear(F.silu(parts[0]) * parts[1], module.down_proj_weight,
                                     module.down_proj_scale)
        assert cosine(module._project(x, tokens == 256), expected) > 0.999
    else:
        first, second = module._project_inputs(x)
        if kind == "full":
            second = module._project_gate(second)
        assert cosine(first, parts[0]) > 0.999
        assert cosine(second, parts[1]) > 0.999


def test_fp8_head_shard():
    head = torch.nn.Linear(128, 256, bias=False, dtype=torch.bfloat16)
    head.tp_size, head.tp_group, head.gather_output = 1, None, False
    quant = model_fp8._Fp8Head(head)
    model_fp8._assign_projection(quant, "proj", head.weight.detach().T)
    x = torch.randn(8, 128, dtype=torch.bfloat16)
    assert quant.proj_weight.shape == (128, 256)
    assert quant.proj_scale.shape == (1, 256)
    assert cosine(quant(x), head(x)) > 0.995


def test_verify_sampling_positions():
    metadata = SimpleNamespace(cu_num_draft_tokens=torch.tensor([5]))
    hidden = torch.arange(6 * 128).reshape(6, 128).bfloat16()
    hidden[3] = torch.nan
    positions = torch.tensor([5, 1, 0, 2, 1, 1])
    select = model_bf16._logits_row_selector(False, metadata, len(hidden), 4)
    assert select is model_bf16._select_verify_rows
    assert torch.equal(select(hidden, 0, positions), hidden[positions])
    assert model_bf16._logits_row_selector(True, metadata, 6, 4) is torch.index_select
    for batch in (1, 2, 4):
        for steps in (7, 8, 9):
            tokens = batch * steps
            metadata = SimpleNamespace(cu_num_draft_tokens=torch.arange(1, batch + 1) * (steps - 1))
            select = model_bf16._logits_row_selector(False, metadata, tokens, 4)
            assert select is model_bf16._select_verify_rows
            hidden = torch.randn(tokens, 128, dtype=torch.bfloat16)
            positions = torch.arange(tokens).flip(0)
            positions[-2:] = 0
            assert torch.equal(select(hidden, 0, positions), hidden[positions])


@pytest.mark.skipif(
    envs.VLLM_NEURON_CPU_MODE or not Path("/dev/neuron0").exists(),
    reason="requires Trainium2",
)
@pytest.mark.parametrize("batch", [1, 2, 4])
@pytest.mark.parametrize("steps", [7, 8, 9])
@torch.no_grad()
def test_verify_rows_after_rmsnorm_neuron(batch, steps):
    tokens = batch * steps
    norm = model_bf16.Qwen3_5RMSNorm(5120, 1e-6, torch.bfloat16)
    norm.weight.copy_(torch.linspace(-0.5, 0.5, 5120))
    norm.to("neuron:0")
    metadata = SimpleNamespace(cu_num_draft_tokens=torch.arange(1, batch + 1) * (steps - 1))
    select = model_bf16._logits_row_selector(False, metadata, tokens, 4)
    assert select is model_bf16._select_verify_rows

    def forward(x, positions):
        hidden = norm(x)
        return hidden, select(hidden, 0, positions)

    compiled = torch.compile(
        forward,
        backend=envs.get_compile_backend_name(),
        dynamic=False,
        fullgraph=True,
        options={
            "compiler_args": [
                "-O2",
                "--logical-nc-config=2",
                "--auto-cast=none",
                "--internal-hlo2tensorizer-options=--modular-flow-mac-threshold=10",
            ]
        },
    )
    gen = torch.Generator().manual_seed(867)
    x = torch.randn(tokens, 5120, dtype=torch.bfloat16, generator=gen).to("neuron:0")
    repeated = torch.tensor([tokens - 1, 1, 0, 2] + [1] * (tokens - 4))
    for positions in (torch.arange(tokens), repeated):
        hidden, picked = compiled(x, positions.to(x.device))
        assert torch.equal(picked.cpu(), hidden.cpu()[positions])
