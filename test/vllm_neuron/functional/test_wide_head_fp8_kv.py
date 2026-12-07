# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_neuron.functional.attention import attention_segmented_cte as seg
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
from vllm_neuron.vllm.worker.neuron_model_runner_v2 import NeuronModelRunnerV2


@pytest.mark.parametrize("scales", [None, (0.5, 2.0)])
@pytest.mark.parametrize("packed", [False, True])
def test_segmented_fp8_matches_bf16(scales, packed):
    rng = torch.Generator().manual_seed(73)
    q = torch.randn(6, 16, 256, generator=rng, dtype=torch.bfloat16)
    k, v = torch.randn(2, 4, 1, 16, 256, generator=rng, dtype=q.dtype)
    kwargs = dict(
        block_tables=torch.tensor([[2, 0, 1, -1]], dtype=torch.int32),
        prior_tokens=torch.tensor([[31]], dtype=torch.int32),
        block_size=16,
        kv_segment_size=512,
    )
    ks, vs = scales or (1.0, 1.0)
    expected = seg.segmented_attention(q, k * ks, v * vs, **kwargs)
    k_fp8 = k.to(torch.float8_e4m3fn)
    if packed:
        k_fp8 = k_fp8.reshape(4, 1, 8, 2, 256).transpose(-1, -2).contiguous()
    actual = seg.segmented_attention(
        q,
        k_fp8,
        v.to(torch.float8_e4m3fn),
        fp8_packed=packed,
        k_scale=torch.full((128, 1), ks) if scales else None,
        v_scale=torch.full((128, 1), vs) if scales else None,
        **kwargs,
    )
    assert torch.isfinite(actual).all()
    assert torch.nn.functional.cosine_similarity(
        actual.float(), expected.float(), dim=-1
    ).min() > 0.995
    torch.testing.assert_close(
        actual.float().norm(), expected.float().norm(), rtol=0.02, atol=0
    )


def test_wide_head_dispatch_preserves_fp8_caches(monkeypatch):
    q = torch.empty(6, 512, 256, dtype=torch.bfloat16)
    k, v = [torch.empty(8, 1, 64, 256, dtype=torch.float8_e4m3fn) for _ in range(2)]
    kernel = Mock(return_value=q)
    monkeypatch.setattr(seg, "can_run_kernel", lambda q: True)
    monkeypatch.setattr(seg, "_wrapped_attention_segmented_cte_wide_head", {2: kernel})
    seg.segmented_attention(
        q, k, v, torch.arange(8).reshape(1, 8), torch.tensor([[0]]), 64, 512
    )
    assert kernel.call_args.kwargs["k_cache"] is k
    assert kernel.call_args.kwargs["v_cache"] is v
    assert not kernel.call_args.kwargs.get("fp8_packed", False)


@pytest.mark.parametrize("explicit", [True, False])
@pytest.mark.parametrize("head_dim", [128, 256])
def test_non_packed_fp8_runner_buckets(head_dim, explicit):
    runner = NeuronModelRunnerV2.__new__(NeuronModelRunnerV2)
    runner.max_num_batched_tokens = 512
    runner.max_num_reqs = 4
    runner.max_model_len = 2048
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(get_head_size=lambda: head_dim),
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        additional_config={
            "neuron_config": {"kv_segment_size_buckets": [512]} if explicit else {}
        },
    )
    v1 = SimpleNamespace(
        vllm_config=runner.vllm_config,
        neuron_config=SimpleNamespace(fp8_packed_kv=False),
    )
    assert NeuronModelRunner._is_non_packed_fp8_kv(v1) == (head_dim == 128)
    if head_dim == 128 and explicit:
        with pytest.raises(ValueError, match="cannot read a non-packed FP8 K cache"):
            runner._build_neuron_config()
    else:
        assert runner._build_neuron_config().kv_segment_size_buckets == (
            [512] if head_dim == 256 else None
        )
