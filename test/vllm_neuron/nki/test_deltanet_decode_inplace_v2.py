# SPDX-License-Identifier: Apache-2.0
"""CPU simulator checks for DeltaNet decode and slot-indexed convolution."""

import os

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    os.getenv("NKI_SIMULATOR") != "1", reason="requires the CPU NKI simulator"
)


def simulate(kernel, grid, **inputs):
    from libtorch_neuronx_lite.nki.nki_cpu_sim import simulate_nki_kernel

    return simulate_nki_kernel(getattr(kernel, "func", kernel), grid, inputs)


def slots(batch):
    return torch.arange(2 * batch - 1, 0, -2, dtype=torch.int32).view(batch, 1)


@pytest.mark.parametrize("batch", [1, 4, 5, 6, 23])
@pytest.mark.parametrize("grid", [1, 2])
@pytest.mark.parametrize("fast", [False, True])
def test_decode(batch, grid, fast):
    from vllm_neuron.nki.deltanet.decode_inplace import deltanet_decode_inplace_v2

    check_decode(deltanet_decode_inplace_v2, batch, grid, fast)


@pytest.mark.parametrize("batch", [4, 6])
def test_batch_sharded_fast_decode(batch):
    from vllm_neuron.nki.deltanet.decode_inplace import deltanet_decode_inplace

    check_decode(deltanet_decode_inplace, batch, 2, True)


def check_decode(kernel, batch, grid, fast):
    gen = torch.Generator().manual_seed(31)
    hv, dim = 12, 128
    pairs = batch * hv

    def rand(*shape):
        return torch.randn(shape, generator=gen).bfloat16()

    x = {name: rand(pairs, dim) for name in ("query", "key", "value", "z")}
    x.update({name: rand(pairs, 1) for name in ("a", "b")})
    for name in ("a_log", "dt_bias"):
        x[name] = torch.randn((pairs, 1), generator=gen)
    weight = rand(1, dim)
    state = rand(2 * batch, hv, dim, dim)
    original = state.clone()
    slot = slots(batch)
    ids = slot.flatten().long()
    q = F.normalize(x["query"].float()) * dim**-0.5
    k = F.normalize(x["key"].float())
    decay = (-x["a_log"].exp() * F.softplus(x["a"].float() + x["dt_bias"])).exp()
    s = state[ids].float().reshape(pairs, dim, dim) * decay.unsqueeze(-1)
    delta = (x["value"].float() - (s * k.unsqueeze(-1)).sum(1)) * x["b"].float().sigmoid()
    s += k.unsqueeze(-1) * delta.unsqueeze(1)
    o = (s * q.unsqueeze(-1)).sum(1)
    ref = o * torch.rsqrt(o.square().mean(1, keepdim=True) + 1e-6) * weight * F.silu(x["z"].float())
    out, updated = simulate(kernel, grid, **x, norm_weight=weight,
                            identity=torch.eye(dim), slot=slot, state_buf=state, fast_bf16=fast)
    for actual, expected in [(out, ref), (updated[ids], s.reshape(batch, hv, dim, dim))]:
        assert actual.shape == expected.shape and actual.dtype == torch.bfloat16
        error = (actual.float() - expected.bfloat16().float()).norm() / expected.norm()
        assert error < (0.006 if fast else 0.001)
    assert torch.equal(updated[::2], original[::2])
    assert torch.equal(updated, state)


@pytest.mark.parametrize("channels", [512, 2560])
@pytest.mark.parametrize("batch,grid,duplicate", [
    (1, 1, False), (5, 1, True), (2, 2, False), (4, 2, False),
    (6, 2, False), (4, 2, True), (6, 2, True),
])
def test_convolution(batch, grid, channels, duplicate):
    from vllm_neuron.nki.deltanet.decode_conv_inplace import deltanet_conv_decode_inplace

    gen = torch.Generator().manual_seed(57)
    x = torch.randn(batch, channels, generator=gen).bfloat16()
    w = torch.randn(channels, 4, generator=gen).bfloat16()
    state = torch.randn(2 * batch, channels, 3, generator=gen).bfloat16()
    expected = state.clone()
    slot = slots(batch)
    if duplicate:
        slot[-1] = slot[-2]
    ref = []
    for r, idx in enumerate(slot.flatten().tolist()):
        window = torch.cat((expected[idx], x[r, :, None]), dim=1)
        ref.append(F.silu((window.float() * w.float()).sum(1)).bfloat16())
        expected[idx] = window[:, 1:]
    out, updated = simulate(deltanet_conv_decode_inplace, grid, qkv=x, conv_weight=w,
                            slot=slot, conv_state=state)
    torch.testing.assert_close(out, torch.stack(ref), atol=0, rtol=0)
    assert torch.equal(updated, expected)
    assert torch.equal(state, expected)
