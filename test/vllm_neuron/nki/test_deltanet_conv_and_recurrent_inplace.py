# SPDX-License-Identifier: Apache-2.0
"""CPU simulation against an independent, slot-indexed PyTorch recurrence."""

import ml_dtypes
import numpy as np
import pytest
import torch
import torch.nn.functional as F


def simulate(inputs, grid, fast, hk, eps):
    from nki.simulator import simulate_kernel

    from vllm_neuron.nki.deltanet.decode_conv_and_recurrent_inplace import (
        deltanet_conv_and_decode_inplace,
    )

    # Share the backing storage so the tests also observe in-place writes.
    arrays = {
        k: x.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if x.dtype == torch.bfloat16
        else x.numpy()
        for k, x in inputs.items()
    }
    result = simulate_kernel(
        deltanet_conv_and_decode_inplace.func,
        (),
        dict(arrays, Hk=hk, norm_eps=eps, fast_bf16=fast),
        lnc=grid,
        target="trn2",
    )
    return tuple(
        torch.from_numpy(x.view(np.uint16)).view(torch.bfloat16)
        if x.dtype == ml_dtypes.bfloat16
        else torch.from_numpy(x)
        for x in result
    )


def reference(x, history, state, hk, eps):
    ids = x["slot"].flatten().long()
    hv = state.shape[1]
    raw, z = x["qkvz"].split([history.size(1), hv * 128], -1)
    window = torch.cat((history[ids], raw.unsqueeze(-1)), -1)
    history[ids] = window[:, :, 1:]
    conv = F.silu((window.float() * x["conv_weight"].float()).sum(-1)).to(raw.dtype)
    q, k, v = conv.float().reshape(len(ids), -1, 128).split([hk, hk, hv], 1)
    q = (q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-12)).repeat_interleave(
        hv // hk, 1
    ) * 128**-0.5
    k = (k * torch.rsqrt(k.square().sum(-1, keepdim=True) + 1e-12)).repeat_interleave(
        hv // hk, 1
    )
    decay = (
        -x["a_log"].flatten().exp()
        * F.softplus(x["a"].float() + x["dt_bias"].flatten())
    ).exp()
    s = state[ids].float() * decay[:, :, None, None]
    delta = (v - (s * k.unsqueeze(-1)).sum(-2)) * x["b"].float().sigmoid().unsqueeze(-1)
    s += k.unsqueeze(-1) * delta.unsqueeze(-2)
    state[ids] = s.to(state.dtype)
    o = (q.unsqueeze(-1) * s).sum(-2)
    gated = o * torch.rsqrt(o.square().mean(-1, keepdim=True) + eps) * x["norm_weight"]
    return (gated.flatten(1) * F.silu(z.float())).to(raw.dtype)


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize(
    "batch,grid,steps",
    [
        (2, 2, 1),
        (4, 2, 1),
        (6, 2, 1),
        (1, 1, 1),
        (4, 1, 1),
        (4, 2, 16),
        (11, 1, 1),  # Eleven rows cross the 128-pair tile boundary.
    ],
)
def test_fused_decode(batch, grid, steps, fast):
    gen = torch.Generator().manual_seed(37)

    def rand(*shape, dtype=torch.float32):
        return torch.randn(shape, generator=gen).to(dtype)

    hk, hv = 4, 12
    channels = (2 * hk + hv) * 128
    size = 3 if batch == 6 else 4
    bf = torch.bfloat16
    dtype = torch.float32 if batch in (1, 6) else bf
    ids = torch.tensor([7, 2, 11, 0, 9, 5, 10, 8, 1, 3, 4][:batch])
    unused = torch.ones(12, dtype=torch.bool)
    unused[ids] = False
    eps = 3e-6
    x = dict(
        conv_state=rand(12, channels, size - 1, dtype=bf),
        state_buf=rand(12, hv, 128, 128, dtype=dtype),
        conv_weight=rand(channels, size, dtype=dtype),
        a_log=rand(hv, 1),
        dt_bias=rand(hv, 1),
        norm_weight=rand(1, 128),
        slot=ids.int().view(-1, 1),
        identity=torch.eye(128),
    )
    history = x["conv_state"].clone()
    state = x["state_buf"].clone()
    for _ in range(steps):
        x.update(
            qkvz=rand(batch, channels + hv * 128, dtype=bf),
            a=rand(batch, hv, dtype=dtype),
            b=rand(batch, hv, dtype=dtype),
        )
        expected = reference(x, history, state, hk, eps)
        out, conv, updated = simulate(x, grid, fast, hk, eps)
        assert torch.equal(conv, history) and torch.equal(x["conv_state"], history)
        assert torch.equal(updated, x["state_buf"])
        assert torch.equal(updated[unused], state[unused])
        for actual, ref in [(out, expected), (updated[ids], state[ids])]:
            assert actual.shape == ref.shape and actual.dtype == ref.dtype
            actual, ref = actual.float().flatten(1), ref.float().flatten(1)
            assert torch.all(F.cosine_similarity(actual, ref) > 0.9999)
            error = (actual - ref).norm(dim=1) / ref.norm(dim=1)
            tolerance = 0.012 if steps > 1 else (0.006 if fast else 0.001)
            assert torch.all(error < tolerance)
