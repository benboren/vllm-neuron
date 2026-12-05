# SPDX-License-Identifier: Apache-2.0
import ml_dtypes
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from nki.simulator import simulate_kernel
from test_deltanet_conv_and_recurrent_inplace import reference

from vllm_neuron.nki.deltanet.decode_spec_verify_inplace import (
    deltanet_spec_verify_inplace,
)


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize(
    "batch,grid,steps",
    [(b, g, s) for b, g in [(1, 1), (4, 1), (2, 2), (4, 2)] for s in (2, 4)]
    + [(4, 2, 6)],
)
def test_verify(batch, grid, steps, fast):
    run_verify(batch, grid, steps, fast, slots=6, rotate_pool=False)


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("batch", [1, 4])
def test_verify_slot_rotation(batch, fast):
    run_verify(batch, 2, 6, fast, slots=16, rotate_pool=True)


def run_verify(batch, grid, steps, fast, slots, rotate_pool):
    gen = torch.Generator().manual_seed(103)
    bf = torch.bfloat16

    def rand(*shape, dtype=bf):
        return torch.randn(shape, generator=gen).to(dtype)

    hk, hv = 4, 12
    channels = (2 * hk + hv) * 128
    ids = torch.tensor([4, 1, 5, 0][:batch])
    x = {
        "conv_state": rand(slots, channels, steps + 2),
        "state_buf": rand(slots, steps, hv, 128, 128),
        "conv_weight": rand(channels, 4),
        "a_log": rand(hv, 1, dtype=torch.float32),
        "dt_bias": rand(hv, 1, dtype=torch.float32),
        "norm_weight": rand(1, 128, dtype=torch.float32),
        "slot": ids.int()[:, None],
        "identity": torch.eye(128),
    }
    history = x["conv_state"].clone()
    states = x["state_buf"].clone()
    rounds = [[0] * 4, [0, 2, 3, 1], [3, 0, 1, 2]]
    if steps == 6:
        rounds[-1] = [5, 4, 1, 2]
    if rotate_pool:
        rounds = [[0, 5, 2, 4], [3, 1, 5, 0], [4, 2, 0, 3], [1, 0, 4, 5]]
        rotations = [[14, 1, 9, 5], [5, 14, 1, 9], [9, 3, 5, 12], [12, 1, 14, 3]]
        if batch == 1:
            rotations = [[14], [14], [3], [14]]
    for turn, columns in enumerate(rounds):
        ids = torch.tensor(rotations[turn][:batch]) if rotate_pool else ids.roll(1)
        unused = ~torch.isin(torch.arange(slots), ids)
        untouched = x["state_buf"][unused].clone()
        x["slot"] = ids.int()[:, None]
        col = torch.tensor(columns[:batch]) % steps
        x.update(
            qkvz=rand(batch, steps, channels + hv * 128),
            a=rand(batch, steps, hv, dtype=torch.float32 if fast else bf),
            b=rand(batch, steps, hv),
            prev_col=col.int()[:, None],
        )
        state = states[:, 0].clone()
        state[ids] = states[ids, col]
        taps = history[:, :, :3].clone()
        for row, idx in enumerate(ids):
            taps[idx] = history[idx, :, col[row] : col[row] + 3]
        expected = []
        for step in range(steps):
            token = dict(x, **{name: x[name][:, step] for name in ("qkvz", "a", "b")})
            expected.append(reference(token, taps, state, hk, 1e-6))
            history[ids, :, step : step + 3] = taps[ids]
            states[ids, step] = state[ids]
        arrays = {
            k: v.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
            if v.dtype == bf
            else v.numpy()
            for k, v in x.items()
        }
        out, conv, checkpoints = simulate_kernel(
            deltanet_spec_verify_inplace.func,
            (),
            dict(arrays, Hk=hk, fast_bf16=fast),
            lnc=grid,
            target="trn2",
        )

        def bf_tensor(arr):
            return torch.from_numpy(arr.view(np.uint16)).view(bf)

        assert torch.equal(
            bf_tensor(conv).view(torch.uint16), history.view(torch.uint16)
        )
        assert torch.equal(x["conv_state"], history)
        assert torch.equal(bf_tensor(checkpoints), x["state_buf"])
        assert torch.equal(
            x["state_buf"][unused].view(torch.uint16), untouched.view(torch.uint16)
        )
        for actual, golden in [
            (bf_tensor(out), torch.stack(expected, 1)),
            (x["state_buf"][ids], states[ids]),
        ]:
            assert actual.shape == golden.shape and actual.dtype == golden.dtype
            actual, golden = actual.float().flatten(2), golden.float().flatten(2)
            threshold = 0.99999 if batch == 1 and grid == 2 else 0.9999
            assert (
                F.cosine_similarity(actual.double(), golden.double(), dim=-1).min()
                >= threshold
            )
            assert ((actual - golden).norm(dim=-1) / golden.norm(dim=-1)).max() < 0.015
