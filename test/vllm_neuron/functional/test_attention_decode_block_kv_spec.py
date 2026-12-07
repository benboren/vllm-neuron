# SPDX-License-Identifier: Apache-2.0
from importlib import import_module

import ml_dtypes
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from nki.simulator import simulate_kernel
from nkilib.core.attention.attention_tkg_utils import (
    resize_cache_block_len_for_attention_tkg_kernel,
)

attn = import_module("vllm_neuron.functional.attention.attention_decode_block_kv")


@pytest.mark.parametrize("steps", [1, 2, 4, 5, 6, 7, 8, 9])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("simulate", [False, True])
def test_spec_attention(steps, dtype, simulate, monkeypatch):
    B, H, d, length = 4, 6, 256, 64
    gen = torch.Generator().manual_seed(28)

    def rand(*shape):
        return torch.randn(shape, generator=gen).bfloat16()

    q = rand(B, H, steps, d)
    ka, va = rand(2, B, steps, d).to(dtype)
    table = torch.arange(1, 2 * B + 1).reshape(2, B).T.contiguous().int()
    prior = torch.tensor([0, 7, 64, 93])
    pos = prior[:, None] + torch.arange(steps)
    kc, vc = rand(2, 1 + 2 * B, length, d)
    refs = []
    for row in range(B):
        pages = table[row].long()
        mask = torch.arange(2 * length).reshape(2, length) >= prior[row]
        for cache in (kc, vc):
            cache[pages] = cache[pages].masked_fill(mask[..., None], 96.0)
        k, v = [
            cache[pages].flatten(0, 1)[: prior[row]].to(dtype).float()
            for cache in (kc, vc)
        ]
        refs.append(
            torch.stack(
                [
                    F.scaled_dot_product_attention(
                        q[row, :, step : step + 1].float(),
                        torch.cat((k, ka[row, : step + 1].float()))[None],
                        torch.cat((v, va[row, : step + 1].float()))[None],
                    ).flatten()
                    for step in range(steps)
                ]
            )
        )
    if simulate:
        grid = 2 if steps in (4, 7, 8, 9) else 1

        def launch(*args):
            arrays = []
            for x in args:
                if x.dtype == torch.bfloat16:
                    arrays.append(x.view(torch.uint16).numpy().view(ml_dtypes.bfloat16))
                elif x.dtype == torch.float8_e4m3fn:
                    arrays.append(
                        x.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
                    )
                else:
                    arrays.append(x.numpy())
            res = simulate_kernel(
                attn._attention_decode_block_kv_kernel.func,
                tuple(arrays),
                {},
                lnc=grid,
                target="trn3" if dtype == torch.float8_e4m3fn else "trn2",
            )
            return torch.from_numpy(res.view(np.uint16)).view(torch.bfloat16)

        monkeypatch.setattr(
            attn, "can_use_attention_decode_block_kv", lambda *args: True
        )
        monkeypatch.setattr(attn, "get_logical_nc_config", lambda: grid)
        monkeypatch.setattr(attn, "wrap_nki", lambda kernel: {grid: launch})
    if steps == 1:
        q, ka, va, pos = q.squeeze(2), ka[:, 0], va[:, 0], pos[:, 0]
    out = attn.attention_decode_block_kv(
        q, ka, va, kc.to(dtype), vc.to(dtype), table, pos, d**-0.5
    )
    ref = torch.stack(refs)
    if steps == 1:
        ref = ref[:, 0]
    torch.testing.assert_close(
        out.float(), ref, atol=0.018 if simulate else 0.008, rtol=0.01
    )


def test_block_boundary_before_and_after_cache_write():
    table = torch.tensor([[2, 4, 0, -1]])
    previous = attn.kernel_block_table(table, torch.tensor([64]), 64)
    verify = attn.kernel_block_table(table, torch.tensor([[64, 65]]), 64)
    assert previous.tolist() == [[2, 4, -1, -1]]
    assert verify[0, 0] == 2
    assert (verify[0, 1:] == -1).all()


@pytest.mark.parametrize("nb", [256, 512, 1024, 2048])
@pytest.mark.parametrize("steps", [4, 5, 7])
def test_full_tiles_preserve_cache_block_length(nb, steps, monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    table = torch.ones(4, nb, dtype=torch.int32)
    positions = torch.arange(steps).expand(4, -1)
    padded = attn.kernel_block_table(table, positions, 64)
    assert padded.shape == table.shape
    resize = resize_cache_block_len_for_attention_tkg_kernel(
        num_blocks_per_batch=padded.shape[1],
        block_len=64,
        lnc=2,
        p_max=128,
        bs=4,
        q_head=6,
        s_active=steps,
    )
    assert resize == (64, 1)


@pytest.mark.parametrize("nb,width", [(2, 4), (4, 8), (8, 12), (260, 264)])
def test_partial_tiles_reserve_overlay_space(nb, width, monkeypatch):
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    table = torch.arange(1, nb + 1)[None]
    positions = nb * 64 + torch.arange(4)[None]
    padded = attn.kernel_block_table(table, positions, 64)
    assert padded.shape == (1, width)
    assert torch.equal(padded[:, :nb], table)
    assert (padded[:, nb:] == -1).all()


def test_full_tile_overlay_boundary(monkeypatch):
    monkeypatch.setattr(attn, "can_use_attention_decode_block_kv", lambda *args: False)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    prior = [0, 7, 16378, 16380]
    nb, length, steps, d = 256, 64, 4, 8
    gen = torch.Generator().manual_seed(28)
    q = torch.randn(4, 1, steps, d, generator=gen).bfloat16()
    ka, va = torch.randn(2, 4, steps, d, generator=gen).bfloat16()
    kc, vc = torch.randn(2, nb + 1, length, d, generator=gen).bfloat16()
    table = torch.arange(1, nb + 1).expand(4, -1)
    positions = torch.tensor(prior)[:, None] + torch.arange(steps)
    decode = torch.compile(attn.attention_decode_block_kv, backend="eager", fullgraph=True)
    out = decode(q, ka, va, kc, vc, table, positions, d**-0.5)
    for row, n in enumerate(prior):
        for step in range(steps):
            k = torch.cat((kc[1:].reshape(-1, d)[:n], ka[row, : step + 1]))
            v = torch.cat((vc[1:].reshape(-1, d)[:n], va[row, : step + 1]))
            ref = F.scaled_dot_product_attention(
                q[row, 0, step : step + 1].float(), k.float(), v.float()
            )
            torch.testing.assert_close(
                out[row, step], ref[0].bfloat16(), atol=0, rtol=0
            )


def test_can_use_dynamic_fa(monkeypatch):
    flag = "VLLM_NEURON_ATTN_TKG_DYNAMIC_FA"
    monkeypatch.delenv(flag, raising=False)
    assert not attn._can_use_dynamic_fa(512, 64, 2)
    monkeypatch.setenv(flag, "1")
    for nb in (512, 1024, 2048):
        assert attn._can_use_dynamic_fa(nb, 64, 2)
    for nb in (2, 4, 8, 256, 513):
        assert not attn._can_use_dynamic_fa(nb, 64, 2)
    assert not attn._can_use_dynamic_fa(384, 128, 2)
    assert not attn._can_use_dynamic_fa(768, 32, 2)
    monkeypatch.setenv(flag, "0")
    assert not attn._can_use_dynamic_fa(512, 64, 2)


@pytest.mark.parametrize("mode", ["1", "b4"])
def test_selective_dynamic_fa(mode, monkeypatch):
    flag = "VLLM_NEURON_ATTN_TKG_DYNAMIC_FA"
    monkeypatch.setenv(flag, mode)
    if mode == "1":
        monkeypatch.setenv(flag + "_MIN_BATCH", "4")
    monkeypatch.setenv(flag + "_MIN_CTX", "49152")
    for nb in (512, 768, 2048):
        for batch in (None, 1, 2, 3, 4, 5):
            expected = batch is not None and batch >= 4 and nb >= 768
            assert attn._can_use_dynamic_fa(nb, 64, 2, batch) == expected


@pytest.mark.parametrize("dynamic", [True, False])
def test_compiled_kernel_dispatch(dynamic, monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_ATTN_TKG_DYNAMIC_FA", "1" if dynamic else "0")
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    monkeypatch.setattr(attn, "can_use_attention_decode_block_kv", lambda *args: True)
    B, S, nb, length = 2, 6, 2048, 64

    def static_launch(q, ka, va, kc, vc, mask, pos, table):
        return pos.reshape(B, 1, 1, S)

    def dynamic_launch(q, ka, va, kc, vc, mask, pos, table, max_ctx):
        assert max_ctx.shape == (1,) and max_ctx.dtype == torch.int32
        return max_ctx.expand(B, 1, 1, S)

    def wrap(kernel):
        if dynamic:
            assert kernel is attn._attention_decode_block_kv_dynamic_kernel
            return {2: dynamic_launch}
        assert kernel is attn._attention_decode_block_kv_kernel
        return {2: static_launch}

    monkeypatch.setattr(attn, "wrap_nki", wrap)

    @torch.compile(backend="eager", fullgraph=True)
    def decode(*args):
        return attn.attention_decode_block_kv(*args)

    q = torch.zeros(B, 1, S, 1, dtype=torch.bfloat16)
    active = q[:, 0]
    cache = torch.zeros(2, length, 1, dtype=q.dtype)
    table = torch.ones(B, nb, dtype=torch.int32)
    for p0 in (0, 1, 8191, 8192, 8193, 16383, 16384, 16385, 32767, 32768,
               32769, 65535, 65536, 131060, nb * length - S):
        pos = torch.tensor([0, p0])[:, None] + torch.arange(S)
        out = decode(q, active, active, cache, cache, table, pos, 1.0)
        if dynamic:
            mcl = out[0, 0, 0].item()
            assert mcl == min(p0 + S - 1 + S + 2, nb * length)
            assert (((mcl >> 1) + 8191) >> 13) * 16384 >= p0 + S
        else:
            torch.testing.assert_close(out.squeeze(-1), pos.float())


def test_b2_64k_dynamic_fa_override(monkeypatch):
    flag = "VLLM_NEURON_ATTN_TKG_DYNAMIC_FA"
    monkeypatch.setenv(flag, "1")
    monkeypatch.setenv(flag + "_MIN_BATCH", "4")
    monkeypatch.setenv(flag + "_MIN_CTX", "32768")
    monkeypatch.setenv(flag + "_B2_64K", "1")
    for batch in (1, 2, 4):
        for ctx in (16384, 32768, 65536, 131072):
            expected = (batch == 4 and ctx >= 32768) or (batch, ctx) == (2, 65536)
            assert attn._can_use_dynamic_fa(ctx // 64, 64, 2, batch) == expected
    monkeypatch.setenv(flag, "0")
    assert not attn._can_use_dynamic_fa(1024, 64, 2, 2)


@pytest.mark.parametrize("steps", [0, 10])
def test_rejects_unvalidated_verify_width(steps):
    q = torch.zeros(1, 6, steps, 256, dtype=torch.bfloat16)
    cache = torch.zeros(2, 64, 256, dtype=q.dtype)
    assert not attn.can_use_attention_decode_block_kv(q, cache)
    with pytest.raises(ValueError, match="1 <= S <= 9"):
        attn.attention_decode_block_kv(q, q[:, 0], q[:, 0], cache, cache, None, None, 1.0)
