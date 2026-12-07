# SPDX-License-Identifier: Apache-2.0
"""Depthwise single-token convolution with a slot-indexed history buffer."""

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def deltanet_conv_decode_inplace(qkv, conv_weight, conv_state, slot, revision=1):
    B, C = qkv.shape
    K = conv_weight.shape[1]
    assert conv_weight.shape[0] == C and conv_state.shape[1:] == (C, K - 1)
    assert slot.shape == (B, 1) and 0 < B <= 128 and K >= 2
    n_prog = nl.num_programs(axes=0)
    assert B % n_prog == 0
    rows = B // n_prog
    b0 = nl.program_id(axis=0) * rows
    n_tiles = C // 128
    assert C % 128 == 0 and 0 < n_tiles <= 128
    taps = K - 1
    out = nl.ndarray((B, C), dtype=qkv.dtype, buffer=nl.shared_hbm)
    slots = nl.ndarray((1, rows), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slots, src=slot.ap(pattern=[[1, 1], [1, rows]], offset=b0))

    # Partition by channel within a tile, with taps adjacent on the free axis.
    w = nl.ndarray((128, n_tiles * K), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w, src=conv_weight.ap(pattern=[[K, 128], [128 * K, n_tiles], [1, K]]))
    row_pattern = [[128, n_tiles], [1, 128]]
    history_pattern = [[taps, 128], [128 * taps, n_tiles], [1, taps]]
    for r in nl.static_range(rows):
        offset = (b0 + r) * C
        x = nl.ndarray((n_tiles, 128), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=qkv.ap(pattern=row_pattern, offset=offset))
        xt_ps = nl.ndarray((128, n_tiles), dtype=qkv.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=xt_ps, data=x)
        xt = nl.ndarray((128, n_tiles), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=xt, src=xt_ps)

        history = conv_state.ap(pattern=history_pattern, offset=0,
                                scalar_offset=slots[0:1, r:r+1], indirect_dim=0)
        old = nl.ndarray((128, n_tiles * taps), dtype=conv_state.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=old, src=history, dge_mode=nisa.dge_mode.hwdge)
        acc = nl.ndarray((128, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=acc, data1=old[:, ::taps], data2=w[:, ::K], op=nl.multiply)
        updated = nl.ndarray((128, n_tiles * taps), dtype=conv_state.dtype, buffer=nl.sbuf)
        for j in nl.static_range(1, K):
            if j == taps:
                sample = xt
            else:
                sample = old[:, j::taps]
            nisa.tensor_copy(dst=updated[:, j-1::taps], src=sample)
            term = nl.ndarray((128, n_tiles), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=term, data1=sample, data2=w[:, j::K], op=nl.multiply)
            nisa.tensor_tensor(dst=acc, data1=acc, data2=term, op=nl.add)
        nisa.dma_copy(dst=history, src=updated, dge_mode=nisa.dge_mode.hwdge)

        y = nl.ndarray((128, n_tiles), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.activation(dst=y, op=nl.silu, data=acc, scale=1.0)
        yt_ps = nl.ndarray((n_tiles, 128), dtype=qkv.dtype, buffer=nl.psum)
        nisa.nc_transpose(dst=yt_ps, data=y)
        yt = nl.ndarray((n_tiles, 128), dtype=qkv.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=yt, src=yt_ps)
        nisa.dma_copy(dst=out.ap(pattern=row_pattern, offset=offset), src=yt)
    return out, conv_state
