# SPDX-License-Identifier: Apache-2.0
"""Fused speculative Qwen DeltaNet convolution and recurrent update."""

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def _align_heads(dst, src, start):
    """Move consecutive source heads to partitions starting at zero."""
    count = dst.shape[0]
    for first in nl.static_range(0, count, 32):
        size = min(32, count - first)
        begin = start + first
        for quadrant in nl.static_range(begin // 32, (begin + size - 1) // 32 + 1):
            mask = [
                (begin + i) % 32 if i < size and (begin + i) // 32 == quadrant else 255
                for i in range(32)
            ]
            nisa.nc_stream_shuffle(
                dst=dst[first : first + size, :],
                src=src[quadrant * 32 : min(src.shape[0], (quadrant + 1) * 32), :],
                shuffle_mask=mask,
            )


@nki.jit
def deltanet_spec_verify_inplace(
    qkvz: nl.ndarray,
    a: nl.ndarray,
    b: nl.ndarray,
    conv_weight: nl.ndarray,
    conv_state: nl.ndarray,
    a_log: nl.ndarray,
    dt_bias: nl.ndarray,
    norm_weight: nl.ndarray,
    state_buf: nl.ndarray,
    slot: nl.ndarray,
    prev_col: nl.ndarray,
    identity: nl.ndarray,
    Hk: int = 4,
    norm_eps: float = 1e-6,
    fast_bf16: bool = True,
    revision: int = 5,
) -> tuple[nl.ndarray, nl.ndarray, nl.ndarray]:
    """Verify [B, S, width] projections and return [B, S, Hv * V] gated outputs.

    Each row owns a distinct slot. prev_col selects both the initial recurrent
    checkpoint and the first of three history taps. On return, column m - 1
    holds the recurrent checkpoint and starts the tap window for m accepted
    tokens. Both state pools alias the caller's buffers.
    """
    DIM = P_MAX = 128
    B, S, width = qkvz.shape
    N, checkpoints, Hv, K, V = state_buf.shape
    assert checkpoints == S and S >= 1
    heads = 2 * Hk + Hv
    C = heads * DIM
    kernel_size = conv_weight.shape[1]
    taps = kernel_size - 1
    assert Hk > 0 and Hv > 0 and Hv % Hk == 0 and heads <= P_MAX
    assert width == C + Hv * V and K == V == DIM
    assert conv_weight.shape == (C, kernel_size) and taps == 3
    assert conv_state.shape == (
        N,
        C,
        taps + S - 1,
    ) and slot.shape == prev_col.shape == (B, 1)
    assert a.shape == b.shape == (B, S, Hv) and a_log.shape == dt_bias.shape == (Hv, 1)
    assert norm_weight.shape == (1, V) and identity.shape == (DIM, DIM)
    group = Hv // Hk
    n_prog = nl.num_programs(axes=0)
    pid = nl.program_id(axis=0)
    if B >= n_prog and B % n_prog == 0:
        rows = B // n_prog
        b0 = pid * rows
        P, H, v0 = Hv, Hk, 0
        segments = [(0, 0, heads)]
    else:
        assert B == 1 and Hk % n_prog == 0 and Hv % n_prog == 0, (
            "Grid must divide the batch or, for B=1, both head counts"
        )
        rows, b0 = 1, 0
        P, H = Hv // n_prog, Hk // n_prog
        v0 = pid * P
        # Pack this program's Q, K, V segments into consecutive SBUF partitions.
        segments = [(0, pid * H, H), (H, Hk + pid * H, H), (2 * H, 2 * Hk + v0, P)]
        heads = 2 * H + P
    out = nl.ndarray((B, S, Hv * V), dtype=qkvz.dtype, buffer=nl.shared_hbm)
    columns = 2 if fast_bf16 else 4
    flat_state = state_buf.reshape((N * S, Hv, K, V))
    row_pat = [[V, K], [K * V, P], [1, V]]
    length = taps + S - 1
    w = nl.ndarray((heads, DIM * kernel_size), dtype=nl.float32, buffer=nl.sbuf)
    for local, start, count in segments:
        nisa.dma_copy(
            dst=w[local : local + count, :],
            src=conv_weight.ap(
                pattern=[[DIM * kernel_size, count], [1, DIM * kernel_size]],
                offset=start * DIM * kernel_size,
            ),
        )
    head_params = nl.ndarray((P, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=head_params[:, 0:1], src=a_log[v0 : v0 + P, :])
    nisa.dma_copy(dst=head_params[:, 1:2], src=dt_bias[v0 : v0 + P, :])
    exp_a = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=exp_a, op=nl.exp, data=head_params[:, :1])
    ident = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ident, src=identity[0:P_MAX, 0:P_MAX])
    w_rows = nl.ndarray((P, V), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=w_rows, src=norm_weight.ap(pattern=[[0, P], [1, V]], offset=0))
    rms_epsilon = nl.ndarray((P, 1), nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=rms_epsilon, value=norm_eps, engine=nisa.vector_engine)

    # Prepare gates and projections for every token assigned to this core.
    grouped_outer = fast_bf16 and group * V <= 512 and P <= 32
    tokens = rows * S
    gate_pattern = [[1, P], [Hv, tokens]]
    a_all = nl.ndarray((P, tokens), nl.float32, buffer=nl.sbuf)
    b_all = nl.ndarray((P, tokens), nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=a_all, src=a.ap(pattern=gate_pattern, offset=b0 * S * Hv + v0))
    nisa.dma_copy(dst=b_all, src=b.ap(pattern=gate_pattern, offset=b0 * S * Hv + v0))
    softplus = nl.ndarray((P, tokens), nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=softplus, op=nl.softplus, data=a_all, bias=head_params[:, 1:2])
    g = nl.ndarray((P, tokens), nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(
        dst=g,
        data=softplus,
        op0=nl.multiply,
        operand0=exp_a,
        op1=nl.multiply,
        operand1=-1.0,
    )
    eg_all = nl.ndarray((P, tokens), nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=eg_all, op=nl.exp, data=g)
    beta = nl.ndarray((P, tokens), nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=beta, op=nl.sigmoid, data=b_all)
    neg_beta_all = nl.ndarray((P, tokens), nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=neg_beta_all, data=beta, op0=nl.multiply, operand0=-1.0)

    checkpoint_indices = []
    indices = []
    conv_acc = []
    z_all = []
    for r in nl.static_range(rows):
        row = b0 + r
        slot_id = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        col = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=slot_id, src=slot[row : row + 1, :])
        nisa.dma_copy(dst=col, src=prev_col[row : row + 1, :])
        base = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        index = nl.ndarray((1, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=base, data=slot_id, op0=nl.multiply, operand0=S)
        nisa.tensor_tensor(dst=index, data1=base, data2=col[:1, :], op=nl.add)
        for step in nl.static_range(S):
            checkpoint = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=checkpoint,
                data=base,
                op0=nl.add,
                operand0=step,
                engine=nisa.gpsimd_engine,
            )
            checkpoint_indices.append(checkpoint)
        indices.append(index)
        tap_index = nl.ndarray((1, 1), nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=tap_index, data=slot_id, op0=nl.multiply, operand0=C * length
        )
        nisa.tensor_tensor(dst=tap_index, data1=tap_index, data2=col[:1, :], op=nl.add)
        old = nl.ndarray((heads, DIM, taps), dtype=conv_state.dtype, buffer=nl.sbuf)
        for local, start, count in segments:
            nisa.dma_copy(
                dst=old[local : local + count, :, :],
                src=conv_state.reshape((N * C * length,)).ap(
                    pattern=[[DIM * length, count], [length, DIM], [1, taps]],
                    offset=start * DIM * length,
                    scalar_offset=tap_index,
                    indirect_dim=0,
                ),
                dge_mode=nisa.dge_mode.hwdge,
            )
        window = nl.ndarray(
            (heads, taps + S, DIM), dtype=conv_state.dtype, buffer=nl.sbuf
        )
        nisa.tensor_copy(
            dst=window[:, :taps, :],
            src=old.ap(pattern=[[DIM * taps, heads], [1, taps], [taps, DIM]]),
        )
        for local, start, count in segments:
            nisa.dma_copy(
                dst=window[local : local + count, taps:, :],
                src=qkvz.ap(
                    pattern=[[DIM, count], [width, S], [1, DIM]],
                    offset=row * S * width + start * DIM,
                ),
            )
        packed = nl.ndarray(
            (heads, DIM, length), dtype=conv_state.dtype, buffer=nl.sbuf
        )
        nisa.tensor_copy(
            dst=packed,
            src=window.ap(
                pattern=[[(taps + S) * DIM, heads], [1, DIM], [DIM, length]], offset=DIM
            ),
        )
        for local, start, count in segments:
            nisa.dma_copy(
                dst=conv_state.ap(
                    pattern=[[DIM * length, count], [1, DIM * length]],
                    offset=start * DIM * length,
                    scalar_offset=slot_id,
                    indirect_dim=0,
                ),
                src=packed[local : local + count, :, :],
                dge_mode=nisa.dge_mode.hwdge,
            )
        z = nl.ndarray((P, S, V), dtype=qkvz.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=z,
            src=qkvz.ap(
                pattern=[[V, P], [width, S], [1, V]],
                offset=row * S * width + C + v0 * V,
            ),
        )
        z_all.append(z)
        for j in nl.static_range(kernel_size):
            term = nl.ndarray((heads, S, DIM), nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=term,
                data1=window[:, j : j + S, :],
                data2=w.ap(
                    pattern=[[DIM * kernel_size, heads], [0, S], [kernel_size, DIM]],
                    offset=j,
                ),
                op=nl.multiply,
            )
            if j == 0:
                acc = term
            else:
                nisa.tensor_tensor(dst=acc, data1=acc, data2=term, op=nl.add)
        conv_acc.append(acc)

    silu_z_all = []
    projections = []
    for r in nl.static_range(rows):
        z = nl.ndarray((P, S, V), nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=z, op=nl.silu, data=z_all[r])
        silu_z_all.append(z)
        projected_row = nl.ndarray((heads, S * DIM), qkvz.dtype, buffer=nl.sbuf)
        nisa.activation(
            dst=projected_row, op=nl.silu, data=conv_acc[r].reshape((heads, S * DIM))
        )
        projections.append(projected_row)

    sums = nl.ndarray((2 * H, tokens), nl.float32, buffer=nl.sbuf)
    for r in nl.static_range(rows):
        for step in nl.static_range(S):
            t = r * S + step
            sq = nl.ndarray((2 * H, DIM), nl.float32, buffer=nl.sbuf)
            nisa.activation_reduce(
                dst=sq,
                data=projections[r][: 2 * H, step * DIM : (step + 1) * DIM],
                op=nl.square,
                reduce_op=nl.add,
                reduce_res=sums[:, t : t + 1],
            )
    epsilon = nl.ndarray((2 * H, 1), nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=epsilon, value=1e-12)
    inv = nl.ndarray((2 * H, tokens), nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=inv, data=sums, op=nl.rsqrt, bias=epsilon)
    qk_scale = nl.ndarray((2 * H, 1), nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=qk_scale, value=1.0)
    nisa.memset(dst=qk_scale[:H, :], value=DIM**-0.5)
    row_values = []
    for r in nl.static_range(rows):
        v = nl.ndarray((P, S * V), dtype=qkvz.dtype, buffer=nl.sbuf)
        _align_heads(v, projections[r], 2 * H)
        row_values.append(v)
    decays = nl.ndarray((1, tokens * P), nl.float32, buffer=nl.sbuf)
    for t in nl.static_range(tokens):
        eg_trans = nl.ndarray((1, P), nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=eg_trans, data=eg_all[:, t : t + 1])
        nisa.tensor_copy(dst=decays[:, t * P : (t + 1) * P], src=eg_trans)
    state_decays = nl.ndarray((DIM, tokens * P), nl.float32, buffer=nl.sbuf)
    for first in nl.static_range(0, DIM, 32):
        nisa.nc_stream_shuffle(
            dst=state_decays[first : first + 32, :], src=decays, shuffle_mask=[0] * 32
        )
    if grouped_outer:
        keys = nl.ndarray((H, tokens * DIM), nl.bfloat16, buffer=nl.sbuf)
    prepared = []
    high_keys = []
    low_keys = []
    for t in nl.static_range(tokens):
        r, step = t // S, t % S
        v_in = row_values[r][:, step * V : (step + 1) * V]
        qk_norm = nl.ndarray((2 * H, DIM), nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=qk_norm,
            data=projections[r][: 2 * H, step * DIM : (step + 1) * DIM],
            op0=nl.multiply,
            operand0=inv[:, t : t + 1],
            op1=nl.multiply,
            operand1=qk_scale,
        )
        qn = qk_norm[:H, :]
        kn = nl.ndarray((H, DIM), nl.float32, buffer=nl.sbuf)
        _align_heads(kn, qk_norm, H)
        # Column layouts of k and q for the Tensor Engine (k on the partitions).
        # Each pair contributes k and q, with a residual column each in compensated mode.
        if fast_bf16:
            trans = nl.ndarray((DIM, 2 * H), nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=trans, data=qk_norm)
            kq_unique = nl.ndarray((DIM, 2 * H), nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=kq_unique, src=trans)
        else:
            kt_ps = nl.ndarray((DIM, H), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=kt_ps, data=kn)
            qt_ps = nl.ndarray((DIM, H), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=qt_ps, data=qn)
            kq_unique = nl.ndarray((DIM, 4 * H), nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(
                dst=kq_unique[0:DIM, 0 : 4 * H : 4],
                src=kt_ps,
                engine=nisa.vector_engine,
            )
            nisa.tensor_tensor(
                dst=kq_unique[0:DIM, 1 : 4 * H : 4],
                data1=kt_ps,
                data2=kq_unique[0:DIM, 0 : 4 * H : 4],
                op=nl.subtract,
                engine=nisa.vector_engine,
            )
            nisa.tensor_copy(
                dst=kq_unique[0:DIM, 2 : 4 * H : 4],
                src=qt_ps,
                engine=nisa.vector_engine,
            )
            nisa.tensor_tensor(
                dst=kq_unique[0:DIM, 3 : 4 * H : 4],
                data1=qt_ps,
                data2=kq_unique[0:DIM, 2 : 4 * H : 4],
                op=nl.subtract,
                engine=nisa.vector_engine,
            )

        # Repeat normalized heads in SBUF. Adjacent value heads share one key head.
        qk_prod = nl.ndarray((H, DIM), dtype=nl.float32, buffer=nl.sbuf)
        qk_unique = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=qk_prod, data1=qn, data2=kn, op=nl.multiply)
        nisa.tensor_reduce(dst=qk_unique, data=qk_prod, op=nl.add, axis=1)
        qk = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        # Repeat grouped keys and dot products on the Vector Engine.
        if grouped_outer:
            nisa.tensor_copy(dst=keys[:, t * DIM : (t + 1) * DIM], src=kn)
            head_tiles = [(qk_unique, qk)]
        else:
            key_hi = nl.ndarray((H, DIM), nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=key_hi, src=kn)
            repeated_hi = nl.ndarray((P, DIM), nl.bfloat16, buffer=nl.sbuf)
            high_keys.append(repeated_hi)
            head_tiles = [(qk_unique, qk), (key_hi, repeated_hi)]
            if not fast_bf16:
                key_lo = nl.ndarray((H, DIM), nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=key_lo, data1=kn, data2=key_hi, op=nl.subtract)
                repeated_lo = nl.ndarray((P, DIM), nl.bfloat16, buffer=nl.sbuf)
                low_keys.append(repeated_lo)
                head_tiles.append((key_lo, repeated_lo))
        for first in nl.static_range(0, P, 32):
            size = min(32, P - first)
            src_start = first // group // 32 * 32
            mask = [
                (first + i) // group - src_start if i < size else 255 for i in range(32)
            ]
            for src, dst in head_tiles:
                nisa.nc_stream_shuffle(
                    dst=dst[first : first + size, :],
                    src=src[src_start : min(H, src_start + 32), :],
                    shuffle_mask=mask,
                )

        prepared.append((v_in, kq_unique, qk))

    masked_keys = []
    if grouped_outer:
        for kh in nl.static_range(H):
            masked = nl.ndarray((H, tokens * DIM), nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=masked,
                data=keys,
                op0=nl.multiply,
                operand0=ident[:H, kh : kh + 1],
                engine=nisa.scalar_engine,
            )
            masked_keys.append(masked)

    # Interleave independent rows within each step, preserving per-slot checkpoint order.
    outputs = [None] * tokens
    states = []
    for r in nl.static_range(rows):
        index = indices[r]
        sr_buf = [
            nl.ndarray((K, P * V), dtype=state_buf.dtype, buffer=nl.sbuf)
            for _ in range(2)
        ]
        nisa.dma_copy(
            dst=sr_buf[0],
            src=flat_state.ap(
                pattern=row_pat, offset=v0 * K * V, scalar_offset=index, indirect_dim=0
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        states.append(sr_buf)
    for s_step in nl.static_range(S):
        for r in nl.static_range(rows):
            t = r * S + s_step
            sr_buf = states[r]
            sr, sr_out = sr_buf[s_step % 2], sr_buf[(s_step + 1) % 2]
            v_in, kq_t, qk = prepared[t]
            eg_bcast = state_decays[:, t * P : (t + 1) * P]
            eg = eg_all[:, t : t + 1]
            neg_beta = neg_beta_all[:, t : t + 1]
            # Phase 1: S^T k and S^T q of each pair, with v on the partitions.
            p1 = nl.ndarray((DIM, columns * P), dtype=nl.float32, buffer=nl.psum)
            for h in nl.static_range(P):
                if fast_bf16:
                    dst = p1.ap(pattern=[[2 * P, DIM], [P, 2]], offset=h)
                    moving = kq_t.ap(pattern=[[2 * H, DIM], [H, 2]], offset=h // group)
                else:
                    dst = p1[:, columns * h : columns * (h + 1)]
                    moving = kq_t[
                        :, columns * (h // group) : columns * (h // group + 1)
                    ]
                nisa.nc_matmul(
                    dst=dst,
                    stationary=sr[:, h * V : (h + 1) * V],
                    moving=moving,
                    accumulate=False,
                )
            p1_sb = nl.ndarray((DIM, columns * P), nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=p1_sb, src=p1, engine=nisa.vector_engine)
            if fast_bf16:
                qs_t, kvm_t = p1_sb[:, :P], p1_sb[:, P:]
            else:
                kvm_t = nl.ndarray((DIM, P), dtype=nl.float32, buffer=nl.sbuf)
                qs_t = nl.ndarray((DIM, P), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(
                    dst=kvm_t,
                    data1=p1_sb[0:DIM, 0 : 4 * P : 4],
                    data2=p1_sb[0:DIM, 1 : 4 * P : 4],
                    op=nl.add,
                    engine=nisa.vector_engine,
                )
                nisa.tensor_tensor(
                    dst=qs_t,
                    data1=p1_sb[0:DIM, 2 : 4 * P : 4],
                    data2=p1_sb[0:DIM, 3 : 4 * P : 4],
                    op=nl.add,
                    engine=nisa.vector_engine,
                )
            kvm_ps = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=kvm_ps, data=kvm_t)
            qs_ps = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=qs_ps, data=qs_t)

            # delta = (v - e^g * S^T k) * beta
            kvm_scaled = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=kvm_scaled,
                data=kvm_ps,
                op0=nl.multiply,
                operand0=eg,
                engine=nisa.vector_engine,
            )
            kvm_minus_v = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(
                dst=kvm_minus_v,
                data1=kvm_scaled,
                data2=v_in,
                op=nl.subtract,
            )
            delta = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=delta,
                data=kvm_minus_v,
                op0=nl.multiply,
                operand0=neg_beta,
                engine=nisa.vector_engine,
            )

            d_hi = nl.ndarray((P, DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=d_hi, src=delta)
            if not fast_bf16:
                d_lo = nl.ndarray((P, DIM), nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=d_lo, data1=delta, data2=d_hi, op=nl.subtract)

            # Adjacent value heads share a key. Concatenate their deltas so
            # one outer-product matmul updates a whole group of state matrices.
            if grouped_outer:
                grouped_delta = nl.ndarray((H, group * V), nl.bfloat16, buffer=nl.sbuf)
                for gqa in nl.static_range(group):
                    mask = [i * group + gqa if i < H else 255 for i in range(32)]
                    nisa.nc_stream_shuffle(
                        dst=grouped_delta[:, gqa * V : (gqa + 1) * V],
                        src=d_hi,
                        shuffle_mask=mask,
                    )
                for kh in nl.static_range(H):
                    outer_ps = nl.ndarray((DIM, group * V), nl.float32, buffer=nl.psum)
                    nisa.nc_matmul(
                        dst=outer_ps,
                        stationary=masked_keys[kh][:, t * DIM : (t + 1) * DIM],
                        moving=grouped_delta,
                        accumulate=False,
                    )
                    for gqa in nl.static_range(group):
                        h = kh * group + gqa
                        nisa.scalar_tensor_tensor(
                            dst=sr_out[:, h * V : (h + 1) * V],
                            data=sr[:, h * V : (h + 1) * V],
                            op0=nl.multiply,
                            operand0=eg_bcast[:, h : h + 1],
                            op1=nl.add,
                            operand1=outer_ps[:, gqa * V : (gqa + 1) * V],
                        )
            else:
                for h in nl.static_range(P):
                    outer_ps = nl.ndarray((DIM, DIM), dtype=nl.float32, buffer=nl.psum)
                    # Mask the contraction axis to select exactly this pair's outer product.
                    masked = nl.ndarray((P, DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
                    nisa.tensor_scalar(
                        dst=masked,
                        data=high_keys[t],
                        op0=nl.multiply,
                        operand0=ident[:P, h : h + 1],
                    )
                    nisa.nc_matmul(
                        dst=outer_ps, stationary=masked, moving=d_hi, accumulate=False
                    )
                    if not fast_bf16:
                        nisa.nc_matmul(
                            dst=outer_ps,
                            stationary=masked,
                            moving=d_lo,
                            accumulate=True,
                        )
                        masked_lo = nl.ndarray(
                            (P, DIM), dtype=nl.bfloat16, buffer=nl.sbuf
                        )
                        nisa.tensor_scalar(
                            dst=masked_lo,
                            data=low_keys[t],
                            op0=nl.multiply,
                            operand0=ident[:P, h : h + 1],
                        )
                        nisa.nc_matmul(
                            dst=outer_ps,
                            stationary=masked_lo,
                            moving=d_hi,
                            accumulate=True,
                        )
                    nisa.scalar_tensor_tensor(
                        dst=sr_out[0:K, h * V : (h + 1) * V],
                        data=sr[0:K, h * V : (h + 1) * V],
                        op0=nl.multiply,
                        operand0=eg_bcast[0:DIM, h : h + 1],
                        op1=nl.add,
                        operand1=outer_ps,
                    )
            nisa.dma_copy(
                dst=flat_state.ap(
                    pattern=row_pat,
                    offset=v0 * K * V,
                    scalar_offset=checkpoint_indices[t],
                    indirect_dim=0,
                ),
                src=sr_out,
                dge_mode=nisa.dge_mode.hwdge,
            )

            # o = e^g (S^T q) + (q . k) delta = q^T S_new, then the gated norm:
            # o * rsqrt(mean(o^2) + eps) * weight * silu(z).
            qs_scaled = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=qs_scaled,
                data=qs_ps,
                op0=nl.multiply,
                operand0=eg,
                engine=nisa.vector_engine,
            )
            o = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=o,
                data=delta,
                op0=nl.multiply,
                operand0=qk,
                op1=nl.add,
                operand1=qs_scaled,
            )
            outputs[t] = o

    # Normalize and gate the saved outputs after the last checkpoint.
    sums_o = nl.ndarray((P, tokens), nl.float32, buffer=nl.sbuf)
    for t in nl.static_range(tokens):
        o_sq = nl.ndarray((P, DIM), nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(
            dst=o_sq,
            op=nl.square,
            data=outputs[t],
            reduce_op=nl.add,
            reduce_res=sums_o[:, t : t + 1],
        )
    rstd_all = nl.ndarray((P, tokens), nl.float32, buffer=nl.sbuf)
    nisa.activation(
        dst=rstd_all, op=nl.rsqrt, data=sums_o, bias=rms_epsilon, scale=1.0 / DIM
    )
    for r in nl.static_range(rows):
        y = nl.ndarray((P, S, DIM), dtype=qkvz.dtype, buffer=nl.sbuf)
        for s_step in nl.static_range(S):
            t = r * S + s_step
            normed = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(
                dst=normed,
                data=outputs[t],
                op0=nl.multiply,
                operand0=rstd_all[:, t : t + 1],
                op1=nl.multiply,
                operand1=w_rows[0:P, 0:V],
            )
            nisa.tensor_tensor(
                dst=y[:, s_step, :],
                data1=normed,
                data2=silu_z_all[r][:, s_step, :],
                op=nl.multiply,
                engine=nisa.vector_engine,
            )
        nisa.dma_copy(
            dst=out.ap(
                pattern=[[V, P], [Hv * V, S], [1, V]],
                offset=((b0 + r) * S * Hv + v0) * V,
            ),
            src=y,
        )

    return out, conv_state, state_buf
