# SPDX-License-Identifier: Apache-2.0
"""Fused single-token Qwen DeltaNet convolution and recurrent update."""

import nki
import nki.isa as nisa
import nki.language as nl


@nki.jit
def deltanet_conv_and_decode_inplace(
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
    identity: nl.ndarray,
    Hk: int = 4,
    norm_eps: float = 1e-6,
    fast_bf16: bool = True,
    revision: int = 1,
) -> tuple[nl.ndarray, nl.ndarray, nl.ndarray]:
    """Decode one token per distinct slot. Grid programs own disjoint batch rows."""
    DIM = P_MAX = 128
    B, width = qkvz.shape
    N, Hv, K, V = state_buf.shape
    heads = 2 * Hk + Hv
    C = heads * DIM
    kernel_size = conv_weight.shape[1]
    taps = kernel_size - 1
    assert Hk > 0 and Hv > 0 and Hv % Hk == 0 and heads <= P_MAX
    assert width == C + Hv * V and K == V == DIM
    assert conv_weight.shape == (C, kernel_size) and taps >= 1
    assert conv_state.shape == (N, C, taps) and slot.shape == (B, 1)
    assert a.shape == b.shape == (B, Hv) and a_log.shape == dt_bias.shape == (Hv, 1)
    assert norm_weight.shape == (1, V) and identity.shape == (DIM, DIM)
    group = Hv // Hk
    n_prog = nl.num_programs(axes=0)
    pid = nl.program_id(axis=0)
    rows = B // n_prog
    assert rows > 0 and rows * n_prog == B, (
        "The in-place decode kernel needs B to be a multiple of the grid"
    )
    b0 = pid * rows
    max_tile_rows = P_MAX // Hv
    n_tiles = (rows + max_tile_rows - 1) // max_tile_rows
    tile_rows = (rows + n_tiles - 1) // n_tiles
    p_max = tile_rows * Hv

    out = nl.ndarray((B, Hv * V), dtype=qkvz.dtype, buffer=nl.shared_hbm)
    columns = 2 if fast_bf16 else 4
    # The state rows of the program: one indirect DMA for each batch row. k on the
    # partitions, (head, v) on the free axis.
    slot_sb = nl.ndarray((1, rows), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=slot_sb, src=slot.ap(pattern=[[1, 1], [1, rows]], offset=b0))
    row_pat = [[V, K], [K * V, Hv], [1, V]]
    s_rows = []
    for r in nl.static_range(rows):
        s = nl.ndarray((K, Hv * V), dtype=state_buf.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=s,
            src=state_buf.ap(
                pattern=row_pat,
                offset=0,
                scalar_offset=slot_sb.ap(pattern=[[rows, 1], [1, 1]], offset=r),
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        s_rows.append(s)

    history_pattern = [[DIM * taps, heads], [1, DIM * taps]]
    histories = []
    inputs = []
    for r in nl.static_range(rows):
        old = nl.ndarray((heads, DIM * taps), dtype=conv_state.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=old,
            src=conv_state.ap(
                pattern=history_pattern,
                scalar_offset=slot_sb[0:1, r : r + 1],
                indirect_dim=0,
            ),
            dge_mode=nisa.dge_mode.hwdge,
        )
        histories.append(old)
        x = nl.ndarray((heads, DIM), dtype=qkvz.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=x,
            src=qkvz.ap(pattern=[[DIM, heads], [1, DIM]], offset=(b0 + r) * width),
        )
        inputs.append(x)
    w = nl.ndarray((heads, DIM * kernel_size), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=w,
        src=conv_weight.ap(
            pattern=[[DIM * kernel_size, heads], [1, DIM * kernel_size]]
        ),
    )
    head_params = nl.ndarray((Hv, 2), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=head_params[:, 0:1], src=a_log)
    nisa.dma_copy(dst=head_params[:, 1:2], src=dt_bias)
    ident = nl.ndarray((P_MAX, P_MAX), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ident, src=identity[0:P_MAX, 0:P_MAX])
    w_rows = nl.ndarray((p_max, V), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(
        dst=w_rows, src=norm_weight.ap(pattern=[[0, p_max], [1, V]], offset=0)
    )
    zs = []
    gates = []
    for t in nl.static_range(n_tiles):
        tr0 = t * tile_rows
        nr = min(tile_rows, rows - tr0)
        P = nr * Hv
        z_in = nl.ndarray((P, V), dtype=qkvz.dtype, buffer=nl.sbuf)
        scalars = nl.ndarray((P, 4), dtype=nl.float32, buffer=nl.sbuf)
        scalar_pattern = [[1, P], [1, 1]]
        nisa.dma_copy(
            dst=scalars[:, 0:1],
            src=a.ap(pattern=scalar_pattern, offset=(b0 + tr0) * Hv),
        )
        nisa.dma_copy(
            dst=scalars[:, 1:2],
            src=b.ap(pattern=scalar_pattern, offset=(b0 + tr0) * Hv),
        )
        for r in nl.static_range(nr):
            nisa.dma_copy(
                dst=z_in[r * Hv : (r + 1) * Hv, :],
                src=qkvz.ap(
                    pattern=[[V, Hv], [1, V]], offset=(b0 + tr0 + r) * width + C
                ),
            )
            nisa.dma_copy(dst=scalars[r * Hv : (r + 1) * Hv, 2:4], src=head_params)
        zs.append(z_in)
        gates.append(scalars)
    consts = nl.ndarray(
        (p_max, 2), dtype=nl.float32, buffer=nl.sbuf
    )  # L2 eps^2, norm eps
    nisa.memset(dst=consts[0:p_max, 0:1], value=1e-12, engine=nisa.vector_engine)
    nisa.memset(dst=consts[0:p_max, 1:2], value=norm_eps, engine=nisa.vector_engine)
    ones = nl.ndarray((p_max, DIM), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0, engine=nisa.vector_engine)

    for t in nl.static_range(n_tiles):
        tr0 = t * tile_rows
        nr = min(tile_rows, rows - tr0)
        P = nr * Hv
        H = nr * Hk
        z_in = zs[t]
        scalars = gates[t]
        q_in = nl.ndarray((H, K), dtype=qkvz.dtype, buffer=nl.sbuf)
        k_in = nl.ndarray((H, K), dtype=qkvz.dtype, buffer=nl.sbuf)
        v_in = nl.ndarray((P, V), dtype=qkvz.dtype, buffer=nl.sbuf)
        for r in nl.static_range(nr):
            old = histories[tr0 + r]
            x = inputs[tr0 + r]
            acc = nl.ndarray((heads, DIM), dtype=nl.float32, buffer=nl.sbuf)
            updated = nl.ndarray(
                (heads, DIM * taps), dtype=conv_state.dtype, buffer=nl.sbuf
            )
            nisa.tensor_tensor(
                dst=acc, data1=old[:, ::taps], data2=w[:, ::kernel_size], op=nl.multiply
            )
            for j in nl.static_range(1, kernel_size):
                if j == taps:
                    sample = x
                else:
                    sample = old[:, j::taps]
                nisa.tensor_copy(dst=updated[:, j - 1 :: taps], src=sample)
                term = nl.ndarray((heads, DIM), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(
                    dst=term, data1=sample, data2=w[:, j::kernel_size], op=nl.multiply
                )
                nisa.tensor_tensor(dst=acc, data1=acc, data2=term, op=nl.add)
            nisa.dma_copy(
                dst=conv_state.ap(
                    pattern=history_pattern,
                    scalar_offset=slot_sb[0:1, tr0 + r : tr0 + r + 1],
                    indirect_dim=0,
                ),
                src=updated,
                dge_mode=nisa.dge_mode.hwdge,
            )
            activated = nl.ndarray((heads, DIM), dtype=qkvz.dtype, buffer=nl.sbuf)
            nisa.activation(dst=activated, op=nl.silu, data=acc)
            nisa.dma_copy(dst=q_in[r * Hk : (r + 1) * Hk, :], src=activated[:Hk, :])
            nisa.dma_copy(
                dst=k_in[r * Hk : (r + 1) * Hk, :], src=activated[Hk : 2 * Hk, :]
            )
            nisa.dma_copy(
                dst=v_in[r * Hv : (r + 1) * Hv, :], src=activated[2 * Hk :, :]
            )
        # l2norm of q and k: x * rsqrt(sum(x^2) + 1e-12). q also gets 1 / sqrt(128).
        sum_sq = nl.ndarray((H, 2), dtype=nl.float32, buffer=nl.sbuf)
        sq_q = nl.ndarray((H, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(
            dst=sq_q,
            op=nl.square,
            data=q_in,
            reduce_op=nl.add,
            reduce_res=sum_sq[0:H, 0:1],
        )
        sq_k = nl.ndarray((H, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(
            dst=sq_k,
            op=nl.square,
            data=k_in,
            reduce_op=nl.add,
            reduce_res=sum_sq[0:H, 1:2],
        )
        inv_norm = nl.ndarray((H, 2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=inv_norm[0:H, 0:1],
            op=nl.rsqrt,
            data=sum_sq[0:H, 0:1],
            bias=consts[0:H, 0:1],
            scale=1.0,
        )
        nisa.activation(
            dst=inv_norm[0:H, 1:2],
            op=nl.rsqrt,
            data=sum_sq[0:H, 1:2],
            bias=consts[0:H, 0:1],
            scale=1.0,
        )
        qn = nl.ndarray((H, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=qn,
            data=q_in,
            op0=nl.multiply,
            operand0=inv_norm[0:H, 0:1],
            op1=nl.multiply,
            operand1=DIM**-0.5,
            engine=nisa.vector_engine,
        )
        kn = nl.ndarray((H, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=kn,
            data=k_in,
            op0=nl.multiply,
            operand0=inv_norm[0:H, 1:2],
            engine=nisa.vector_engine,
        )

        # Gates: g = -exp(a_log) * softplus(a + dt_bias), beta = sigmoid(b).
        softplus = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=softplus,
            op=nl.softplus,
            data=scalars[0:P, 0:1],
            bias=scalars[0:P, 3:4],
            scale=1.0,
        )
        exp_a = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=exp_a, op=nl.exp, data=scalars[0:P, 2:3], scale=1.0)
        g = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=g,
            data=exp_a,
            op0=nl.multiply,
            operand0=-1.0,
            op1=nl.multiply,
            operand1=softplus,
        )
        eg = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=eg, op=nl.exp, data=g, scale=1.0)
        neg_beta = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=neg_beta, op=nl.sigmoid, data=scalars[0:P, 1:2], scale=1.0)
        nisa.tensor_scalar(
            dst=neg_beta,
            data=neg_beta,
            op0=nl.multiply,
            operand0=-1.0,
            engine=nisa.vector_engine,
        )

        # Column layouts of k and q for the Tensor Engine (k on the partitions).
        # Each pair contributes k and q, with a residual column each in compensated mode.
        kt_ps = nl.ndarray((DIM, H), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=kt_ps, data=kn)
        qt_ps = nl.ndarray((DIM, H), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=qt_ps, data=qn)
        kq_unique = nl.ndarray((DIM, columns * H), dtype=nl.bfloat16, buffer=nl.sbuf)
        if fast_bf16:
            nisa.tensor_copy(
                dst=kq_unique[:, 0 : 2 * H : 2], src=kt_ps, engine=nisa.vector_engine
            )
            nisa.tensor_copy(
                dst=kq_unique[:, 1 : 2 * H : 2], src=qt_ps, engine=nisa.vector_engine
            )
        else:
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
        kq_t = nl.ndarray((DIM, columns * P), dtype=state_buf.dtype, buffer=nl.sbuf)
        kn_dtype = nl.bfloat16 if fast_bf16 else nl.float32
        kn_p = nl.ndarray((P, DIM), dtype=kn_dtype, buffer=nl.sbuf)
        qk_prod = nl.ndarray((H, DIM), dtype=nl.float32, buffer=nl.sbuf)
        qk_unique = nl.ndarray((H, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=qk_prod, data1=qn, data2=kn, op=nl.multiply)
        nisa.tensor_reduce(dst=qk_unique, data=qk_prod, op=nl.add, axis=1)
        qk = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        for gqa in nl.static_range(group):
            nisa.tensor_copy(
                dst=kq_t.ap(
                    pattern=[[columns * P, DIM], [columns * group, H], [1, columns]],
                    offset=gqa * columns,
                ),
                src=kq_unique.ap(
                    pattern=[[columns * H, DIM], [columns, H], [1, columns]]
                ),
            )
            nisa.dma_copy(dst=kn_p[gqa::group, :], src=kn)
            nisa.dma_copy(dst=qk[gqa::group, :], src=qk_unique)

        # e^g on every partition: eg_bcast[m, p] = e^g of pair p.
        diag = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=diag,
            data=ident[0:P, 0:P],
            op0=nl.multiply,
            operand0=eg,
            engine=nisa.vector_engine,
        )
        eg_bcast_ps = nl.ndarray((DIM, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(
            dst=eg_bcast_ps, stationary=ones[0:P, 0:DIM], moving=diag, accumulate=False
        )
        eg_bcast = nl.ndarray((DIM, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=eg_bcast, src=eg_bcast_ps, engine=nisa.vector_engine)

        # Phase 1: S^T k and S^T q of each pair, with v on the partitions.
        p1 = nl.ndarray((DIM, columns * P), dtype=nl.float32, buffer=nl.psum)
        for p in nl.static_range(P):
            sr = s_rows[tr0 + p // Hv]
            h = p % Hv
            nisa.nc_matmul(
                dst=p1[0:DIM, columns * p : columns * (p + 1)],
                stationary=sr[0:K, h * V : (h + 1) * V],
                moving=kq_t[0:DIM, columns * p : columns * (p + 1)],
                accumulate=False,
            )
        p1_sb = nl.ndarray((DIM, columns * P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=p1_sb, src=p1, engine=nisa.vector_engine)
        qs_t = nl.ndarray((DIM, P), dtype=nl.float32, buffer=nl.sbuf)
        kvm_t = nl.ndarray((DIM, P), dtype=nl.float32, buffer=nl.sbuf)
        if fast_bf16:
            nisa.tensor_copy(dst=kvm_t, src=p1_sb[:, 0 : 2 * P : 2])
            nisa.tensor_copy(dst=qs_t, src=p1_sb[:, 1 : 2 * P : 2])
        else:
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
        kvm_minus_v = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=kvm_minus_v,
            data=kvm_ps,
            op0=nl.multiply,
            operand0=eg,
            op1=nl.subtract,
            operand1=v_in,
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
        if fast_bf16:
            k_hi = kn_p
        else:
            k_hi = nl.ndarray((P, DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=k_hi, src=kn_p)
            k_lo = nl.ndarray((P, DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
            d_lo = nl.ndarray((P, DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=k_lo, data1=kn_p, data2=k_hi, op=nl.subtract)
            nisa.tensor_tensor(dst=d_lo, data1=delta, data2=d_hi, op=nl.subtract)

        # Phase 2: S_new = e^g * S + k delta^T for each pair, in place in SBUF. After the
        # last head of a row, write the row back to its state row.
        for p in nl.static_range(P):
            r = tr0 + p // Hv
            h = p % Hv
            sr = s_rows[r]
            outer_ps = nl.ndarray((DIM, DIM), dtype=nl.float32, buffer=nl.psum)
            # Mask the contraction axis to select exactly this pair's outer product.
            masked = nl.ndarray((P, DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_scalar(
                dst=masked, data=k_hi, op0=nl.multiply, operand0=ident[:P, p : p + 1]
            )
            nisa.nc_matmul(
                dst=outer_ps, stationary=masked, moving=d_hi, accumulate=False
            )
            if not fast_bf16:
                nisa.nc_matmul(
                    dst=outer_ps, stationary=masked, moving=d_lo, accumulate=True
                )
                masked_lo = nl.ndarray((P, DIM), dtype=nl.bfloat16, buffer=nl.sbuf)
                nisa.tensor_scalar(
                    dst=masked_lo,
                    data=k_lo,
                    op0=nl.multiply,
                    operand0=ident[:P, p : p + 1],
                )
                nisa.nc_matmul(
                    dst=outer_ps, stationary=masked_lo, moving=d_hi, accumulate=True
                )
            nisa.scalar_tensor_tensor(
                dst=sr[0:K, h * V : (h + 1) * V],
                data=sr[0:K, h * V : (h + 1) * V],
                op0=nl.multiply,
                operand0=eg_bcast[0:DIM, p : p + 1],
                op1=nl.add,
                operand1=outer_ps,
            )
            if h == Hv - 1:
                nisa.dma_copy(
                    dst=state_buf.ap(
                        pattern=row_pat,
                        offset=0,
                        scalar_offset=slot_sb.ap(pattern=[[rows, 1], [1, 1]], offset=r),
                        indirect_dim=0,
                    ),
                    src=sr,
                    dge_mode=nisa.dge_mode.hwdge,
                )

        # o = e^g (S^T q) + (q . k) delta = q^T S_new, then the gated norm:
        # o * rsqrt(mean(o^2) + eps) * weight * silu(z).
        qk_delta = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_scalar(
            dst=qk_delta,
            data=delta,
            op0=nl.multiply,
            operand0=qk,
            engine=nisa.vector_engine,
        )
        o = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=o,
            data=qs_ps,
            op0=nl.multiply,
            operand0=eg,
            op1=nl.add,
            operand1=qk_delta,
        )
        o_ss = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        o_sq = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation_reduce(
            dst=o_sq, op=nl.square, data=o, reduce_op=nl.add, reduce_res=o_ss
        )
        rstd = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(
            dst=rstd, op=nl.rsqrt, data=o_ss, bias=consts[0:P, 1:2], scale=1.0 / DIM
        )
        silu_z = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=silu_z, op=nl.silu, data=z_in, scale=1.0)
        normed = nl.ndarray((P, DIM), dtype=nl.float32, buffer=nl.sbuf)
        nisa.scalar_tensor_tensor(
            dst=normed,
            data=o,
            op0=nl.multiply,
            operand0=rstd,
            op1=nl.multiply,
            operand1=w_rows[0:P, 0:V],
        )
        y = nl.ndarray((P, DIM), dtype=qkvz.dtype, buffer=nl.sbuf)
        nisa.tensor_tensor(
            dst=y, data1=normed, data2=silu_z, op=nl.multiply, engine=nisa.vector_engine
        )
        for r in nl.static_range(nr):
            nisa.dma_copy(
                dst=out.ap(pattern=[[V, Hv], [1, V]], offset=(b0 + tr0 + r) * Hv * V),
                src=y[r * Hv : (r + 1) * Hv, :],
            )

    return out, conv_state, state_buf
