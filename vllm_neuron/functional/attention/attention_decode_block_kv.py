# SPDX-License-Identifier: Apache-2.0
"""Decode attention over a block KV cache with one KV head, with the nkilib attention_tkg kernel.

This op does the attention part of a decode step only. The caller does the QKV
projection, the norms, RoPE, the KV cache write and the output projection. Use it
when the fused decode block (`attention_decode`) does not fit the model, for
example for head_dim 256 or for an output gate.
"""

import os

import nki
import nki.isa as nisa
import nki.language as nl
import torch
from libtorch_neuronx_lite.nki.nki_hop import wrap_nki
from nkilib.core.attention.attention_tkg import attention_tkg
from nkilib.core.attention.attention_tkg_utils import AttnTKGConfig
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.core.utils.logging import Logger
from torch import Tensor

from vllm_neuron.utils.hardware_config import get_logical_nc_config
from vllm_neuron.utils.neuron_utils import can_run_kernel

_P_MAX = 128
_MAX_D_HEAD = 512
# With LNC2 the kernel can split s_prior between the 2 cores. Each half must be
# a multiple of 128 tokens, so pad the table to a multiple of 256 tokens.
_S_PRIOR_MULTIPLE = 256


@nki.jit
def _attention_decode_block_kv_kernel(
    q, k_active, v_active, k_cache, v_cache, active_mask, pos_ids, block_table
):
    return _attention_decode_block_kv_impl(
        q, k_active, v_active, k_cache, v_cache, active_mask, pos_ids, block_table, None
    )


@nki.jit
def _attention_decode_block_kv_dynamic_kernel(
    q, k_active, v_active, k_cache, v_cache, active_mask, pos_ids, block_table, max_context_len
):
    return _attention_decode_block_kv_impl(
        q, k_active, v_active, k_cache, v_cache, active_mask, pos_ids, block_table, max_context_len
    )


def _attention_decode_block_kv_impl(
    q, k_active, v_active, k_cache, v_cache, active_mask, pos_ids, block_table, max_context_len
):
    """Pack [B,H,S] queries and [B,S] keys in 128-partition head tiles."""
    d, BHS = q.shape
    B, _, S, _ = v_active.shape
    BS = B * S
    H = BHS // BS
    s_prior = block_table.shape[1] * k_cache.shape[1]
    cfg = AttnTKGConfig(
        bs=B,
        q_head=H,
        s_active=S,
        curr_sprior=s_prior,
        full_sprior=s_prior,
        d_head=d,
        block_len=k_cache.shape[1],
        tp_k_prior=True,
        strided_mm1=False,
        use_pos_id=True,
        fuse_rope=False,
        use_gpsimd_sb2sb=True,
        qk_in_sb=True,
        k_out_in_sb=False,
        out_in_sb=False,
    )
    sbm = create_auto_alloc_manager(logger=Logger("SBM"))
    sbm.open_scope()
    # A block KV cache needs q and k in SBUF. Above 128, the head dimension is in
    # 128-row tiles side by side on the free axis.
    d_tile = min(d, _P_MAX)
    n_d = (d + _P_MAX - 1) // _P_MAX
    q_sb = sbm.alloc_stack((d_tile, n_d * BHS), dtype=q.dtype, buffer=nl.sbuf)
    k_sb = sbm.alloc_stack((d_tile, n_d * BS), dtype=k_active.dtype, buffer=nl.sbuf)
    for i_d in range(n_d):
        nisa.dma_copy(
            q_sb[:, i_d * BHS : (i_d + 1) * BHS],
            q[i_d * d_tile : (i_d + 1) * d_tile, :],
        )
        nisa.dma_copy(
            k_sb[:, i_d * BS : (i_d + 1) * BS],
            k_active[i_d * d_tile : (i_d + 1) * d_tile, :],
        )
    out = nl.ndarray((B, H, d, S), dtype=q.dtype, buffer=nl.shared_hbm)
    attn_out, _ = attention_tkg(
        q_sb,
        k_sb,
        v_active,
        k_cache,
        v_cache,
        active_mask,
        out,
        cfg,
        sbm,
        rope_pos_ids=pos_ids,
        active_blocks_table=block_table,
        max_context_len=max_context_len,
    )
    sbm.close_scope()
    return attn_out


def _can_use_dynamic_fa(
    num_blocks_per_batch: int, block_len: int, lnc: int, batch_size: int | None = None
) -> bool:
    mode = os.environ.get("VLLM_NEURON_ATTN_TKG_DYNAMIC_FA", "0")
    if mode in ("0", ""):
        return False
    s_prior = num_blocks_per_batch * block_len
    min_batch = int(os.environ.get("VLLM_NEURON_ATTN_TKG_DYNAMIC_FA_MIN_BATCH", "0"))
    if mode == "b4":
        min_batch = max(4, min_batch)
    if (batch_size or 0) < min_batch and not _dynamic_fa_bucket_override(batch_size, s_prior):
        return False
    if s_prior < int(os.environ.get("VLLM_NEURON_ATTN_TKG_DYNAMIC_FA_MIN_CTX", "0")):
        return False
    fa_tile_size = 8192
    fold_s_prior = block_len * _P_MAX
    return (
        fold_s_prior > 0
        and (fold_s_prior & (fold_s_prior - 1)) == 0
        and fa_tile_size % fold_s_prior == 0
        and s_prior > lnc * fa_tile_size
        and s_prior % (lnc * fa_tile_size) == 0
        and num_blocks_per_batch >= lnc * _P_MAX
        and num_blocks_per_batch % (lnc * _P_MAX) == 0
    )


def kernel_block_table(
    block_table: Tensor, positions: Tensor, block_len: int
) -> Tensor:
    """Make the block table that the kernel reads.

    The kernel skips an entry of -1. Set -1 for a null entry (0 or less) and for a
    block that starts after the position of the row, so that the kernel reads only
    blocks with real tokens. For multi-token decode, also skip a block that
    starts exactly at the first active position. Pad with -1 to a multiple of
    256 tokens. For multi-token decode, preserve whole tiles of LNC * _P_MAX
    blocks. Serving buckets already reserve space for the active overlay, and
    padding a whole tile can force nkilib to reduce the cache block length.
    For other widths, reserve overlay space before rounding up.

    Args:
        block_table: [B, nb] block IDs. 0 or -1 marks an unused entry.
        positions: [B] or [B, S] consecutive token positions.
        block_len: Number of tokens in one block.

    Returns:
        An int32 tensor [B, nb_padded].

    Example:
        >>> t = kernel_block_table(torch.tensor([[3, 5, 0]]), torch.tensor([70]), 64)
        >>> t.shape, t[0, :3].tolist()
        (torch.Size([1, 4]), [3, 5, -1])
    """
    B, nb = block_table.shape
    unit = max(1, _S_PRIOR_MULTIPLE // block_len)
    S = positions.shape[1] if positions.ndim == 2 else 1
    nb_padded = (nb + unit - 1) // unit * unit
    if S > 1:
        full_tile_blocks = get_logical_nc_config() * _P_MAX
        if nb >= full_tile_blocks and nb % full_tile_blocks == 0:
            nb_padded = nb
        else:
            extra = (S + block_len - 1) // block_len
            nb_padded = (nb + extra + unit - 1) // unit * unit
    table = block_table
    if nb_padded > nb:
        pad = torch.full(
            (B, nb_padded - nb), -1, dtype=block_table.dtype, device=block_table.device
        )
        table = torch.cat([block_table, pad], dim=1)
    blk = torch.arange(nb_padded, device=block_table.device).unsqueeze(0)
    prior = positions.reshape(B, -1)[:, :1]
    if positions.ndim == 2 and positions.shape[1] > 1:
        dead = (table <= 0) | (blk * block_len >= prior)
    else:
        dead = (table <= 0) | (blk * block_len > prior)
    return torch.where(dead, torch.full_like(table, -1), table).to(torch.int32)


def can_use_attention_decode_block_kv(q: Tensor, k_cache: Tensor) -> bool:
    """Check if the attention_tkg kernel can run this decode attention.

    Args:
        q: [B, H, d] query of one decode token for each row.
        k_cache: [num_blocks, block_len, d] or [num_blocks, 1, block_len, d].

    Returns:
        True if the kernel supports the shapes and the device.

    Example:
        >>> can_use_attention_decode_block_kv(torch.randn(6, 6, 256), torch.randn(9, 1, 64, 256))
        False
    """
    if q.ndim not in (3, 4) or (q.ndim == 4 and not 1 <= q.shape[2] <= 9):
        return False
    if not can_run_kernel(q):
        return False
    d = q.shape[-1]
    if d > _MAX_D_HEAD or (d > _P_MAX and d % _P_MAX != 0):
        return False
    if k_cache.dim() == 4 and k_cache.shape[1] != 1:
        return False
    return q.dtype == torch.bfloat16 and k_cache.dtype in (
        torch.bfloat16,
        torch.float8_e4m3fn,
    )


def _attention_decode_block_kv_torch(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    table: Tensor,
    positions: Tensor,
    softmax_scale: float,
) -> Tensor:
    B, H, d = q.shape[0], q.shape[1], q.shape[-1]
    S = q.shape[2] if q.ndim == 4 else 1
    block_len = k_cache.shape[-2]
    ids = table.clamp_min(0).long()
    nb = ids.shape[1]

    def gather(cache):
        pages = cache.reshape(-1, block_len, d)
        if pages.dtype == torch.float8_e4m3fn:
            # CPU advanced indexing supports bytes. Convert only selected pages.
            selected = pages.view(torch.uint8)[ids].view(pages.dtype)
        else:
            selected = pages[ids]
        return selected.reshape(B, nb * block_len, d).float()

    k = gather(k_cache)
    v = gather(v_cache)
    valid = (table.long() >= 0).repeat_interleave(block_len, dim=1)
    valid &= (
        torch.arange(nb * block_len, device=q.device).unsqueeze(0)
        < positions.reshape(B, S)[:, :1]
    )
    # A masked slot can hold any value. Zero it, so that 0 * NaN cannot occur.
    k = torch.where(valid.unsqueeze(-1), k, torch.zeros_like(k))
    v = torch.where(valid.unsqueeze(-1), v, torch.zeros_like(v))
    if q.ndim == 3:
        qs = q.float() * softmax_scale
        scores = torch.einsum("bhd,bsd->bhs", qs, k)
        scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
        active = (qs * k_active.reshape(B, 1, d).float()).sum(-1, keepdim=True)
        weights = torch.softmax(torch.cat([scores, active], dim=-1), dim=-1)
        values = torch.cat([v, v_active.reshape(B, 1, d).float()], dim=1)
        return (
            torch.einsum("bhs,bsd->bhd", weights, values).to(q.dtype).reshape(B, H * d)
        )

    qs = q.reshape(B, H * S, d).float() * softmax_scale
    scores = torch.bmm(qs, k.transpose(1, 2)).reshape(B, H, S, -1)
    scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))
    active = torch.bmm(qs, k_active.reshape(B, S, d).float().transpose(1, 2)).reshape(
        B, H, S, S
    )
    causal = torch.ones(S, S, dtype=torch.bool, device=q.device).tril()
    active = active.masked_fill(~causal, float("-inf"))
    weights = torch.softmax(torch.cat([scores, active], dim=-1), dim=-1)
    values = torch.cat([v, v_active.reshape(B, S, d).float()], dim=1)
    out = (
        torch.bmm(weights.reshape(B, H * S, -1), values)
        .reshape(B, H, S, d)
        .transpose(1, 2)
        .to(q.dtype)
    )
    return out.reshape(B, S, H * d)


def attention_decode_block_kv(
    q: Tensor,
    k_active: Tensor,
    v_active: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    block_table: Tensor,
    positions: Tensor,
    softmax_scale: float,
    allow_dynamic_fa: bool = True,
    *,
    _policy_batch_size: int | None = None,
) -> Tensor:
    """Do causal decode attention over a block KV cache.

    Each query attends to cached positions before the first active token and
    the active sequence through that query. Cache entries for the active
    sequence can therefore contain stale values from a previous verify step.

    There is one KV head, which all H query heads use. The nkilib attention_tkg
    kernel runs when `can_use_attention_decode_block_kv` is True. Otherwise a
    torch implementation runs.

    Non-packed E4M3 KV uses unit dequantization scale. Pass active K and V in
    the same dtype and units as their caches, with BF16 queries.

    Every value in the caches must be finite when the kernel runs. The kernel
    can read a cached value with an attention weight of 0, also from a block
    that is not in the table of the row, and 0 * NaN is NaN. The torch
    implementation sets the masked values to 0.

    Args:
        q: [B, H, d] or [B, H, S, d] unscaled queries, 1 <= S <= 9.
        k_active: [B, S, d] keys, or [B, d] for one token.
        v_active: Same layout as k_active.
        k_cache: [num_blocks, block_len, d] or [num_blocks, 1, block_len, d].
        v_cache: Same shape as k_cache.
        block_table: [B, nb] block IDs. 0 or -1 marks an unused entry.
        positions: [B] or [B, S] consecutive token positions.
        softmax_scale: Scale of q @ k^T, for example head_dim ** -0.5.

    Returns:
        [B, H * d] for rank-three queries, otherwise [B, S, H * d].

    Example:
        >>> B, H, d, L = 2, 4, 128, 64
        >>> kc = torch.randn(5, L, d)
        >>> out = attention_decode_block_kv(
        ...     torch.randn(B, H, d), torch.randn(B, d), torch.randn(B, d), kc, kc.clone(),
        ...     torch.tensor([[1, 2], [3, 4]]), torch.tensor([70, 10]), d ** -0.5)
        >>> out.shape
        torch.Size([2, 512])
    """
    B, H, d = q.shape[0], q.shape[1], q.shape[-1]
    S = q.shape[2] if q.ndim == 4 else 1
    if q.ndim not in (3, 4) or not 1 <= S <= 9:
        raise ValueError("Expected [B,H,d] or [B,H,S,d] queries with 1 <= S <= 9")
    block_len = k_cache.shape[-2]
    table = kernel_block_table(block_table, positions, block_len)
    matching_kv = k_active.dtype == v_active.dtype == k_cache.dtype == v_cache.dtype
    if not matching_kv or not can_use_attention_decode_block_kv(q, k_cache):
        return _attention_decode_block_kv_torch(
            q, k_active, v_active, k_cache, v_cache, table, positions, softmax_scale
        )
    num_blocks = k_cache.shape[0]
    if S == 1:
        active_mask = torch.ones(1, B, H, 1, dtype=torch.uint8, device=q.device)
    else:
        # nkilib indexes [active key, batch, query head, active query].
        triangle = torch.ones(S, S, dtype=torch.uint8, device=q.device).triu()
        active_mask = triangle[:, None, None, :].expand(S, B, H, S).contiguous()
    args = (
        (q * softmax_scale)
        .reshape(B, H, S, d)
        .permute(3, 0, 1, 2)
        .reshape(d, B * H * S)
        .contiguous(),
        k_active.reshape(B * S, d).t().contiguous(),
        v_active.reshape(B, 1, S, d).contiguous(),
        k_cache.reshape(num_blocks, block_len, d),
        v_cache.reshape(num_blocks, block_len, d),
        active_mask,
        positions.to(torch.float32).reshape(B, S),
        table,
    )
    lnc = get_logical_nc_config()
    # Apply the threshold to the original batch when S=1 dispatch splits it.
    policy_batch = B if _policy_batch_size is None else _policy_batch_size
    use_dynamic_fa = allow_dynamic_fa and _can_use_dynamic_fa(
        table.shape[1], block_len, lnc, policy_batch
    )
    if S == 1 and B > 2 and d > _P_MAX and use_dynamic_fa:
        # nkilib's d_head > 128 PE-transpose dynamic FA path allocates one 4 MB
        # k_loaded buffer per batch row; chunking B > 2 into <=2-row slices
        # avoids SBUF spills inside nl.fori_loop (NCC_IGCA103) and lets each
        # slice exit early at its own active context length.
        return torch.cat(
            [
                attention_decode_block_kv(
                    q[i : i + 2],
                    k_active[i : i + 2],
                    v_active[i : i + 2],
                    k_cache,
                    v_cache,
                    block_table[i : i + 2],
                    positions[i : i + 2],
                    softmax_scale,
                    allow_dynamic_fa=allow_dynamic_fa,
                    _policy_batch_size=B,
                )
                for i in range(0, B, 2)
            ],
            dim=0,
        )
    if use_dynamic_fa:
        s_prior = table.shape[1] * block_len
        # Leave room for the active overlay and nkilib's integer LNC2 split.
        max_ctx = (
            (positions.reshape(-1).amax().clamp_min(0) + S + 2)
            .clamp(2, s_prior)
            .to(torch.int32)
            .reshape(1)
        )
        out = wrap_nki(_attention_decode_block_kv_dynamic_kernel)[lnc](*args, max_ctx)
    else:
        out = wrap_nki(_attention_decode_block_kv_kernel)[lnc](*args)
    return (
        out.reshape(B, H * d)
        if q.ndim == 3
        else out.permute(0, 3, 1, 2).reshape(B, S, H * d)
    )


def _dynamic_fa_bucket_override(batch_size: int | None, context: int) -> bool:
    """Let the B=2, 64K-context bucket use Dynamic FA despite the batch threshold."""
    return (
        batch_size == 2
        and context == 65536
        and os.environ.get("VLLM_NEURON_ATTN_TKG_DYNAMIC_FA_B2_64K") == "1"
    )
