# SPDX-License-Identifier: Apache-2.0
"""Six-head BF16 paged prefill specialization for 4096- and 8192-token chunks."""
import nki.isa as nisa
import nki.language as nl

from nkilib.core.utils.kernel_assert import kernel_assert
from nkilib.core.utils.kernel_helpers import get_verified_program_sharding_info
from nkilib.core.utils.modular_allocator import ModularAllocator
from .attention_cte import _attention_cte
from .attention_segmented_cte import load_kv_cache
from .fused_segmented_attention import fused_segmented_attention_impl_multihead


def compact_prefill(q, k_cache, v_cache, block_tables, prior_tokens):
    """FP32 softmax statistics, with BF16 between segment merges."""
    _, cores, core = get_verified_program_sharding_info("compact_prefill", max_sharding=2)
    tokens = q.shape[1]
    blocks = tokens // 64
    groups = tokens // 128
    key_tiles = tokens // 512
    kernel_assert(cores == 2 and tokens in (4096, 8192) and q.shape == (6, tokens, 256), "expected LNC2 six-head prefill")
    allocator = ModularAllocator(initial_address=0)
    # Extend the table by one segment for the partial-segment DMA bound.
    width = block_tables.shape[1]
    padded_width = (width // blocks + 1) * blocks
    table = nl.ndarray((1, padded_width), dtype=block_tables.dtype, buffer=nl.private_hbm)
    zero = allocator.alloc_sbuf_tensor((1, padded_width), block_tables.dtype)
    nisa.memset(zero, value=0)
    nisa.dma_copy(dst=table, src=zero)
    nisa.dma_copy(dst=table[:, :width], src=block_tables)
    allocator.set_current_address(0)

    def scalar():
        return allocator.alloc_sbuf_tensor((1, 1), nl.int32)

    prior, full, partial, active = scalar(), scalar(), scalar(), scalar()
    nisa.dma_copy(dst=prior, src=prior_tokens)
    nisa.tensor_scalar(dst=full, data=prior, op0=nl.right_shift, operand0=(12 if tokens == 4096 else 13))
    nisa.tensor_scalar(dst=partial, data=prior, op0=nl.bitwise_and, operand0=tokens - 1)
    nisa.tensor_scalar(dst=active, data=prior, op0=nl.right_shift, operand0=6)
    has_partial, no_partial, preceding, has_full = scalar(), scalar(), scalar(), scalar()
    nisa.tensor_scalar(dst=has_partial, data=partial, op0=nl.greater, operand0=0)
    nisa.tensor_scalar(dst=no_partial, data=partial, op0=nl.equal, operand0=0)
    nisa.tensor_scalar(dst=preceding, data=full, op0=nl.subtract, operand0=1,
                       op1=nl.maximum, operand1=0)
    nisa.tensor_scalar(dst=has_full, data=full, op0=nl.greater, operand0=0)

    keys = allocator.alloc_sbuf_tensor((128, 512), q.dtype, block_dim=[key_tiles, 2],
                                       num_free_tiles=[key_tiles, 2], align_to=32)
    values = allocator.alloc_sbuf_tensor((128, 256), q.dtype, block_dim=[groups, 1],
                                         num_free_tiles=[groups, 1])
    queries = nl.ndarray((3, tokens, 256), dtype=q.dtype, buffer=nl.private_hbm)
    offsets = []
    for head in range(3):
        nisa.dma_copy(dst=queries[head], src=q[3 * core + head])
        offset = allocator.alloc_sbuf_tensor((1, 1), nl.uint32)
        nisa.tensor_scalar(dst=offset, data=full, op0=nl.multiply, operand0=blocks)
        offsets.append(offset)

    def stats():
        return nl.ndarray((3, 128, groups), dtype=nl.float32, buffer=nl.private_hbm)

    def accumulator():
        return nl.ndarray((3, tokens, 256), dtype=nl.bfloat16, buffer=nl.private_hbm)

    result = nl.ndarray((6, 256, tokens), dtype=q.dtype, buffer=nl.shared_hbm)
    fused_segmented_attention_impl_multihead(
        q_hbm=queries, num_heads=3, k_cache=k_cache, v_cache=v_cache,
        block_tables=table, k_cache_sbuf=keys, v_cache_sbuf=values,
        o_prev_hbm=accumulator(), neg_max_prev_hbm=stats(), sum_prev_hbm=stats(),
        o_curr_hbm=accumulator(), neg_max_curr_hbm=stats(), sum_curr_hbm=stats(),
        prior_tokens_sbuf=prior, num_full_prior_segments_i32=full,
        num_full_minus1_i32=preceding, has_full_prior_i32=has_full,
        partial_prior_tokens=partial, is_partial_prior_segment=has_partial,
        is_not_partial_prior_segment=no_partial, active_block_offset=active,
        prior_block_offset_list=offsets, b_i_list=[0, 0, 0], h_i_list=[0, 0, 0],
        allocator=allocator, prior_seg_size=tokens, block_size=64, scale=1.0,
        head_dim=256, num_grps=groups, num_active_blocks=blocks, num_k_tiles_active=key_tiles,
        num_v_tiles_active=groups, num_blocks_per_seg=blocks, num_k_tiles_per_seg=key_tiles,
        num_v_tiles_per_seg=groups, tp_q=True, load_kv_cache_fn=load_kv_cache,
        attention_cte_fn=_attention_cte, do_interleaved_normalize=True,
        result=result, tp_out=True, bs_offset=core * 3, pipeline_tile=1024,
    )
    return result
