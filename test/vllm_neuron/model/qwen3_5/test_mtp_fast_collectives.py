# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the MTP collective payloads and draft token reconstruction."""

import pytest
import torch
from torch import nn

from vllm_neuron.model.qwen3_5.mtp_model import Qwen3_5MTPForCausalLM


class _Draft(Qwen3_5MTPForCausalLM):
    """Pass hidden rows through the real _step sharding and selection logic."""

    def __init__(self, group, rank):
        nn.Module.__init__(self)
        self.layer_name = "draft"
        self.tp_group = group
        self.rank = rank
        self.norm = self.pre_fc_norm_embedding = self.pre_fc_norm_hidden = nn.Identity()

    def embed_tokens(self, ids, scatter_tokens, rank):
        return ids[:, None]

    def fc(self, x):
        return x[:, 1:]

    def rotary_emb(self, positions, device, dtype):
        return None

    def layer(self, x, positions, rope, metadata, prefill):
        return x


class _Reduce:
    world_size = 4

    def __init__(self, rank, peers, inplace):
        self.rank_in_group_tensor = torch.tensor([rank], dtype=torch.int32)
        self.peers = peers
        self.inplace = inplace

    def all_reduce(self, local):
        assert local.shape == self.peers.shape
        if self.inplace:
            local.add_(self.peers)
            return None
        return local + self.peers


@pytest.mark.parametrize("q", [128, 512, 4096, 8192])
@pytest.mark.parametrize("rank_form", ["none", "int", "scalar", "vector"])
def test_prefill_selection(q, rank_form):
    rows = torch.arange(q)
    hidden = torch.stack((rows, -rows - 1), dim=1).float()
    shards = hidden.chunk(4)
    meta = {"draft": dict(max_query_len=q, decode_token_threshold=1)}
    for rank in range(4):
        # Explicit global ranks exercise modulo TP and override the stamped rank.
        global_rank = rank + 4
        arg = {
            "none": None,
            "int": global_rank,
            "scalar": torch.tensor(global_rank),
            "vector": torch.tensor([global_rank], dtype=torch.int32),
        }[rank_form]
        stamp = rank if arg is None else (rank + 1) % 4
        for indices in ([rank * (q // 4)], [q - 1, q // 4, q // 2, 0, q // 4]):
            sample = torch.tensor(indices, dtype=torch.int32)
            expected = torch.cat(shards)[sample]
            owners = sample // (q // 4)
            peers = torch.where((owners != rank)[:, None], expected, 0)
            draft = _Draft(_Reduce(stamp, peers, inplace=rank % 2 == 0), stamp)
            actual = draft._step(rows, rows, hidden, meta, arg, sample)
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_compiled_prefill_runtime_rank():
    rows = torch.arange(128)
    sample = torch.tensor([127, 0, 32, 64])
    hidden = rows[:, None].float()
    meta = {"draft": dict(max_query_len=128, decode_token_threshold=1)}
    draft = _Draft(_Reduce(0, torch.zeros(4, 1), False), 0)
    step = torch.compile(draft._step, backend="eager", fullgraph=True, dynamic=False)
    for rank in range(4):
        actual = step(rows, rows, hidden, meta, torch.tensor([rank + 4]), sample)
        assert torch.equal(
            actual, torch.where((sample // 32 == rank)[:, None], hidden[sample], 0)
        )


class _Head(nn.Module):
    gather_output = False

    def __init__(self, logits):
        super().__init__()
        self.logits = logits

    def forward(self, hidden):
        return self.logits


class _WinnerGroup:
    world_size = 4

    def __init__(self, peer_pairs):
        self.peer_pairs = peer_pairs
        self.calls = 0

    def all_gather(self, local, dim):
        self.calls += 1
        assert dim == 1 and local.dtype == torch.float32
        return torch.cat((local, *self.peer_pairs), dim=dim)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("compiled", [False, True])
def test_draft_winners(dtype, compiled):
    vocab = 62080
    logits = torch.full((4, 5, vocab), -torch.inf, dtype=dtype)
    # All -inf ties in row zero. Row one ties across ranks 1 and 3.
    logits[[1, 3], 1, -1] = float("inf")
    logits[2, 2, 0] = -123
    logits[3, 3, -1] = 1e30
    logits[0, 4, -1] = 1
    vals, indices = logits.max(dim=-1)
    all_vals = vals.T
    all_idx = indices.int().T
    best = all_vals.argmax(1, keepdim=True)
    expected = all_idx.gather(1, best) + best.int() * vocab
    assert expected.flatten().tolist() == [
        0,
        2 * vocab - 1,
        2 * vocab,
        4 * vocab - 1,
        vocab - 1,
    ]

    group = _WinnerGroup(torch.stack((vals[1:].float(), indices[1:].float()), -1))
    draft = _Draft(group, 0)
    draft.num_speculative_tokens = 5
    draft.lm_head = _Head(logits[0])
    run = (
        torch.compile(draft, backend="eager", fullgraph=True, dynamic=False)
        if compiled
        else draft
    )
    rows = torch.arange(5)
    meta = {
        "draft": dict(
            max_query_len=1,
            decode_token_threshold=1,
            block_size=16,
            block_table_tensor=torch.zeros(5, 1, dtype=torch.long),
        )
    }
    _, actual, _ = run(rows, rows, rows[:, None].float(), meta, rows)
    assert actual.dtype == torch.int32
    assert torch.equal(actual, expected.expand_as(actual))
    assert group.calls == draft.num_speculative_tokens


def test_giant_vocab_shard_keeps_integer_indices():
    vocab = (1 << 24) + 2

    class Group:
        world_size = 2

        def __init__(self):
            self.dtypes = []

        def all_gather(self, local, dim):
            self.dtypes.append(local.dtype)
            peer = 1 if local.dtype == torch.float32 else vocab - 1
            return torch.cat((local, torch.full_like(local, peer)), dim)

    group = Group()
    draft = _Draft(group, 0)
    draft.num_speculative_tokens = 1
    draft.lm_head = _Head(torch.zeros(1, 1).expand(1, vocab))
    row = torch.tensor([0])
    meta = {"draft": dict(max_query_len=1, decode_token_threshold=1)}
    _, tokens, _ = draft(row, row, row[:, None].float(), meta, row)
    assert group.dtypes == [torch.float32, torch.int32]
    assert tokens.tolist() == [[2 * vocab - 1]]
