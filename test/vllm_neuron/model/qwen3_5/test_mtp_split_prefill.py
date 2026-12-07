# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.functional.attention import attention_segmented_cte as cte
from vllm_neuron.model.llama3.eagle3_model import extract_accepted_tokens
from vllm_neuron.vllm import inductor_cache
from vllm_neuron.vllm.spec_decode.eagle import EagleProposer
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


@pytest.mark.parametrize("real", [4097, 5000, 8192, 8193])
@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_split_propose(monkeypatch, real, device):
    monkeypatch.setenv("VLLM_NEURON_MTP_MAX_PREFILL_TOKENS", "4096")
    d = object.__new__(EagleProposer)
    d.speculative_config = SimpleNamespace(model="mtp")
    d.method = "mtp"
    d._max_prefill_tokens = envs.VLLM_NEURON_MTP_MAX_PREFILL_TOKENS
    d.device = torch.device(device)
    d.rank_tensor = torch.tensor(0, device=device)
    d.num_speculative_tokens = 7
    d._single_module_prefill_buckets = set()
    d.attn_layer_names = ["draft"]
    bucket = (real + 4095) // 4096 * 4096
    ids = torch.arange(bucket, dtype=torch.int32, device=device)
    positions = (ids.long() + 24576).clamp_max(24576 + real - 1)
    hidden = ids.bfloat16().view(-1, 1)
    slots = torch.where(ids < real, positions + 64, 0)
    table = torch.arange(1, 2049, device=device).view(1, -1)
    prior = torch.tensor([[24576]], dtype=torch.int32, device=device)
    meta = dict(slot_mapping=slots, block_table_tensor=table, full_block_table_tensor=table,
                cached_seq_len=prior, max_query_len=bucket, decode_token_threshold=1,
                kv_segment_size=8192, block_size=64, max_blocks_per_seq=2048)
    last = torch.tensor([real - 1], device=device)
    sample = torch.tensor([[113]], dtype=torch.int32, device=device)
    rows = torch.arange(bucket, device=device)
    d.model = Mock()
    patched_ids = []

    def forward(**kwargs):
        start = len(patched_ids) * 4096
        stop = start + 4096
        m = kwargs["attn_metadata"]["draft"]
        assert m["slot_mapping"].shape == (4096,)
        assert m["max_query_len"] == 4096
        for key in meta.keys() - {"max_query_len", "slot_mapping", "cached_seq_len"}:
            assert m[key] is meta[key]
        patched, indices, bonus = extract_accepted_tokens(
            kwargs["input_ids"], kwargs["sampling_positions"],
            kwargs["raw_sampled_token_ids"], 10000, 7,
        )
        if device == "cpu":
            assert m["cached_seq_len"].item() == 24576 + start
            assert m["slot_mapping"].equal(slots[start:stop])
            assert kwargs["initial_target_hidden_states"].equal(hidden[start:stop])
            assert kwargs["positions"].equal(positions[start:stop])
            assert kwargs["req_indices_per_token"].equal(rows[start:stop])
            assert indices.item() == (4095 if stop < bucket else real - start - 1)
        patched_ids.append(patched)
        return bonus, indices, None

    d.model.side_effect = forward
    out, index = d.propose(ids, positions, hidden, last, {"draft": meta}, sample,
                           prev_sampled_token_ids=sample, prev_num_draft_tokens=last,
                           req_indices_per_token=rows, is_warmup=True)
    assert len(patched_ids) == bucket // 4096 and meta["max_query_len"] == bucket
    if device == "cpu":
        reference, _, _ = extract_accepted_tokens(
            torch.cat((ids[1:], ids[-1:])), last, sample, 10000, 7)
        assert torch.equal(torch.cat(patched_ids), reference)
        assert out.item() == 113 and index.item() == (real - 1) % 4096
        assert prior.item() == 24576


@pytest.mark.parametrize("limit,expected", [(None, [4096, 8192]), ("4096", [4096])])
def test_prefill_graph_selection(monkeypatch, limit, expected):
    if limit:
        monkeypatch.setenv("VLLM_NEURON_MTP_MAX_PREFILL_TOKENS", limit)
    else:
        monkeypatch.delenv("VLLM_NEURON_MTP_MAX_PREFILL_TOKENS", raising=False)
    worker = object.__new__(NeuronWorker)
    r = worker.model_runner = Mock()
    r.is_mtp_spec = True
    r.speculative_config = SimpleNamespace(method="mtp", num_speculative_tokens=7)
    r._build_prefill_synthetic_inputs.return_value = {"attn_metadata": {}}
    r.resolve_graph_compiler_args.return_value = []
    r._tensor_replacer = None
    r.use_async_scheduling = False
    r.vllm_config.model_config.model = "test"
    buckets = [(4096, 8192), (8192, 8192)]
    jobs = worker._build_drafter_trace_jobs(buckets, [])
    assert sorted(kwargs["num_tokens"] for _, kwargs in jobs) == expected
    worker._extract_prefill_drafter_graphs(buckets)
    assert [c.kwargs["num_tokens"] for c in r.drafter.graph_extract.call_args_list] == expected
    for q, seg in buckets:
        NeuronModelRunner.warmup_prefill(r, q, seg)
    assert r.model.call_args_list == [call(attn_metadata={})] * 2
    assert [c.kwargs["num_tokens"] for c in r.drafter.warmup.call_args_list] == expected


@pytest.mark.parametrize("flag", ["0", "1"])
def test_compact_shapes(monkeypatch, flag):
    monkeypatch.setenv("VLLM_NEURON_ATTN_CTE_COMPACT_PREFILL_8192", flag)
    monkeypatch.setattr(cte, "can_run_kernel", lambda _: True)
    cache = torch.empty((16, 1, 64, 256), dtype=torch.bfloat16, device="meta")
    table = torch.empty((1, 2048), dtype=torch.int32, device="meta")
    for q, seg, expected in [(4096, 4096, True), (4096, 8192, True), (8192, 8192, flag == "1"),
                             (8192, 4096, False), (2048, 8192, False)]:
        query = cache.new_empty((6, q, 256))
        assert cte.supports_compact_prefill(query, cache, cache, table, 64, seg) == expected
    assert inductor_cache._kernel_env_options()["VLLM_NEURON_ATTN_CTE_COMPACT_PREFILL_8192"] == flag


def test_prefill_limit(monkeypatch):
    key = "VLLM_NEURON_MTP_MAX_PREFILL_TOKENS"
    monkeypatch.delenv(key, raising=False)
    assert envs.VLLM_NEURON_MTP_MAX_PREFILL_TOKENS is None
    monkeypatch.setenv(key, "0")
    with pytest.raises(ValueError, match="at least 1"):
        _ = envs.VLLM_NEURON_MTP_MAX_PREFILL_TOKENS
    monkeypatch.setenv(key, "4096")
    assert inductor_cache._kernel_env_options()[key] == "4096"
