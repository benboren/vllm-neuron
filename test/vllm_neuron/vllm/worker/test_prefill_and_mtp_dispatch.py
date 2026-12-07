# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron.vllm.spec_decode.eagle import EagleProposer
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


@pytest.mark.parametrize("level", [None, 1, 3])
def test_target_prefill_arguments(monkeypatch, level):
    name = "VLLM_NEURON_PREFILL_OPT_LEVEL"
    monkeypatch.delenv(name, raising=False)
    if level is not None:
        monkeypatch.setenv(name, str(level))
    options = {"compiler_args": ["-O2", "--auto-cast=none"]}
    runner = object.__new__(NeuronModelRunner)
    runner.compile_options = options
    expected = None if level is None else [f"-O{level}", "--auto-cast=none"]
    assert runner.resolve_graph_compiler_args("prefill") == expected
    assert runner.resolve_graph_compiler_args("decode") is None
    assert runner.resolve_graph_compiler_args(None) is None
    assert options["compiler_args"] == ["-O2", "--auto-cast=none"]


def test_pruned_fallback_keeps_b2_draft(monkeypatch):
    worker = object.__new__(NeuronWorker)
    worker.model_runner = SimpleNamespace(drafter=SimpleNamespace(pad_b1_to_b2=True))
    targets = [(1, 16384), (1, 131072), (2, 16384), (4, 16384)]
    monkeypatch.setenv("VLLM_NEURON_MTP_PAD_B1_TO_B2", "1")
    assert worker._drafter_decode_targets(targets) == [(2, 16384), (2, 131072), (4, 16384)]
    monkeypatch.setenv("VLLM_NEURON_MTP_PAD_B1_TO_B2", "0")
    assert worker._drafter_decode_targets(targets) == targets


@pytest.mark.parametrize("tokens", [1, 8, 128])
def test_dummy_row_and_live_outputs(tokens):
    proposer = object.__new__(EagleProposer)
    proposer.pad_b1_to_b2 = True
    proposer.device = torch.device("cpu")
    proposer.rank_tensor = torch.tensor(0)
    proposer.attn_layer_names = ["draft"]
    proposer.num_speculative_tokens = 7
    proposer.method = "mtp"
    proposer._single_module_prefill_buckets = set()
    proposer.speculative_config = SimpleNamespace(model="mtp")
    meta = {
        "max_query_len": tokens,
        "decode_token_threshold": 8,
        "block_table_tensor": torch.tensor([[17, 28]]),
        "full_block_table_tensor": torch.tensor([[17, 28, 39, 40]]),
        "slot_mapping": torch.arange(tokens) + 64 * 17,
        "swa_kv_pos_offset": torch.zeros(1),
        "cached_seq_len": torch.tensor([[19]]),
    }

    def model(**kw):
        table = kw["attn_metadata"]["draft"]
        batch = 2 if tokens <= 8 else 1
        assert kw["sampling_positions"].tolist() == [(i + 1) * tokens - 1 for i in range(batch)]
        assert kw["input_ids"].shape == (batch * tokens,)
        assert table["cached_seq_len"] is meta["cached_seq_len"]
        if batch == 2:
            for key in ("block_table_tensor", "full_block_table_tensor", "slot_mapping"):
                n = meta[key].shape[0]
                assert torch.equal(table[key][:n], meta[key])
                assert table[key][n:].count_nonzero() == 0
            assert kw["req_indices_per_token"][tokens:].eq(1).all()
            assert kw["initial_target_hidden_states"][tokens:].count_nonzero() == 0
            assert kw["raw_sampled_token_ids"][1:].count_nonzero() == 0
        ids = torch.arange(batch * 8, dtype=torch.int32).reshape(batch, 8)
        return ids, ids[:, 1:], None

    proposer.model = model
    out, draft = proposer.propose(
        torch.arange(tokens), torch.arange(tokens), torch.ones(tokens, 16),
        torch.tensor([tokens - 1]), {"draft": meta}, torch.ones(1, 8 if tokens == 8 else 1),
        is_warmup=True,
    )
    assert out.tolist() == [list(range(8))]
    assert draft.tolist() == [list(range(1, 8))]



def test_prefill_restore_index_selects_matching_binary(tmp_path, monkeypatch):
    from libtorch_neuronx_lite.compile import native_backend
    from vllm_neuron.vllm.inductor_cache import _configure_native_restore_index

    monkeypatch.setenv("TORCH_NEURONX_NEFF_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    monkeypatch.setattr(native_backend, "_KEY_INDEX_SUBDIR", "cache_key_index")
    cases = [(None, "0", "baseline"), (1, "0", "prefill_o1"), (1, "1", "draft_o1")]
    for level, inherit, key in cases:
        monkeypatch.setenv("VLLM_NEURON_MTP_PREFILL_INHERIT_OPT_LEVEL", inherit)
        _configure_native_restore_index(level)
        assert native_backend._lookup_persistent_key("same_graph") is None
        native_backend._record_persistent_key("same_graph", key)
    for level, inherit, key in cases:
        monkeypatch.setenv("VLLM_NEURON_MTP_PREFILL_INHERIT_OPT_LEVEL", inherit)
        _configure_native_restore_index(level)
        assert native_backend._lookup_persistent_key("same_graph") == key
