# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm import SamplingParams
from vllm.v1.request import Request, RequestStatus

from vllm_neuron import envs
from vllm_neuron.vllm import inductor_cache
from vllm_neuron.vllm.core.scheduler import NeuronScheduler
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

ENV = "VLLM_NEURON_MAX_DECODE_BATCH_AT_MAX_CTX"
CONTEXTS = [16384, 32768, 65536]


@pytest.mark.parametrize("value, expected", [(None, None), ("1", 1)])
def test_parse(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)
    assert getattr(envs, ENV) == expected


@pytest.mark.parametrize("value", ["bad", "", "0", "-1"])
def test_invalid(monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    with pytest.raises(ValueError):
        getattr(envs, ENV)


def test_max_ctx_pruned_targets_and_drafter_jobs(monkeypatch):
    worker = object.__new__(NeuronWorker)
    runner = worker.model_runner = Mock(max_model_len=131072)
    runner.neuron_config.num_seqs_buckets = [1, 2, 4]
    runner.neuron_config.decode_context_length_buckets = CONTEXTS
    runner.speculative_config.method = "mtp"
    runner.speculative_config.num_speculative_tokens = 7
    runner._build_warmup_attention_metadata.side_effect = lambda **kw: kw
    worker._prefill_buckets = lambda: ([128, 256, 512, 1024, 2048, 4096], [8192])
    monkeypatch.delenv(ENV, raising=False)
    full = worker._decode_compile_targets()
    prefills = worker._prefill_compile_targets()
    assert full == [(b, s) for b in (1, 2, 4) for s in [*CONTEXTS, 131072]]
    assert prefills == [(q, 8192) for q in (128, 256, 512, 1024, 2048, 4096)]
    monkeypatch.setenv(ENV, "1")
    kept = worker._decode_compile_targets()
    assert kept == [p for p in full if p not in {(2, 131072), (4, 131072)}]
    assert worker._prefill_compile_targets() == prefills
    jobs = worker._build_drafter_trace_jobs([], kept)
    assert [
        (kw["num_reqs"], kw["attn_metadata"]["ctx_bucket"], kw["num_tokens"])
        for _, kw in jobs
    ] == [(b, s, b * width) for b, s in sorted(kept, reverse=True) for width in (8, 1)]
    worker._warmup_decode()
    assert [
        c.args + (c.kwargs["ctx_bucket"],) for c in runner.warmup_decode.call_args_list
    ] == kept
    runner.neuron_config.decode_context_length_buckets = None
    assert worker._decode_compile_targets() == [(1, 131072), (2, 131072), (4, 131072)]


def test_pruned_dynamo_package_uses_original_neff_cache(monkeypatch):
    cfg = Mock()
    cfg.model_config.max_model_len = 131072
    cfg.compute_hash.return_value = "vllm-hash"
    neuron = SimpleNamespace(
        num_seqs_buckets=[1, 2, 4], decode_context_length_buckets=CONTEXTS
    )
    monkeypatch.setattr(inductor_cache, "_versions", dict)
    monkeypatch.setattr(inductor_cache, "_compiler_options", lambda _: {})
    monkeypatch.setattr(inductor_cache, "_platform_target", lambda: "trn2")
    monkeypatch.setattr(inductor_cache, "_neff_cache_dir", lambda: "/original/neffs")
    monkeypatch.delenv(ENV, raising=False)
    full = inductor_cache.build_fingerprint_inputs(cfg, neuron)
    assert "max_ctx_batch_bucket" not in full
    monkeypatch.setenv(ENV, "4")
    assert inductor_cache.build_fingerprint_inputs(cfg, neuron) == full
    monkeypatch.setenv(ENV, "1")
    assert inductor_cache.build_fingerprint_inputs(cfg, neuron) == {
        **full,
        "max_ctx_batch_bucket": 1,
    }
    neuron.num_seqs_buckets = [2, 4]
    with pytest.raises(ValueError, match="every max-context decode bucket"):
        inductor_cache.build_fingerprint_inputs(cfg, neuron)


@pytest.mark.parametrize(
    "limit,k,computed,dispatched",
    [
        ("1", 0, 65537, 1),
        ("1", 0, 65535, 3),
        ("1", 7, 65529, 1),
        ("1", 7, 65523, 1),
        ("1", 7, 65522, 3),
        ("3", 7, 70000, 2),
        (None, 7, 70000, 3),
    ],
)
def test_schedule_across_boundary(
    monkeypatch, mock_vllm_config, mock_kv_cache_config, limit, k, computed, dispatched
):
    if limit is not None:
        monkeypatch.setenv(ENV, limit)
    else:
        monkeypatch.delenv(ENV, raising=False)
    cfg = mock_vllm_config
    cfg.additional_config = {
        "neuron_config": {
            "num_seqs_buckets": [1, 2, 4],
            "decode_context_length_buckets": CONTEXTS,
        }
    }
    cfg.scheduler_config.max_num_seqs = 4
    cfg.model_config.max_model_len = 131072
    cfg.parallel_config.data_parallel_size = 1
    cfg.num_speculative_tokens = k
    sched = NeuronScheduler(cfg, mock_kv_cache_config, Mock(), block_size=32)
    for key, n in [("a", 101), ("long", computed), ("b", 201)]:
        req = Request(key, [0] * n, SamplingParams(max_tokens=32), None)
        req.status = RequestStatus.RUNNING
        req.num_computed_tokens = n
        req.is_prefill_chunk = False
        req.append_output_token_ids(1)
        req.spec_token_ids = [1] * k
        sched.running.append(req)
        sched.requests[key] = req
    a, long, b = sched.running
    result = sched.schedule()
    step = result.num_scheduled_tokens
    runner = Mock(max_model_len=131072, is_mtp_spec=bool(k), is_dflash_spec=False)
    runner.neuron_config.decode_context_length_buckets = CONTEXTS
    runner.drafter.num_speculative_tokens = k
    ctx = NeuronModelRunner._decode_ctx_bucket_from_max_decode_ctx_len(
        runner,
        max(result.scheduled_cached_reqs.num_computed_tokens),
        max(map(len, result.scheduled_spec_decode_tokens.values()), default=0),
    )
    if limit and ctx == runner.max_model_len:
        assert len(step) <= int(limit)
    assert "long" in step and len(step) == dispatched
    assert set(sched.running) == {a, long, b}
    sched.finish_requests("long", RequestStatus.FINISHED_LENGTH_CAPPED)
    for req in sched.running:
        if req.request_id in step:
            req.append_output_token_ids([1] * (k + 1))
        req.spec_token_ids = []
    assert set(sched.schedule().num_scheduled_tokens) == {"a", "b"}
