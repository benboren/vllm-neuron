# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from threading import Event, Lock
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.model.qwen3_5.model_bf16 import Qwen3_5ForCausalLM
from vllm_neuron.vllm.core.deltanet_snapshots import DeltaNetSnapshotTable
from vllm_neuron.vllm.core.scheduler import NeuronScheduler
from vllm_neuron.vllm.sample.rejection_sampler import RejectionSampler
from vllm_neuron.vllm.worker.neuron_model_runner import (
    AsyncNeuronModelRunnerOutput,
    NeuronModelRunner,
)

from .test_qwen3_5_mtp import config as config_fixture
from .test_qwen3_5_mtp import initialize, metadata

config = config_fixture


@pytest.mark.parametrize("async_schedule", [False, True])
@torch.no_grad()
def test_restored_turn_matches_fresh_prefill(config, async_schedule):
    cfg = replace(
        config,
        torch_dtype=torch.float32,
        neuron_config=replace(
            config.neuron_config, num_speculative_tokens=5, deltanet_snapshot_rows=3
        ),
    )
    model = Qwen3_5ForCausalLM(cfg)
    initialize(model)
    attn = model.model.layers[3].self_attn
    attn.k_cache = torch.zeros(5, 1, 64, attn.head_dim)
    attn.v_cache = torch.zeros_like(attn.k_cache)
    ids = torch.randint(cfg.vocab_size, (280,))

    def run(start, tokens, rows=None, slot=0, previous=None, target=model):
        pos = torch.arange(start, start + len(tokens))
        kwargs = {}
        if previous is not None and async_schedule:
            pos += 6 - previous
            kwargs.update(
                prev_sampled_token_ids=torch.tensor(
                    [[0] * previous + [-1] * (6 - previous)]
                ),
                prev_num_draft_tokens=torch.tensor([5]),
                req_indices_per_token=torch.zeros_like(pos),
            )
        meta = metadata(pos, "layers.3.self_attn", 6)
        layer = meta["layers.3.self_attn"]
        layer["block_table_tensor"] = torch.arange(5)[None]
        if rows:
            kwargs["deltanet_snapshot_rows"] = torch.tensor(rows)
            layer.update(cached_seq_len=torch.tensor([start]), kv_segment_size=320)
        if previous is not None:
            runner._decode_snapshot_starts = (
                NeuronModelRunner._decode_snapshot_positions(
                    runner,
                    dict(
                        positions=pos, batch_slot_indices=torch.tensor([slot]), **kwargs
                    ),
                )
            )
        return target(
            input_ids=tokens,
            positions=pos,
            sampling_positions=torch.arange(len(tokens)),
            attn_metadata=meta,
            batch_slot_indices=torch.tensor([slot]),
            deltanet_padding_mask=torch.ones(len(tokens)),
            **kwargs,
        )[0]

    # Construct the target's greedy continuation independently, one token at a time.
    serial = deepcopy(model)
    ids[114] = run(0, ids[:114], target=serial)[-1].argmax()
    for pos in range(114, 270):
        ids[pos + 1] = run(pos, ids[pos : pos + 1], target=serial)[-1].argmax()
    run(0, ids[:114])
    start = 114
    previous = None
    captured = []
    runner = SimpleNamespace(
        async_execution_buffer={},
        input_batch=SimpleNamespace(
            req_id_to_index={"r": 0}, vocab_size=cfg.vocab_size
        ),
        _deltanet_state_slots=SimpleNamespace(slots_for=lambda _: [0]),
        _parse_rejection_sampling_output=lambda samples, vocab: (
            NeuronModelRunner._parse_rejection_sampling_output(None, samples, vocab)
        ),
        _copy_decode_snapshot=lambda *idx: model.save_decode_deltanet_snapshot(
            *(torch.tensor([v]) for v in idx)
        ),
    )
    # Reject a draft at the boundary, then accept through it on the retry.
    runner._decode_snapshot_ops = {"r": None}
    runner._decode_snapshot_starts = {"r": start}
    for accepted in (6, 3, 2, 5, *([6] * 22)):
        point = (start // 128 + 1) * 128
        proposal = ids[start : start + 6].clone()
        proposal[accepted:] = (proposal[accepted:] + 1) % cfg.vocab_size
        logits = run(start, proposal, previous=previous)
        sampled = RejectionSampler()(
            SimpleNamespace(
                max_spec_len=5,
                draft_token_ids=proposal[1:],
                num_draft_tokens=[5],
                cu_num_draft_tokens=torch.tensor([5]),
            ),
            logits[:-1],
            logits[-1:].argmax(-1).view(1, 1),
            SimpleNamespace(all_greedy=True, all_random=False),
        )
        assert (sampled >= 0).sum() == accepted
        assert torch.equal(sampled[sampled >= 0], ids[start + 1 : start + accepted + 1])
        assert runner._decode_snapshot_starts == {"r": start}
        copied = NeuronModelRunner._capture_decode_snapshots(
            runner, {"r": (point, 1, 7)}, sampled
        )
        if copied:
            captured.append(point)
        start += accepted
        previous = accepted
    assert captured == [128, 256]
    restored = run(256, ids[256:], rows=(1, 0), slot=1)
    layers = [l.self_attn for l in model.model.layers if not l.is_full_attention]
    states = [
        (l.recurrent_state[1, 0].clone(), l.conv_state[1, :, :3].clone())
        for l in layers
    ]
    attn.k_cache.zero_()
    attn.v_cache.zero_()
    fresh = run(0, ids)
    torch.testing.assert_close(restored, fresh[256:], atol=1e-4, rtol=0)
    assert (
        torch.nn.functional.cosine_similarity(
            restored.flatten(), fresh[256:].flatten(), dim=0
        )
        > 0.99999
    )
    for layer, (rec, conv) in zip(layers, states):
        torch.testing.assert_close(rec, layer.recurrent_state[0, 0], atol=1e-4, rtol=0)
        torch.testing.assert_close(conv, layer.conv_state[0, :, :3], atol=1e-4, rtol=0)


def test_reservation_is_hidden_and_reused_across_overlapping_outputs():
    table = DeltaNetSnapshotTable(2, 64)
    hashes = ["a", "b", "c", "d"]
    row = table.reserve_decode(3, None, set())
    table.finish_decode(3, True, "b")
    assert table.lookup(hashes, 256) == (128, row)
    assert table.reserve_decode(3, "b", set()) == row
    assert table.reserve_decode(3, "b", set()) == row
    assert table.save("unrelated") == 0
    table.finish_decode(3, False, None)
    assert table.lookup(hashes, 256) == (0, 0)
    table.finish_decode(3, True, "d")
    assert table.lookup(hashes, 256) == (256, row)
    assert table.num_valid == 1
    table.reserve_decode(3, "d", set())
    table.reset()
    table.finish_decode(3, True, "b")
    assert table.lookup(hashes, 256) == (0, 0)
    assert table.save("new") == row


@pytest.mark.parametrize("enabled", [True, False])
def test_scheduler_optimistic_start_past_boundary(enabled, monkeypatch):
    monkeypatch.setenv(
        "VLLM_NEURON_BACKEND_DELTANET_DECODE_SNAPSHOT", str(int(enabled))
    )
    table = DeltaNetSnapshotTable(3, 64)
    request = SimpleNamespace(num_prompt_tokens=100, num_tokens=126)
    scheduler = SimpleNamespace(
        _dn_decode_step=128 if envs.VLLM_NEURON_BACKEND_DELTANET_DECODE_SNAPSHOT else 0,
        _dn_snapshots=table,
        _dn_decode_serial=0,
        _dn_restore={},
        _pending_jf_tokens={},
        requests={"r": request},
        _dn_last_log=float("inf"),
    )
    step = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r"], num_computed_tokens=[130]),
        num_scheduled_tokens={"r": 6},
    )
    NeuronScheduler._attach_deltanet_snapshot_ops(scheduler, step)
    assert getattr(step, "decode_snapshot_ops", {}) == (
        {"r": (128, 1, 1)} if enabled else {}
    )
    assert table.num_valid == 0


@pytest.mark.parametrize(
    "delivery", ["finish", "rejected", "truncated", "aborted", "stale"]
)
def test_scheduler_publishes_only_committed_generated_hash(monkeypatch, delivery):
    from vllm import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import Request

    init_none_hash(sha256)
    hasher = get_request_block_hasher(32, sha256)
    request = Request(
        "r", list(range(100)), SamplingParams(), None, block_hasher=hasher
    )
    request.append_output_token_ids(list(range(100, 126)))
    scheduler = object.__new__(NeuronScheduler)
    scheduler._dn_decode_step = 128
    scheduler._dn_decode_serial = 0
    scheduler._dn_restore = {}
    scheduler._pending_jf_tokens = {}
    scheduler._dn_last_log = float("inf")
    table = scheduler._dn_snapshots = DeltaNetSnapshotTable(2, 64, hash_block_size=32)
    scheduler.requests = {"r": request}
    scheduler.max_jump_forward_tokens = 0
    scheduler._pending_kv_send = set()
    step = SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["r"], num_computed_tokens=[130]),
        num_scheduled_tokens={"r": 6},
    )
    scheduler._attach_deltanet_snapshot_ops(step)
    assert table.lookup(request.block_hashes, 128) == (0, 0)
    if delivery == "stale":
        request.num_stale_output_tokens = 6
    if delivery == "aborted":
        del scheduler.requests["r"]

    def consume(self, step, output):
        if delivery == "finish":
            request.append_output_token_ids([126, 127, 128])
            del self.requests["r"]
        elif delivery in {"rejected", "truncated"}:
            request.append_output_token_ids(126)

    monkeypatch.setattr(Scheduler, "update_from_output", consume)
    scheduler.update_from_output(
        step,
        SimpleNamespace(
            decode_snapshot_starts={} if delivery == "rejected" else {"r": 125}
        ),
    )
    turn2 = Request(
        "next", list(range(140)), SamplingParams(), None, block_hasher=hasher
    )
    assert table.lookup(turn2.block_hashes, 128) == (
        (128, 1) if delivery == "finish" else (0, 0)
    )
    assert table.save("next") == 1


def test_disabled_cache_fingerprint(monkeypatch):
    from vllm_neuron.vllm.inductor_cache import _kernel_env_options

    flag = "VLLM_NEURON_BACKEND_DELTANET_DECODE_SNAPSHOT"
    monkeypatch.delenv(flag, raising=False)
    baseline = _kernel_env_options()
    monkeypatch.setenv(flag, "0")
    monkeypatch.setenv(flag + "_STEP", "512")
    assert _kernel_env_options() == baseline
    monkeypatch.setenv(flag, "1")
    assert _kernel_env_options() == {**baseline, flag: "1"}


@pytest.mark.parametrize("k", [0, 5])
@torch.no_grad()
def test_copy_has_one_static_cpu_graph_for_all_indices(config, k):
    config.neuron_config.num_speculative_tokens = k
    config.neuron_config.deltanet_snapshot_rows = 4
    model = Qwen3_5ForCausalLM(config)
    layers = [
        layer.self_attn for layer in model.model.layers if not layer.is_full_attention
    ]
    for layer in layers:
        layer.recurrent_state.normal_()
        layer.conv_state.normal_()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    copy = torch.compile(
        model.save_decode_deltanet_snapshot,
        backend=backend,
        fullgraph=True,
        dynamic=False,
    )
    for slot, col, row in [(0, k, 3), (1, 0, 2)]:
        copy(*(torch.tensor([i]) for i in (slot, col, row)))
        for layer in layers:
            state = layer.recurrent_state[slot]
            assert torch.equal(
                layer.recurrent_snapshot[row], state[col] if k else state
            )
            assert torch.equal(
                layer.conv_snapshot[row], layer.conv_state[slot, :, col : col + 3]
            )
    assert len(graphs) == 1


@pytest.mark.parametrize("step", ["0", "63", "192"])
def test_invalid_decode_interval(monkeypatch, step):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_DELTANET_DECODE_SNAPSHOT", "1")
    monkeypatch.setenv("VLLM_NEURON_BACKEND_DELTANET_DECODE_SNAPSHOT_STEP", step)
    scheduler = SimpleNamespace(
        block_size=64,
        hash_block_size=64,
        vllm_config=SimpleNamespace(
            additional_config={"neuron_config": {"deltanet_snapshot_rows": 3}}
        ),
    )
    with pytest.raises(ValueError, match="positive multiple"):
        NeuronScheduler._init_deltanet_snapshots(scheduler)


def test_async_next_verify_overwrites_live_slot_before_host_publication():
    table = DeltaNetSnapshotTable(2, 64)
    live = torch.arange(12).reshape(2, 6)
    saved = torch.full((2,), -1)
    runner = SimpleNamespace(
        input_batch=SimpleNamespace(req_id_to_index={"r": 0}, vocab_size=256),
        _deltanet_state_slots=SimpleNamespace(slots_for=lambda _: [1]),
        _copy_decode_snapshot=lambda slot, col, row: saved[row].copy_(live[slot, col]),
        _decode_snapshot_starts={"r": 125},
    )
    row = table.reserve_decode(9, None, set())
    ops = {"r": (128, row, 9)}
    first = NeuronModelRunner._capture_decode_snapshots(runner, ops, [[1, 2, 3, 4]])
    # The engine schedules t+1 with optimistic positions before consuming t.
    assert table.reserve_decode(9, None, set()) == row
    live.fill_(99)
    runner._decode_snapshot_starts = {"r": 129}
    second = NeuronModelRunner._capture_decode_snapshots(runner, ops, [[5]])
    assert table.lookup(["a", "b"], 128) == (0, 0)
    assert first == {"r": 125} and second == {}
    table.finish_decode(9, True, "b")
    assert table.num_valid == 0
    table.finish_decode(9, False, None)
    assert table.lookup(["a", "b"], 128) == (128, row)
    assert saved[row].item() == 8


def test_snapshot_position_read_serializes_with_previous_async_reply():
    # Park TP0's reply thread inside its first native Await. The snapshot
    # thread must wait for the reply before reading that same device future.
    reading = Event()
    snapshot_attempt = Event()
    release_reply = Event()
    mutex = Lock()

    class ReplyLock:
        def __enter__(self):
            if reading.is_set():
                snapshot_attempt.set()
            mutex.acquire()

        def __exit__(self, *_):
            mutex.release()

    samples = torch.tensor([[1, 2, 3, -1, -1, -1]] * 6)

    def read_future():
        if reading.is_set():
            overlapping = not release_reply.is_set()
            snapshot_attempt.set()
            assert not overlapping, "concurrent read of the same Neuron future"
        else:
            reading.set()
            assert release_reply.wait(5)
        return samples

    samples.cpu = read_future
    runner = NeuronModelRunner.__new__(NeuronModelRunner)
    runner.input_batch = SimpleNamespace(req_id_to_index={"r": 0}, vocab_size=32)
    runner._update_batch_state_with_samples = lambda *args, **kwargs: None
    runner._decode_snapshot_ops = {"r": (15360, 1, 1)}
    output = SimpleNamespace(req_ids=["r"], sampled_token_ids=samples)
    pending = AsyncNeuronModelRunnerOutput(output, runner)
    pending._lock = ReplyLock()
    runner.async_execution_buffer = {"async_output": pending}
    kwargs = dict(
        positions=torch.arange(15355, 15391),
        batch_slot_indices=torch.tensor([0, 1, 2, 3, 4, 7]),
        prev_sampled_token_ids=samples,
        prev_num_draft_tokens=torch.full((6,), 5),
    )
    with ThreadPoolExecutor(2) as pool:
        reply = pool.submit(pending.get_output)
        try:
            assert reading.wait(5)
            snapshot = pool.submit(runner._decode_snapshot_positions, kwargs)
            assert snapshot_attempt.wait(5)
        finally:
            release_reply.set()
        assert snapshot.result() == {"r": 15352}
        assert reply.result().sampled_token_ids[0] == [1, 2, 3]
