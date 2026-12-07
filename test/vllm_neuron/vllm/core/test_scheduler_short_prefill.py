# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
from vllm.v1.request import RequestStatus

from test.vllm_neuron.vllm.core.conftest import create_mock_request, MockSchedulerOutput


@pytest.fixture
def arrival(neuron_scheduler, monkeypatch):
    sched = neuron_scheduler
    sched._short_interleave = True
    sched.max_num_scheduled_tokens = 4096
    sched._max_kv_concurrent = 4
    sched.connector = None
    sched._num_state_rows = 0
    sched.need_mamba_block_aligned_split = False
    monkeypatch.setattr(sched.kv_cache_manager, "prefix_cache_lookup_enabled", lambda _: False)
    long = create_mock_request("minijson#0 t4", 51366, 8192)
    short = create_mock_request("minijson#3 t0", 2429)
    long.status = RequestStatus.RUNNING
    long._short_prefill_served = False
    sched.running.append(long)
    sched.waiting.append(short)
    sched.requests.update({r.request_id: r for r in (long, short)})

    def dispatch(_):
        if sched.waiting and sched.max_num_running_reqs:
            sched.running.append(sched.waiting.popleft())
        counts = {}
        for r in sched.running:
            count = min(4096, r.num_prompt_tokens - r.num_computed_tokens)
            counts[r.request_id] = count
            r.num_computed_tokens += count
        return MockSchedulerOutput(num_scheduled_tokens=counts, total_num_scheduled_tokens=sum(counts.values()))

    monkeypatch.setattr(sched, "_call_base_schedule", dispatch)
    monkeypatch.setattr(sched, "get_grammar_bitmask", lambda _: None)
    return sched, long, short


def test_drain_admit_once_then_resume(arrival):
    sched, long, short = arrival
    long.num_in_flight_tokens = 4096
    assert sched.schedule().num_scheduled_tokens == {}
    assert sched.running == [long] and list(sched.waiting) == [short]
    long.num_in_flight_tokens = 0
    assert sched.schedule().num_scheduled_tokens == {short.request_id: 2429}
    assert long in sched.running and long.num_computed_tokens == 8192
    sched.waiting.append(create_mock_request("second", 100))
    assert sched.schedule().num_scheduled_tokens == {long.request_id: 4096}


@pytest.mark.parametrize("reason", ["off", "kv", "state", "slots", "near_end", "preempted"])
def test_preserve_long_when_ineligible(arrival, reason):
    sched, long, short = arrival
    if reason == "off":
        sched._short_interleave = False
    elif reason == "kv":
        sched._kv_admit_by_len = False
        sched._max_kv_concurrent = 1
    elif reason == "state":
        sched._num_state_rows = 2
        sched._usable_state_rows = 1
    elif reason == "slots":
        sched.max_num_running_reqs = 1
    elif reason == "near_end":
        long.num_prompt_tokens = long.num_computed_tokens + 4096
    else:
        short.status = RequestStatus.PREEMPTED
    assert sched.schedule().num_scheduled_tokens == {long.request_id: 4096}
    assert list(sched.waiting) == [short]


def test_cached_waiter_uses_restorable_prefix(arrival, monkeypatch):
    sched, _, short = arrival
    short.num_prompt_tokens = short.num_tokens = 12000
    short.block_hashes = ()
    monkeypatch.setattr(sched.kv_cache_manager, "prefix_cache_lookup_enabled", lambda _: True)
    monkeypatch.setattr(sched.kv_cache_manager.coordinator, "find_longest_cache_hit", lambda *_: ((), 10240, 0))
    table = sched._dn_snapshots = Mock()
    table.peek.return_value = (4096, 1)
    assert not sched._one_chunk_waiter(short)
    table.peek.return_value = (8192, 2)
    table.split_end.return_value = 10240
    assert not sched._one_chunk_waiter(short)
    table.split_end.return_value = 12000
    assert sched._one_chunk_waiter(short)
    table.pin_restore.assert_not_called()


def test_dispatch_exception_restores_running_and_slots(arrival, monkeypatch):
    sched, long, short = arrival
    slots = sched.max_num_running_reqs
    monkeypatch.setattr(sched, "_call_base_schedule", Mock(side_effect=RuntimeError("dispatch")))
    with pytest.raises(RuntimeError, match="dispatch"):
        sched.schedule()
    assert sched.max_num_running_reqs == slots and sched.running == [long]
    assert list(sched.waiting) == [short]


def test_abort_long_during_drain(arrival, monkeypatch):
    sched, long, short = arrival
    long.num_in_flight_tokens = 4096
    assert not sched.schedule().num_scheduled_tokens
    free = Mock()
    monkeypatch.setattr(sched, "_free_request", free)
    assert sched.finish_requests(long.request_id, RequestStatus.FINISHED_ABORTED) == [long]
    free.assert_called_once_with(long, delay_free_blocks=False)
    assert sched.schedule().num_scheduled_tokens == {short.request_id: 2429}


def test_reset_preempts_both_requests_after_interleave(arrival, monkeypatch):
    from vllm.v1.core.sched.request_queue import FCFSRequestQueue

    sched, long, short = arrival
    assert sched.schedule().num_scheduled_tokens == {short.request_id: 2429}
    short.status = RequestStatus.RUNNING
    sched.waiting = FCFSRequestQueue()
    monkeypatch.setattr(sched, "_free_request_blocks", Mock())
    monkeypatch.setattr(sched.encoder_cache_manager, "free", Mock())
    monkeypatch.setattr(sched.kv_cache_manager, "reset_prefix_cache", lambda: True)
    assert sched.reset_prefix_cache(reset_running_requests=True)
    assert sched.running == []
    assert set(sched.waiting) == {long, short}
    for req in (long, short):
        assert req.status == RequestStatus.PREEMPTED and req.num_computed_tokens == 0


def test_long_waiter_ahead_of_short_preserves_queue_and_snapshot_pin(arrival, monkeypatch):
    sched, long, short = arrival
    first = create_mock_request("another long prompt", 20000)
    sched.waiting.appendleft(first)
    pin = object()
    long._dn_parent = pin
    sched._dn_snapshots = Mock()
    sched._dn_snapshots.split_end.side_effect = lambda start, end, *_: end
    monkeypatch.setattr(sched, "_attach_deltanet_snapshot_ops", Mock())
    assert sched.schedule().num_scheduled_tokens == {short.request_id: 2429}
    assert list(sched.waiting) == [first]
    assert long._dn_parent is pin
    sched._dn_snapshots.release_restore.assert_not_called()
    assert sched.schedule().num_scheduled_tokens == {long.request_id: 4096}
