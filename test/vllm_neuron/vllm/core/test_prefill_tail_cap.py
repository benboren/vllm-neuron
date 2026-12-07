# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
from vllm import SamplingParams
from vllm.v1.request import Request

from vllm_neuron.vllm.core.scheduler import NeuronAsyncScheduler

BUCKETS = [256, 512, 1024, 2048, 4096, 8192]
FLAG = "VLLM_NEURON_SCHED_PREFILL_TAIL_CAP"


@pytest.mark.parametrize(
    "remaining,expected",
    [
        (500, 500), (1500, 1500), (2048, 2048), (2049, 2048),
        (2500, 2048), (3072, 2048), (3073, 3073), (4096, 4096),
        (4097, 4096), (5116, 4096), (5859, 4096), (6144, 4096),
        (6145, 6145), (7000, 7000), (8192, 8192), (22243, 22243),
    ],
)
def test_prefill_tail_cap(neuron_scheduler, remaining, expected):
    neuron_scheduler.num_batched_tokens_buckets = BUCKETS
    assert neuron_scheduler._prefill_tail_cap(remaining) == expected


@pytest.mark.parametrize(
    "enabled,length,chunks",
    [
        (True, 22243, [8192, 8192, 4096, 1763]),
        (True, 21500, [8192, 8192, 4096, 1020]),
        (True, 7000, [7000]),
        (True, 2500, [2048, 452]),
        (False, 22243, [8192, 8192, 5859]),
    ],
)
def test_async_schedule(
    monkeypatch, mock_vllm_config, mock_kv_cache_config, enabled, length, chunks
):
    if enabled:
        monkeypatch.setenv(FLAG, "1")
    else:
        monkeypatch.delenv(FLAG, raising=False)
    cfg = mock_vllm_config
    cfg.model_config.max_model_len = 32768
    cfg.scheduler_config.max_num_scheduled_tokens = 8192
    cfg.scheduler_config.max_num_batched_tokens = 8192
    cfg.additional_config = {"neuron_config": {"num_batched_tokens_buckets": BUCKETS}}
    scheduler = NeuronAsyncScheduler(cfg, mock_kv_cache_config, Mock(), block_size=32)
    request = Request("prompt", [1] * length, SamplingParams(max_tokens=1), None)
    scheduler.add_request(request)
    for count in chunks:
        output = scheduler.schedule()
        assert output.num_scheduled_tokens == {"prompt": count}
        padded = next(bucket for bucket in BUCKETS if bucket >= count)
        assert output.num_scheduled_tokens_padded == {"prompt": padded}
        assert scheduler.max_num_scheduled_tokens == 8192
    assert request.num_computed_tokens == length


def test_cached_tail_respects_snapshot_and_interleave(neuron_scheduler):
    scheduler = neuron_scheduler
    scheduler._tail_cap_enabled = True
    scheduler.num_batched_tokens_buckets = BUCKETS
    request = Mock(num_computed_tokens=0, num_prompt_tokens=13308)
    split = scheduler._mamba_block_aligned_split
    # The local and external hits leave 5116 tokens to compute.
    assert split(request, 5116, 6144, 2048) == 4096
    scheduler._dn_snapshots = table = Mock()
    table.split_end.return_value = 10240
    assert split(request, 5116, 6144, 2048) == 2048
    table.split_end.assert_called_once_with(
        8192, 12288, 13308, request.shared_prefix_boundary
    )
    scheduler._dn_snapshots = None
    scheduler._interleaved_prefill = request
    assert split(request, 5116, 6144, 2048) == 5116
