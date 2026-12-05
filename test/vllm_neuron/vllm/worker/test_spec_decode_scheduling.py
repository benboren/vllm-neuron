# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch

from vllm_neuron.vllm.worker.neuron_model_runner import (
    AsyncNeuronModelRunnerOutput,
    ExecuteModelState,
    NeuronModelRunner,
)
from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker


@pytest.mark.parametrize(("maximum", "should_propose"), [(0, True), (26, False)])
def test_sample_tokens_uses_host_maximum(maximum, should_propose):
    runner = Mock(
        is_pooling_model=False,
        is_spec_decode=True,
        is_mtp_spec=True,
        on_device_sampling=True,
        use_async_scheduling=True,
        max_model_len=32,
        _debug_logits_dir=None,
        _group_spec_enabled=False,
        async_execution_buffer={},
    )
    runner.drafter.num_speculative_tokens = 2
    runner.input_batch.num_reqs = 1
    runner._bookkeeping_sync.return_value = (["req"], {"req": 0})
    runner.vllm_config.kv_transfer_config = None
    positions = Mock(spec=torch.Tensor)
    positions.max.side_effect = AssertionError("sampling reduced device positions")
    runner.execute_model_state = ExecuteModelState(
        scheduler_output=Mock(decode_snapshot_ops=None),
        logits=torch.zeros(1),
        spec_decode_metadata=None,
        positions=positions,
        input_ids=torch.zeros(1, dtype=torch.long),
        aux_hidden_states=[],
        max_position_cpu=maximum,
    )

    output = NeuronModelRunner.sample_tokens(runner, None)

    assert isinstance(output, AsyncNeuronModelRunnerOutput)
    positions.max.assert_not_called()
    assert runner._propose_draft_token_ids.called == should_propose


@pytest.mark.parametrize("native_compile_only", [False, True])
def test_decode_trace_jobs_group_spec_before_recovery(native_compile_only):
    worker = Mock()
    worker.vllm_config.use_v2_model_runner = False
    worker.model_runner.device = torch.device("cpu")
    worker.model_runner._build_decode_synthetic_inputs.side_effect = (
        lambda batch, length, **kwargs: (
            kwargs["spec_decode_enabled"],
            batch,
            kwargs["ctx_bucket"],
            kwargs.get("decode_token_threshold"),
        )
    )
    worker._build_trace_job.side_effect = lambda inputs, **kwargs: inputs

    jobs = NeuronWorker._build_decode_trace_jobs(
        worker, [(1, 512), (2, 256), (2, 512)], native_compile_only=native_compile_only
    )

    assert jobs == [
        (True, 2, 512, None),
        (True, 2, 256, None),
        (True, 1, 512, None),
        (False, 2, 512, 1),
        (False, 2, 256, 1),
        (False, 1, 512, 1),
    ]
