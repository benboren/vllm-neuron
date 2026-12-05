# SPDX-License-Identifier: Apache-2.0
"""The runner gives each prefill step the snapshot rows that the scheduler chose.

The scheduler puts ``deltanet_snapshot_ops`` (request id -> ``(restore_row,
save_row)``) on the scheduler output. The runner keeps the map of the step and
builds the ``deltanet_snapshot_rows`` input of the prefill graph from it. Row 0
means "none".

CPU-only; no Neuron device.
"""

from io import BytesIO
from types import SimpleNamespace

import pytest
import torch

from vllm_neuron import envs
from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner


def _runner(req_ids: list[str]) -> NeuronModelRunner:
    """Build the smallest runner that the builder reads. Skip `__init__`."""
    runner = object.__new__(NeuronModelRunner)
    runner.device = torch.device("cpu")
    runner.input_batch = SimpleNamespace(req_ids=req_ids, num_reqs=len(req_ids))
    return runner


def test_the_rows_of_the_prefill_request_are_given():
    runner = _runner(["req-b"])
    runner._deltanet_snapshot_ops = {"req-a": (1, 0), "req-b": (2, 3)}
    assert runner._build_deltanet_snapshot_rows().tolist() == [2, 3]


def test_a_request_with_no_op_gets_row_0():
    runner = _runner(["req-c"])
    runner._deltanet_snapshot_ops = {"req-a": (1, 0)}
    assert runner._build_deltanet_snapshot_rows().tolist() == [0, 0]


def test_a_runner_without_the_map_gets_row_0():
    """A test can build a runner that skips __init__, so the map can be missing."""
    runner = _runner(["req-a"])
    assert runner._build_deltanet_snapshot_rows().tolist() == [0, 0]


def test_the_rows_are_int64():
    runner = _runner(["req-a"])
    runner._deltanet_snapshot_ops = {"req-a": (1, 2)}
    assert runner._build_deltanet_snapshot_rows().dtype == torch.long


def test_in_graph_snapshot_rows(monkeypatch):
    monkeypatch.setenv("VLLM_NEURON_BACKEND_DELTANET_IN_GRAPH_SNAPSHOT", "1")
    runner = _runner(["req-b"])
    rows = runner._build_deltanet_snapshot_rows()
    assert rows.tolist() == [0, 0, 128]
    assert rows.dtype == torch.int32
    runner._deltanet_snapshot_ops = {"req-b": (2, 3, 384)}
    assert runner._build_deltanet_snapshot_rows().tolist() == [2, 3, 384]


def test_decode_snapshot_copy_bypasses_precompile_package(monkeypatch):
    from torch._dynamo import config
    from torch._dynamo.guards import GuardsStatePickler
    from torch._dynamo.package import DynamoCache, load_guards_state

    class Model(torch.nn.Module):
        def save_decode_deltanet_snapshot(self, slot, column, row):
            return (self.snapshot.index_copy_(0, row, slot + column),)

    runner = _runner([])
    model = Model()
    model.register_buffer("snapshot", torch.zeros(2, dtype=torch.long))
    with config.patch(caching_precompile=False):
        runner.model = torch.compile(model, backend="eager")
    runner.compile_options = {}
    runner._decode_snapshot_copy = None

    # A dtype marked missing in the guard pickle breaks meta tensor rebuild.
    state = BytesIO()
    dtype = torch.float32
    GuardsStatePickler({}, {}, {id(dtype): dtype}, state).dump(
        torch.empty(1, device="meta", dtype=dtype)
    )

    def load_snapshot_package(fn):
        assert fn == model.save_decode_deltanet_snapshot
        return load_guards_state(state.getvalue())

    def backend(graph, inputs):
        assert not config.caching_precompile  # Lazy trace on the first copy.
        return graph.forward

    monkeypatch.setattr(DynamoCache, "load", load_snapshot_package)
    monkeypatch.setattr(envs, "VLLM_NEURON_CPU_MODE", False)
    monkeypatch.setattr(envs, "get_compile_backend_name", lambda: backend)
    with config.patch(caching_precompile=True):
        with pytest.raises(TypeError, match="dtype.*_Missing"):
            torch.compile(runner.model.save_decode_deltanet_snapshot, backend=backend)
        runner._initialize_decode_snapshot_copy()
        assert config.caching_precompile
        runner._copy_decode_snapshot(2, 3, 1)
        assert model.snapshot.tolist() == [0, 5]
        assert config.caching_precompile
