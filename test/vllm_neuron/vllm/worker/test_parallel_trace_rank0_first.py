# SPDX-License-Identifier: Apache-2.0
import multiprocessing
import os
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch.distributed as dist
from libtorch_neuronx_lite.compile import parallel_trace as pool

from vllm_neuron import envs
from vllm_neuron.parallel import neuron_parallel_state
from vllm_neuron.vllm.worker import neuron_worker

FLAG = "VLLM_NEURON_PARALLEL_TRACE_RANK0_FIRST"


def test_env_default_and_override(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    assert envs.VLLM_NEURON_PARALLEL_TRACE_RANK0_FIRST is False
    monkeypatch.setenv(FLAG, "1")
    assert envs.VLLM_NEURON_PARALLEL_TRACE_RANK0_FIRST is True
    monkeypatch.setenv(FLAG, "0")
    assert envs.VLLM_NEURON_PARALLEL_TRACE_RANK0_FIRST is False


def _run_rank(rank, root, failure, waiting, release, results):
    dist.init_process_group(
        "gloo",
        init_method=f"file://{root}/store",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=15),
    )
    worker = object.__new__(neuron_worker.NeuronWorker)
    worker.rank = rank
    tp = SimpleNamespace(
        ranks=list(range(4)),
        world_size=4,
        rank_in_group=rank,
        cpu_group=dist.group.WORLD,
    )
    jobs = [(None, {})]
    open_pid = os.pidfd_open

    def watch(pid):
        fd = open_pid(pid)
        waiting[rank - 1].set()
        return fd

    def trace(*, jobs, parent_rank, native_compile_only):
        assert jobs == [(None, {})] and parent_rank == rank and native_compile_only
        if rank == 0:
            for event in waiting:
                assert event.wait(10)
            assert not (Path(worker._trace_status_dir.name) / "status").exists()
            if failure == "death":
                os._exit(73)
            if failure == "exception":
                raise ValueError("lane failed")
        results.put(("trace", rank, time.monotonic_ns()))

    with (
        patch.object(neuron_worker, "get_tp_group", return_value=tp),
        patch.object(neuron_parallel_state, "get_node_group", return_value=tp),
        patch.object(pool, "parallel_trace", trace),
        patch.object(os, "pidfd_open", watch),
    ):
        try:
            worker._run_parallel_trace_jobs(jobs, native_compile_only=True)
            outcome = "success"
        except Exception as exc:
            outcome = f"{type(exc).__name__}: {exc}"
        if rank == 0:
            status = Path(worker._trace_status_dir.name) / "status"
            results.put(("status", rank, (str(status), status.read_text())))
        results.put(("outcome", rank, outcome))
        assert release.wait(15)
    dist.destroy_process_group()


@pytest.mark.skipif(
    not hasattr(os, "pidfd_open"), reason="this Python is built without os.pidfd_open"
)
@pytest.mark.parametrize("failure", [None, "exception", "death"])
def test_four_ranks(tmp_path, monkeypatch, failure):
    monkeypatch.setenv(FLAG, "1")
    monkeypatch.setenv("VLLM_NEURON_DISABLE_PARALLEL_TRACE", "0")
    # Give the forked workers an isolated temporary directory.
    monkeypatch.setattr(neuron_worker.tempfile, "tempdir", str(tmp_path))
    ctx = multiprocessing.get_context("fork")
    waiting = [ctx.Event() for _ in range(3)]
    release = ctx.Event()
    results = ctx.Queue()
    workers = [
        ctx.Process(
            target=_run_rank, args=(rank, tmp_path, failure, waiting, release, results)
        )
        for rank in range(4)
    ]
    for process in workers:
        process.start()
    try:
        records = {"trace": {}, "outcome": {}, "status": {}}
        expected = 3 if failure == "death" else 4
        while len(records["outcome"]) < expected:
            kind, rank, value = results.get(timeout=20)
            records[kind][rank] = value
        outcomes = records["outcome"]
        if failure == "death":
            assert all(
                "RuntimeError: Trace leader" in value for value in outcomes.values()
            )
            assert not records["trace"]
        else:
            name, status = records["status"][0]
            assert Path(name).parent.parent == tmp_path
            if failure:
                assert status == "ERROR\nValueError: lane failed"
                assert outcomes[0] == "ValueError: lane failed"
                assert all(
                    outcomes[r].startswith("RuntimeError:") and status in outcomes[r]
                    for r in range(1, 4)
                )
                assert not records["trace"]
            else:
                assert status == "OK" and set(outcomes.values()) == {"success"}
                times = records["trace"]
                assert all(times[0] < times[r] for r in range(1, 4))
    finally:
        release.set()
        for process in workers:
            process.join(5)
            if process.is_alive():
                process.kill()
                process.join()
    expected_exitcodes = [73, 0, 0, 0] if failure == "death" else [0] * 4
    assert [p.exitcode for p in workers] == expected_exitcodes


@pytest.mark.parametrize(
    ("flag", "initialized", "world_size", "tp_size"),
    [("0", True, 4, 4), ("1", True, 1, 1), ("1", False, 4, 4), ("1", True, 4, 1)],
)
def test_bypass(monkeypatch, flag, initialized, world_size, tp_size):
    monkeypatch.setenv(FLAG, flag)
    monkeypatch.setenv("VLLM_NEURON_DISABLE_PARALLEL_TRACE", "0")
    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(dist, "get_world_size", lambda: world_size)
    monkeypatch.setattr(
        neuron_worker, "get_tp_group", lambda: SimpleNamespace(world_size=tp_size)
    )
    monkeypatch.setattr(dist, "all_gather_object", Mock(side_effect=AssertionError))
    monkeypatch.setattr(
        neuron_worker.tempfile, "TemporaryDirectory", Mock(side_effect=AssertionError)
    )
    trace = Mock()
    monkeypatch.setattr(pool, "parallel_trace", trace)
    worker = object.__new__(neuron_worker.NeuronWorker)
    worker.rank = 0
    assert worker._run_parallel_trace_jobs([], native_compile_only=True)
    trace.assert_called_once_with(jobs=[], parent_rank=0, native_compile_only=True)


def test_rank0_first_env_accepts_string_booleans(monkeypatch):
    from vllm_neuron import envs

    monkeypatch.delenv("VLLM_NEURON_PARALLEL_TRACE_RANK0_FIRST", raising=False)
    assert envs.VLLM_NEURON_PARALLEL_TRACE_RANK0_FIRST is False
    for raw, expected in [("false", False), ("0", False), ("true", True), ("1", True), ("", False)]:
        monkeypatch.setenv("VLLM_NEURON_PARALLEL_TRACE_RANK0_FIRST", raw)
        assert envs.VLLM_NEURON_PARALLEL_TRACE_RANK0_FIRST is expected


def test_missing_pidfd_open_gives_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.delattr(os, "pidfd_open", raising=False)
    with pytest.raises(RuntimeError, match="needs os.pidfd_open"):
        neuron_worker._wait_for_trace_leader(
            tmp_path / "status", os.getpid(), os.getppid()
        )
