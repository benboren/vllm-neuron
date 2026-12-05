# SPDX-License-Identifier: Apache-2.0
"""Rank-zero TP=4 checkpoint regressions and an optional full-load benchmark.

Set FP8_BOOT_BENCH_CACHE to an empty directory on the desired filesystem and
run test_rank_zero_benchmark twice in separate CPU pytest processes with -s.
On the 12-vCPU host, with three PyTorch threads and the real 64-layer checkpoint,
the original loader took 115.572 s. Building the layer cache took 130.296 s.
Warm load plus touching all weight pages took 0.735 s (8.384 GiB peak RSS),
or 20.631 s (8.380 GiB) after POSIX_FADV_DONTNEED on the converted files.
"""

import os
import resource
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from safetensors.torch import save_file

from vllm_neuron.model.qwen3_5 import fp8_loader, model_bf16, model_fp8
from vllm_neuron.model.qwen3_5.config import Qwen3_5Config
from vllm_neuron.model.qwen3_5.fp8_loader import load_fp8_weights

_CHECKPOINT_ENV = os.getenv("VLLM_NEURON_TEST_QWEN3_5_FP8_CHECKPOINT")
CHECKPOINT = Path(_CHECKPOINT_ENV) if _CHECKPOINT_ENV else None
requires_checkpoint = pytest.mark.skipif(
    CHECKPOINT is None
    or not CHECKPOINT.is_dir()
    or os.getenv("VLLM_NEURON_CPU_MODE") != "1",
    reason="requires CPU mode and VLLM_NEURON_TEST_QWEN3_5_FP8_CHECKPOINT",
)


def _model(layers, **config):
    group = SimpleNamespace(world_size=4, rank_in_group=0, device_group=None)
    with (
        patch.object(model_bf16, "get_tp_group", return_value=group),
        patch.object(torch.distributed, "is_initialized", return_value=True),
        patch.object(torch.distributed, "get_world_size", return_value=4),
        patch.object(torch.distributed, "get_rank", return_value=0),
        torch.device("meta"),
    ):
        return model_fp8.Qwen3_5ForCausalLMFp8(
            Qwen3_5Config(num_hidden_layers=layers, **config)
        )


@requires_checkpoint
def test_real_rank_zero(tmp_path, monkeypatch):
    reference = _model(4)
    # A custom assignment callback bypasses the cache for the reference.
    load_fp8_weights(
        reference,
        CHECKPOINT,
        "cpu",
        tmp_path,
        lambda *args: model_fp8._assign_projection(*args),
    )
    for warm in (False, True):
        if warm:
            monkeypatch.setattr(
                model_fp8,
                "_BlockWeight",
                Mock(side_effect=AssertionError("unexpected reconversion")),
            )
        actual = _model(4)
        actual.load_weights(CHECKPOINT, "cpu", tmp_path)
        state = actual.state_dict()
        for name, expected in reference.state_dict().items():
            value = state[name]
            assert value.dtype == expected.dtype and value.shape == expected.shape, name
            assert torch.equal(
                value.contiguous().reshape(-1).view(torch.uint8),
                expected.contiguous().reshape(-1).view(torch.uint8),
            ), name
        del actual, state


def test_fp8_lm_head_cache(tmp_path, monkeypatch):
    weights = {
        "model.embed_tokens.weight": torch.randn(512, 128).bfloat16(),
        "model.norm.weight": torch.ones(128).bfloat16(),
        "lm_head.weight": torch.randn(512, 128).bfloat16(),
    }
    filename = "model.safetensors"
    save_file(weights, tmp_path / filename)
    files = dict.fromkeys(weights, filename)
    paths = []
    for enabled in (False, True, True):
        monkeypatch.setenv("VLLM_NEURON_QWEN3_5_FP8_LM_HEAD", str(int(enabled)))
        model = _model(0, hidden_size=128, vocab_size=512, tie_word_embeddings=False)
        path = fp8_loader._cache_path(
            tmp_path, files, model, tmp_path, model_fp8._assign_projection
        )
        if len(paths) == 2:
            assert path == paths[1]
            assert (path / "lm_head.safetensors").is_file()
            monkeypatch.setattr(
                model_fp8,
                "_assign_projection",
                Mock(side_effect=AssertionError("unexpected head conversion")),
            )
        paths.append(path)
        model.load_weights(tmp_path, "cpu", tmp_path)
        expected = weights["lm_head.weight"][:128]
        if enabled:
            scale = expected.float().abs().amax(dim=1) / model_fp8.FP8_MAX
            torch.testing.assert_close(model.lm_head.proj_scale, scale[None].bfloat16())
            quantized = (expected.T.float() / scale).to(model_fp8.FP8)
            assert torch.equal(model.lm_head.proj_weight.float(), quantized.float())
        else:
            torch.testing.assert_close(model.lm_head.weight, expected)
    assert paths[0] != paths[1]


@pytest.mark.skipif(
    "FP8_BOOT_BENCH_CACHE" not in os.environ, reason="opt-in full-rank benchmark"
)
@requires_checkpoint
def test_rank_zero_benchmark():
    model = _model(64)
    cache = Path(os.environ["FP8_BOOT_BENCH_CACHE"])
    warm = any(cache.glob("vllm-neuron-fp8/*/63.safetensors"))
    start = time.perf_counter()
    load_fp8_weights(model, CHECKPOINT, "cpu", cache, model_fp8._assign_projection)
    loaded = time.perf_counter() - start
    # Fault every mapped page before reporting wall time and peak resident memory.
    for tensor in model.state_dict().values():
        tensor.contiguous().reshape(-1).view(torch.uint8)[::4096].sum().item()
    resident = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(
        f"warm={warm} load={loaded:.3f}s resident={resident:.3f}s peak={peak:.3f} GiB"
    )
    assert peak < 12
    if warm:
        assert resident < 25


def test_native_sequential_extract_skips_unused_inputs(monkeypatch):
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    monkeypatch.setenv("VLLM_NEURON_DISABLE_PARALLEL_TRACE", "1")
    NeuronWorker._extract_graphs(
        SimpleNamespace(),
        skip_prefill=False,
        skip_decode=False,
        skip_encoder=False,
        native_compile_only=True,
    )


@pytest.mark.parametrize(
    "package_enabled,entries,reload",
    [
        (False, {"new": 1}, False),
        (True, {}, False),
        (True, {"new": 1}, True),
        (True, None, True),
    ],
)
def test_native_package_warmup(package_enabled, entries, reload, monkeypatch):
    from torch._dynamo.precompile_context import PrecompileContext

    from vllm_neuron.vllm import inductor_cache
    from vllm_neuron.vllm.worker import neuron_worker

    monkeypatch.setattr(PrecompileContext, "_dynamo_cache_entries", entries)
    # Exercise native scheduling with host-only spies for every runtime action.
    runner = Mock(
        model=object(),
        mm_encoder_only=False,
        mm_language_model_only=False,
        is_pooling_model=False,
        encoder_neuron_config=None,
        neuron_config=SimpleNamespace(
            tensor_capture=False,
            num_batched_tokens_buckets=[256],
            num_seqs_buckets=[16],
        ),
    )
    worker = Mock(
        model_runner=runner,
        _manifest_writer=None,
        _startup_start_time=time.perf_counter(),
        vllm_config=SimpleNamespace(model_config=SimpleNamespace(model="cpu-test")),
    )
    flags = SimpleNamespace(
        is_native_backend=lambda: True,
        VLLM_NEURON_CPU_MODE=False,
        VLLM_NEURON_CPU_COMPILE=False,
        VLLM_NEURON_DISABLE_PARALLEL_TRACE=False,
        VLLM_NEURON_SKIP_PREFILL_DECODE_WARMUP=False,
        VLLM_NEURON_SKIP_PREFILL_WARMUP=False,
        VLLM_NEURON_SKIP_DECODE_WARMUP=False,
        VLLM_NEURON_PROFILE_WARMUP_DECODE=False,
    )
    monkeypatch.setattr(neuron_worker, "envs", flags)
    barrier = Mock()
    monkeypatch.setattr(neuron_worker, "tp_barrier", barrier)
    monkeypatch.setattr(
        inductor_cache, "caching_precompile_enabled", lambda: package_enabled
    )
    neuron_worker.NeuronWorker.compile_or_warm_up_model(worker)
    barrier.assert_called_once()
    assert runner.redecorate_compiled_model.call_count == int(reload)
    worker._warmup_prefill.assert_called_once()
    worker._warmup_decode.assert_called_once()


@pytest.mark.parametrize("method,k", [("mtp", 5), ("mtp", 0), ("eagle3", 5)])
def test_native_drafter_trace_shapes(method, k):
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    runner = Mock(
        speculative_config=SimpleNamespace(method=method, num_speculative_tokens=k)
    )
    runner._build_warmup_attention_metadata.side_effect = lambda **kwargs: kwargs
    runner._build_prefill_synthetic_inputs.return_value = {"attn_metadata": "prefill"}
    batches = [1, 2, 4]
    contexts = [16384, 32768, 65536, 131072]
    pairs = [(b, c) for b in batches for c in contexts]
    worker = object.__new__(NeuronWorker)
    worker.model_runner = runner
    jobs = worker._build_drafter_trace_jobs([(128, 8192)] * 2, pairs + pairs)
    prefill, *decode = jobs
    assert prefill == (
        runner.drafter.warmup,
        {"num_tokens": 128, "num_reqs": 1, "attn_metadata": "prefill"},
    )
    expected = {(b * (k + 1), b, c, None) for b, c in pairs}
    if method == "mtp" and k:
        expected.update((b, b, c, 1) for b, c in pairs)
    assert len(decode) == len(expected)
    for fn, kwargs in decode:
        assert fn == runner.drafter.warmup
        meta = kwargs["attn_metadata"]
        shape = (kwargs["num_tokens"], kwargs["num_reqs"])
        assert shape == (meta["num_tokens"], meta["num_reqs"])
        expected.remove((*shape, meta["ctx_bucket"], meta.get("decode_token_threshold")))
    assert not expected


def test_precompile_save_writes_packages_once(monkeypatch):
    from torch._dynamo.precompile_context import PrecompileContext
    from torch.compiler._cache import CacheArtifactManager

    from vllm_neuron.vllm import inductor_cache

    save = Mock()
    # The Neuron MegaCache serializer synchronizes the device.
    monkeypatch.setattr(CacheArtifactManager, "serialize", Mock(return_value=None))
    monkeypatch.setattr(
        PrecompileContext, "_dynamo_cache_entries", {"target": 1, "draft": 2}
    )
    monkeypatch.setattr(PrecompileContext, "save_to_dynamo_cache", save)
    with torch._dynamo.config.patch(caching_precompile=True):
        assert inductor_cache.save_compile_cache_artifacts() == 2
    save.assert_called_once_with()


@pytest.mark.parametrize("native", [True, False])
def test_model_load_decorates_only_active_backends(monkeypatch, native):
    from vllm_neuron.vllm.spec_decode import eagle
    from vllm_neuron.vllm.worker import neuron_model_runner as runner_module

    class Model(torch.nn.Module):
        @classmethod
        def from_configs(cls, *args, **kwargs):
            return cls()

    hf = SimpleNamespace(hidden_size=4)
    config = Mock()
    config.model_config.enforce_eager = False
    config.model_config.hf_config = hf
    config.model_config.model = "test"
    config.optimization_level.value = 1
    config.cache_config.cache_dtype = "auto"
    runner = SimpleNamespace(
        vllm_config=config,
        encoder_neuron_config=None,
        neuron_config=SimpleNamespace(),
        uses_mrope=False,
        is_spec_decode=False,
        nki_in_graph_sampling=False,
        use_async_scheduling=False,
        drafter=None,
    )
    env = runner_module.envs
    monkeypatch.setattr(env, "is_native_backend", lambda: native)
    monkeypatch.setattr(env, "VLLM_NEURON_CPU_COMPILE", True)
    monkeypatch.setattr(env, "VLLM_NEURON_CPU_MODE", False)
    monkeypatch.setattr(env, "get_compile_backend_name", lambda: "serving_backend")
    monkeypatch.setattr(
        eagle.libtorch_envs, "NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND", False
    )
    monkeypatch.setattr(
        runner_module.ModelRegistry, "resolve_model_cls", lambda *a, **kw: (Model, None)
    )
    monkeypatch.setattr(eagle, "get_models", lambda: {"test": Model})
    runner._compile_model = runner_module.NeuronModelRunner._compile_model.__get__(
        runner
    )
    compile_spy = Mock(side_effect=lambda model, **kwargs: model)
    monkeypatch.setattr(torch, "compile", compile_spy)
    previous_limit = torch._dynamo.config.cache_size_limit
    with torch._dynamo.config.patch(cache_size_limit=previous_limit):
        runner_module.NeuronModelRunner.load_model(runner)
    draft = SimpleNamespace(
        vllm_config=config,
        draft_model_config=SimpleNamespace(architecture="test", hf_config=hf),
        on_device_sampling=False,
        method="mtp",
        num_speculative_tokens=5,
        kv_fill_only=False,
    )
    eagle.EagleProposer.compile_and_load_draft_model(draft, 64, 4)
    expected = ["serving_backend"]
    if not native:
        expected.insert(0, "neuron_libtorch_graph_capture")
    assert [call.kwargs["backend"] for call in compile_spy.call_args_list] == expected * 2
    assert (runner.capture_backend_model is None) == native
    assert (draft.capture_backend_model is None) == native


def test_decode_compile_targets_deduplicate_fallback():
    from vllm_neuron.vllm.worker.neuron_worker import NeuronWorker

    runner = SimpleNamespace(
        max_model_len=65536,
        neuron_config=SimpleNamespace(
            num_seqs_buckets=[2, 4, 2],
            decode_context_length_buckets=[32768, 65536],
        ),
    )
    targets = NeuronWorker._decode_compile_targets(SimpleNamespace(model_runner=runner))
    assert targets == [(2, 32768), (2, 65536), (4, 32768), (4, 65536)]
