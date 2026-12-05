# SPDX-License-Identifier: Apache-2.0
import contextlib
import logging
import os
import re
import time

import torch
import torch.nn as nn
from vllm.v1.attention.backend import AttentionMetadata
from vllm.config import VllmConfig
from vllm.distributed.parallel_state import get_world_group
from vllm.v1.kv_cache_interface import KVCacheConfig

from vllm_neuron import envs
from libtorch_neuronx_lite import envs as libtorch_envs
from libtorch_neuronx_lite.compile.capture_backend import CaptureComplete
from libtorch_neuronx_lite.compile.compiler_args import (
    apply_scoped_compiler_args,
    scoped_compiler_args,
)
from vllm_neuron.utils.compiler_args_ctx import with_optimization_level
from vllm_neuron.utils.neuron_utils import model_forward_context
from vllm_neuron.metrics import (
    COMPILATION_TIME,
    MODEL_LOAD_SIZE,
    MODEL_LOAD_TIME,
    NEFF_EXECUTION_COUNT,
)
from vllm_neuron.model.neuron_config import (
    NeuronConfig,
    OnDeviceSamplingConfig,
)
from vllm_neuron.model.registry import get_models

logger = logging.getLogger(__name__)


def _mtp_chunk_inputs(ids, prior, last, start, sampled):
    # Eager scalar arithmetic on a native Neuron tensor falls back to CPU.
    shifted = torch.cat((ids[1:], ids[-1:]))
    local_last = (last - start.reshape(1)).clamp(0, ids.shape[0] - 1)
    return shifted, prior + start, local_last, sampled.int()


class EagleProposer:
    pad_b1_to_b2: bool = False
    _chunk_inputs = staticmethod(_mtp_chunk_inputs)
    _max_prefill_tokens: int | None = None
    _draft_prefill_opt_level: int | None = None

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        on_device_sampling: bool = True,
        pad_b1_to_b2: bool = False,
    ):
        self.vllm_config = vllm_config
        self.speculative_config = vllm_config.speculative_config
        assert self.speculative_config is not None

        self.draft_model_config = self.speculative_config.draft_model_config
        self.method = self.speculative_config.method
        assert self.method in ("mtp", "eagle3")

        self.device = device
        self.pad_b1_to_b2 = pad_b1_to_b2 and self.method == "mtp"
        if self.method == "mtp":
            self._max_prefill_tokens = envs.VLLM_NEURON_MTP_MAX_PREFILL_TOKENS
            if self._max_prefill_tokens and device.type == "neuron":
                self._chunk_inputs = torch.compile(
                    _mtp_chunk_inputs, backend=envs.get_compile_backend_name(),
                    dynamic=False, fullgraph=True,
                )
        self.on_device_sampling = on_device_sampling
        self.num_speculative_tokens = self.speculative_config.num_speculative_tokens
        buckets = os.getenv("VLLM_NEURON_MTP_PREFILL_SINGLE_MODULE_BUCKETS", "")
        self._draft_prefill_opt_level = (
            envs.VLLM_NEURON_PREFILL_OPT_LEVEL
            if envs.VLLM_NEURON_MTP_PREFILL_INHERIT_OPT_LEVEL
            else None
        )
        self._single_module_prefill_buckets = {
            int(bucket) for bucket in buckets.split(",") if bucket.strip()
        }
        # A pure kv_producer only fills the draft KV cache for the transfer; the
        # consumer never sees its drafts. kv_both decodes locally, so it keeps the
        # full pass.
        kv_cfg = vllm_config.kv_transfer_config
        self.kv_fill_only = bool(
            kv_cfg is not None and kv_cfg.is_kv_producer and not kv_cfg.is_kv_consumer
        )

        self.attn_layer_names: list[str] = []
        self.capture_backend_model = None

        # We pass rank as a tensor input to avoid it becoming a constant
        # TODO: Update dist.get_rank() to avoid becoming a constant during lowering, and remove this
        world_group = get_world_group()
        world_rank = world_group.rank if world_group else 0
        self.rank_tensor = torch.tensor(
            world_rank, dtype=torch.int32, device=self.device
        )

    def _build_noop_async_spec_correction_kwargs(
        self,
        num_tokens: int,
        num_reqs: int,
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Build no-op correction tensors for draft warmup/prefill.

        Async EAGLE draft correction runs inside the compiled draft NEFF. We
        pass dummy all-valid previous samples during warmup and non-spec
        proposal so the graph signature matches runtime while the correction
        itself is a no-op.

        Args:
            device: Override allocation device. Defaults to ``self.device``.
        """
        if device is None:
            device = self.device
        prev_sampled_token_ids = torch.zeros(
            num_reqs,
            self.num_speculative_tokens + 1,
            dtype=torch.int32,
            device=device,
        )
        prev_num_draft_tokens = torch.full(
            (num_reqs,),
            self.num_speculative_tokens,
            dtype=torch.int32,
            device=device,
        )
        assert num_reqs > 0
        assert num_tokens % num_reqs == 0
        tokens_per_req = num_tokens // num_reqs
        req_indices_per_token = (
            torch.arange(num_reqs, dtype=torch.int64)
            .repeat_interleave(tokens_per_req)
            .to(device)
        )

        return {
            "prev_sampled_token_ids": prev_sampled_token_ids,
            "prev_num_draft_tokens": prev_num_draft_tokens,
            "req_indices_per_token": req_indices_per_token,
        }

    def load_model(
        self,
        target_hidden_size: int,
        target_hidden_pad_groups: int = 1,
        compile_options: dict | None = None,
    ) -> None:
        # Load draft model
        target_num_layers = (
            self.vllm_config.model_config.hf_text_config.num_hidden_layers
            if self.method == "mtp"
            else self.vllm_config.model_config.hf_config.num_hidden_layers
        )
        self.model = self.compile_and_load_draft_model(
            start_layer_idx=target_num_layers,
            target_hidden_size=target_hidden_size,
            target_hidden_pad_groups=target_hidden_pad_groups,
            compile_options=compile_options,
        )
        logger.info("Completed compilation for draft model.")

        # Set draft model attn layer names
        draft_num_layers = (
            1
            if self.method == "mtp"
            else self.draft_model_config.hf_config.num_hidden_layers
        )
        self.attn_layer_names = [
            f"layers.{i}.self_attn"
            for i in range(target_num_layers, target_num_layers + draft_num_layers)
        ]

        # TODO some weights can be shared across target and draft models. e.g., embedding, lm_heads in certain cases

    def _build_synthetic_inputs(
        self,
        num_tokens: int,
        num_reqs: int,
        device: torch.device | None = None,
    ) -> dict:
        """
        Build synthetic inputs for the draft model. Shared by ``warmup`` and
        ``graph_extract`` so both trace the same code path.

        Args:
            num_tokens: Total number of tokens
            num_reqs: Number of requests in the batch
            device: Override device for synthetic tensors. Defaults to
                ``self.device``.

        Returns:
            dict: Keyword arguments for ``propose``-style forward calls
                  (excluding ``attn_metadata`` which the caller owns).
        """
        assert self.model is not None
        if device is None:
            device = self.device
        hidden_size = self.model.config.hidden_size

        # A decode step gives every request one accepted token plus the
        # speculated tokens. A prefill step gives one column. Both the sampled
        # token shape and the aux hidden state row count depend on this.
        is_decode_shape = num_tokens == num_reqs * (1 + self.num_speculative_tokens)

        # Create synthetic inputs
        target_token_ids = torch.ones(num_tokens, dtype=torch.int32).to(device)

        # Uses safe position values (zeros) to avoid KV cache overflow during recurrent passes.
        target_positions = torch.zeros(num_tokens, dtype=torch.long).to(device)

        # >>> PARALLELISM: on decode the draft slices the aux hidden states over
        # the TARGET MLP DP column, so size the synthetic tensor from that degree
        # and not the draft's. Too few rows and warmup compiles a shape the busy
        # ranks never dispatch. Prefill gets full rows, so it needs no scale. <<<
        target_mlp_dp_size = getattr(self.model, "target_mlp_dp_size", 1)
        hidden_state_rows = (
            num_tokens * target_mlp_dp_size if is_decode_shape else num_tokens
        )
        target_hidden_states = torch.ones(
            hidden_state_rows,
            hidden_size * (1 if self.method == "mtp" else 3),
            dtype=torch.bfloat16,
        ).to(device)

        # last_token_indices: index of last token for each request
        tokens_per_req = num_tokens // num_reqs
        last_token_indices = torch.tensor(
            [(i + 1) * tokens_per_req - 1 for i in range(num_reqs)], dtype=torch.long
        ).to(device)

        # raw_sampled_token_ids must be passed during
        # warmup so torch.compile traces the same code path as runtime.
        # Shape must match runtime: [num_reqs, 1] for prefill, [num_reqs, num_spec+1] for decode.
        if is_decode_shape:
            raw_sampled_cols = self.num_speculative_tokens + 1
        else:
            raw_sampled_cols = 1
        raw_sampled_token_ids = torch.ones(
            num_reqs, raw_sampled_cols, dtype=torch.int32
        ).to(device)

        return dict(
            target_token_ids=target_token_ids,
            target_positions=target_positions,
            target_hidden_states=target_hidden_states,
            last_token_indices=last_token_indices,
            raw_sampled_token_ids=raw_sampled_token_ids,
            **self._build_noop_async_spec_correction_kwargs(
                num_tokens, num_reqs, device=device
            ),
        )

    def warmup(
        self,
        num_tokens: int,
        num_reqs: int,
        attn_metadata: AttentionMetadata,
    ) -> None:
        """
        Warm up the draft model by calling propose() with synthetic inputs.

        Uses safe position values (zeros) to avoid KV cache overflow
        during recurrent passes.

        Args:
            num_tokens: Total number of tokens
            num_reqs: Number of requests in the batch
            attn_metadata: Full attention metadata
        """
        assert self.model is not None

        logger.info("EAGLE3 warmup: num_tokens=%d, num_reqs=%d", num_tokens, num_reqs)

        kwargs = self._build_synthetic_inputs(num_tokens, num_reqs)

        if num_tokens == self._max_prefill_tokens and num_reqs == 1:
            prior = attn_metadata[self.attn_layer_names[0]].get("cached_seq_len")
            if prior is not None and prior.device.type == "neuron":
                start = torch.tensor([[0]], dtype=torch.int32).to(prior.device)
                self._chunk_inputs(
                    kwargs["target_token_ids"], prior, kwargs["last_token_indices"],
                    start, kwargs["raw_sampled_token_ids"],
                )

        draft_output = self.propose(
            attn_metadata=attn_metadata,
            is_warmup=True,
            **kwargs,
        )
        # With async scheduling, propose() returns device tensor futures
        # (NrtaFuture). The warmup output is discarded, so read it back to CPU
        # to consume the future and dequeue the async request from the NRT
        # queue. propose() returns either a bare tensor or a (draft_token_ids,
        # drafts_only) tuple, so normalize before the readback. No-op otherwise
        # — the runtime path already materializes.
        if self.vllm_config.scheduler_config.async_scheduling:
            outputs = (
                draft_output
                if isinstance(draft_output, (tuple, list))
                else (draft_output,)
            )
            for out in outputs:
                if torch.is_tensor(out):
                    out.cpu()

    def dummy_draft_dispatch(
        self,
        num_tokens: int,
        num_reqs: int,
        attn_metadata: AttentionMetadata,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Dispatch the draft NEFF with synthetic inputs, without a readback.

        Run this on a DP rank that would otherwise not run the draft (idle, or a
        request that skips propose). It keeps the draft cross-DP collectives in
        lockstep with the busy ranks. This runs on the real step path, so it
        calls ``propose`` with ``is_warmup=False``: the call increments the NEFF
        execution metric and enters ``model_forward_context`` itself, the same
        as the real proposal. Unlike ``warmup``, it skips the blocking
        device-to-host ``.cpu()``, so it is safe on the async step path. The
        collective runs on dispatch, so the readback is not needed for lockstep.

        Keep the returned reference alive until the next execute. The value is
        the only live reference to the NEFF future, so a dropped reference frees
        the in-flight NRT input slices.

        Args:
            num_tokens: Total number of tokens.
            num_reqs: Number of requests in the batch.
            attn_metadata: Full attention metadata.

        Returns:
            The proposal output (device tensor futures under async scheduling).

        Example:
            >>> keepalive = proposer.dummy_draft_dispatch(16, 2, attn_metadata)
        """
        assert self.model is not None
        kwargs = self._build_synthetic_inputs(num_tokens, num_reqs)
        return self.propose(attn_metadata=attn_metadata, is_warmup=False, **kwargs)

    def graph_extract(
        self,
        num_tokens: int,
        num_reqs: int,
        attn_metadata: AttentionMetadata,
        device: torch.device | None = None,
    ) -> None:
        """
        Extract the draft model's HLO graph using the
        ``neuron_libtorch_graph_capture`` backend. Mirrors
        ``NeuronModelRunner.extract_prefill_graphs`` and swallows the
        ``CaptureComplete`` exception raised by the capture backend after
        a successful trace.

        Args:
            num_tokens: Total number of tokens
            num_reqs: Number of requests in the batch
            attn_metadata: Full attention metadata
            device: Override device for synthetic inputs. Defaults to
                ``self.device``.
        """
        if self.capture_backend_model is None:
            logger.debug(
                "Draft graph extraction skipped (capture_backend_model is None)"
            )
            return

        logger.info(
            "EAGLE3 graph capture: num_tokens=%d, num_reqs=%d", num_tokens, num_reqs
        )

        kwargs = self._build_synthetic_inputs(num_tokens, num_reqs, device=device)

        try:
            _ = self.propose(
                attn_metadata=attn_metadata,
                is_warmup=True,
                model_override=self.capture_backend_model,
                **kwargs,
            )
        except CaptureComplete:
            logger.debug(
                "Graph capture for draft model completed: num_tokens=%d, num_reqs=%d",
                num_tokens,
                num_reqs,
            )

    def validate_same_kv_cache_group(self, kv_cache_config: KVCacheConfig) -> None:
        """
        Validate that all eagle layers belong to the same KVCacheGroup.
        Need this assumption to ensure all eagle layers can use the same AttentionMetadata.
        TODO May extend to multiple AttentionMetadata in the future.
        """
        kv_cache_groups: dict[str, int] = {}
        for id, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
            for layer_name in kv_cache_group.layer_names:
                kv_cache_groups[layer_name] = id
        assert (
            len({kv_cache_groups[layer_name] for layer_name in self.attn_layer_names})
            == 1
        ), "All eagle layers should belong to the same kv cache group"

    # TODO this should be refactored to a centralized model loader
    def compile_and_load_draft_model(
        self,
        start_layer_idx: int,
        target_hidden_size: int,
        target_hidden_pad_groups: int = 1,
        compile_options: dict | None = None,
    ) -> nn.Module:
        # Detect P-EAGLE vs EAGLE3 based on checkpoint config.
        # P-EAGLE checkpoints have ptd_token_id; EAGLE3 ones don't.
        draft_hf_config = self.draft_model_config.hf_config
        is_peagle = hasattr(draft_hf_config, "ptd_token_id") and (
            draft_hf_config.ptd_token_id is not None
        )

        draft_model_arch = self.draft_model_config.architecture
        if is_peagle:
            # Strip any existing prefix and use PEagle
            base_arch = draft_model_arch.removeprefix("Eagle3")
            draft_model_arch = f"PEagle{base_arch}"
            logger.info(
                "Detected P-EAGLE draft model (ptd_token_id=%d, %d layers)",
                draft_hf_config.ptd_token_id,
                draft_hf_config.num_hidden_layers,
            )
        elif self.method == "eagle3" and not draft_model_arch.startswith("Eagle3"):
            draft_model_arch = f"Eagle3{draft_model_arch}"

        # Use vLLM Neuron's model registry to get the vLLM Neuron-specific model implementation
        vllm_neuron_models = dict(get_models())
        if draft_model_arch not in vllm_neuron_models:
            raise ValueError(
                f"Draft model architecture '{draft_model_arch}' not found in vLLM Neuron model registry. "
                f"Supported architectures: {list(vllm_neuron_models.keys())}"
            )
        model_cls = vllm_neuron_models[draft_model_arch]

        if self.method == "mtp":
            draft_hf_config = self.vllm_config.model_config.hf_config
        else:
            draft_hf_config = self.draft_model_config.hf_config

        # Set padding config if target has different (padded) hidden_size
        # This allows draft model to work with padded hidden states from target model
        if self.method != "mtp":
            draft_hf_config.unpadded_hidden_size = draft_hf_config.hidden_size
            if target_hidden_size != draft_hf_config.hidden_size:
                draft_hf_config.hidden_size = target_hidden_size
            # The draft reads the target's aux hidden states, so its fc (and the
            # optional input_norm) must use the target's padding layout. A wrong
            # value scrambles every input feature and the draft proposes noise.
            draft_hf_config.target_hidden_pad_groups = target_hidden_pad_groups
            logger.info(
                "Draft hidden layout: unpadded=%d padded=%d target_hidden_pad_groups=%d",
                draft_hf_config.unpadded_hidden_size,
                draft_hf_config.hidden_size,
                target_hidden_pad_groups,
            )

        # Override to greedy sampling for draft model.
        on_device_sampling_config = None
        if self.on_device_sampling:
            on_device_sampling_config = OnDeviceSamplingConfig(all_greedy=True)

        # The draft reuses the process-wide DP groups that the target sets up
        # and derives its embedding, lm_head, and mlp DP sizes from those groups
        # (see Eagle3LlamaModel). So the draft NeuronConfig does not carry the DP
        # sizes.
        neuron_config = NeuronConfig(
            on_device_sampling_config=on_device_sampling_config,
            num_speculative_tokens=self.num_speculative_tokens
            if self.method == "mtp"
            else 0,
        )

        cpu_compile = envs.VLLM_NEURON_CPU_COMPILE

        with torch.device("meta"):
            self.model = model_cls.from_configs(
                config=draft_hf_config,
                start_layer_idx=start_layer_idx,
                neuron_config=neuron_config,
            )
        self.model.num_speculative_tokens = self.num_speculative_tokens
        if self.method == "mtp" and (size := int(os.getenv("VLLM_NEURON_MTP_DRAFT_VOCAB_SIZE", "0"))):
            self.model.draft_vocab_size = size
            self.model.draft_checkpoint = self.speculative_config.model
        self.model.kv_fill_only = self.kv_fill_only
        load_start = time.perf_counter()
        if not cpu_compile:
            self.model.load_weights(
                self.speculative_config.model,
                self.device,
                self.vllm_config.load_config.download_dir,
            )

            logger.info("Moving draft model to device: %s", self.device)
            self.model = self.model.to(self.device)

            draft_model_name = self.speculative_config.model
            MODEL_LOAD_TIME.labels(model_name=draft_model_name).set(
                time.perf_counter() - load_start
            )
            MODEL_LOAD_SIZE.labels(model_name=draft_model_name).set(
                sum(p.nbytes for p in self.model.parameters())
            )
        else:
            if hasattr(self.model, "load_weights_lite"):
                self.model.load_weights_lite(
                    self.speculative_config.model,
                    torch.device("cpu"),  # cpu needed getting compile time constants
                    self.vllm_config.load_config.download_dir,
                )
                logger.info(
                    "Light weight loading complete for draft model CPU compilation."
                )
            logger.info(
                "CPU Compilation is enabled. Skipping full weight loading for draft model."
            )
            # Explicit call to force all buffers to use meta.
            self.model = self.model.to("meta")

        # Check for debug mode environment variable
        # Set VLLM_NEURON_DEBUG_MODE=1 to disable fullgraph for debugging (allows print statements)
        debug_mode = envs.VLLM_NEURON_DEBUG_MODE
        fullgraph_enabled = not debug_mode

        logger.info("Compiling draft model with vllm_neuron backend")
        compile_backend = envs.get_compile_backend_name()

        cpu_mode = envs.VLLM_NEURON_CPU_MODE
        eager_mode = self.vllm_config.model_config.enforce_eager
        skip_graph_capture_backend = envs.is_native_backend() or (
            libtorch_envs.NEURON_LIBTORCH_DISABLE_GRAPH_CAPTURE_BACKEND
        )
        compile_kwargs: dict = {"fullgraph": fullgraph_enabled}
        if compile_options is not None:
            compile_kwargs["options"] = compile_options

        if eager_mode or cpu_mode or debug_mode or skip_graph_capture_backend:
            logger.debug(
                "Draft model graph capture backend disabled "
                "(eager/cpu/debug/skip_graph_capture_backend)."
            )
            self.capture_backend_model = None
        else:
            self.capture_backend_model = torch.compile(
                self.model,
                backend="neuron_libtorch_graph_capture",
                **compile_kwargs,
            )

        # Kept so the runner can wrap the draft model again after the package flush.
        self.compile_kwargs = {"backend": compile_backend, **compile_kwargs}
        return torch.compile(self.model, **self.compile_kwargs)

    def propose(
        self,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        last_token_indices: torch.Tensor,
        attn_metadata: AttentionMetadata,
        raw_sampled_token_ids: torch.Tensor,
        prev_sampled_token_ids: torch.Tensor | None = None,
        prev_num_draft_tokens: torch.Tensor | None = None,
        req_indices_per_token: torch.Tensor | None = None,
        is_warmup: bool = False,
        model_override: nn.Module | None = None,
    ) -> torch.Tensor:
        assert self.model is not None

        # Pick the device every kwarg gets routed to before the model
        # call. Two distinct cases collapse here:
        #   * Meta-device callers (parallel-trace fork children) pass
        #     meta inputs and must stay on meta — re-routing to
        #     ``self.device`` would call NRT in NRT_STATE_CHILD.
        #   * Runtime callers often pass CPU inputs (sampling state,
        #     scheduler-built tensors). The compiled graph expects
        #     Neuron-device inputs, so CPU has to be promoted to
        #     ``self.device`` or torch.compile's dispatch-key guard
        #     fails the call under ``fail_on_recompile``.
        target_device = (
            torch.device("meta")
            if target_token_ids.device.type == "meta"
            else self.device
        )

        batch_size = last_token_indices.shape[0]
        num_tokens = target_token_ids.shape[0]
        if num_tokens == 0:
            return torch.empty(
                (batch_size, self.num_speculative_tokens),
                device=target_token_ids.device,
                dtype=torch.int32,
            )

        limit = self._max_prefill_tokens
        if limit is not None and num_tokens > limit and batch_size == 1:
            layer = attn_metadata[self.attn_layer_names[0]]
            if layer["max_query_len"] > layer["decode_token_threshold"]:
                if num_tokens % limit:
                    raise ValueError("MTP prefill bucket must be divisible by the chunk size")
                for start in range(0, num_tokens, limit):
                    end = start + limit
                    # Every non-final chunk is full. Clamping the original
                    # last index selects its final row without reading it back.
                    sampled = (
                        raw_sampled_token_ids if end == num_tokens
                        else target_token_ids[end : end + 1].reshape(1, 1)
                    )
                    offset = torch.tensor([[start]], dtype=torch.int32).to(target_device)
                    prepare = _mtp_chunk_inputs if target_device.type == "meta" else self._chunk_inputs
                    shifted, prior, last, sampled = prepare(
                        target_token_ids[start:end].to(target_device),
                        layer["cached_seq_len"].to(target_device),
                        last_token_indices.to(target_device), offset,
                        sampled.to(target_device),
                    )
                    # All draft layers share one KV group and the request prior.
                    chunk_meta = {
                        name: dict(
                            attn_metadata[name], max_query_len=limit,
                            slot_mapping=attn_metadata[name]["slot_mapping"][start:end],
                            cached_seq_len=prior,
                        )
                        for name in self.attn_layer_names
                    }
                    result = self._propose_shifted(
                        input_ids=shifted, target_device=target_device,
                        target_positions=target_positions[..., start:end],
                        target_hidden_states=target_hidden_states[start:end],
                        last_token_indices=last,
                        attn_metadata=chunk_meta,
                        raw_sampled_token_ids=sampled,
                        prev_sampled_token_ids=prev_sampled_token_ids,
                        prev_num_draft_tokens=prev_num_draft_tokens,
                        req_indices_per_token=(
                            req_indices_per_token[start:end]
                            if req_indices_per_token is not None else None
                        ),
                        is_warmup=is_warmup,
                        model_override=model_override,
                    )
                return result

        # Shift input ids by one token.
        # next_token patching is handled on-device by _extract_accepted_tokens.
        if num_tokens > 1:
            shifted = target_token_ids.narrow(0, 1, num_tokens - 1)
            last_token = target_token_ids.narrow(0, num_tokens - 1, 1)
            input_ids = torch.cat([shifted, last_token])
        else:
            input_ids = target_token_ids.clone()
        return self._propose_shifted(
            input_ids, target_device, target_positions, target_hidden_states,
            last_token_indices, attn_metadata, raw_sampled_token_ids,
            prev_sampled_token_ids, prev_num_draft_tokens, req_indices_per_token,
            is_warmup, model_override,
        )

    def _propose_shifted(
        self, input_ids, target_device, target_positions, target_hidden_states,
        last_token_indices, attn_metadata, raw_sampled_token_ids,
        prev_sampled_token_ids, prev_num_draft_tokens, req_indices_per_token,
        is_warmup, model_override,
    ):
        model = model_override if model_override is not None else self.model
        batch_size = last_token_indices.shape[0]
        num_tokens = input_ids.shape[0]
        limit = self._max_prefill_tokens
        input_ids = input_ids.to(target_device)
        target_positions = target_positions.to(target_device)
        last_token_indices = last_token_indices.to(target_device)
        raw_sampled_token_ids = raw_sampled_token_ids.to(target_device)
        target_hidden_states = target_hidden_states.to(target_device)
        if prev_sampled_token_ids is None:
            dummy_device = (
                torch.device("cpu") if num_tokens == limit and target_device.type == "neuron"
                else target_device
            )
            correction_kwargs = self._build_noop_async_spec_correction_kwargs(
                num_tokens, batch_size, device=dummy_device
            )
            prev_sampled_token_ids = correction_kwargs["prev_sampled_token_ids"].to(target_device)
            prev_num_draft_tokens = correction_kwargs["prev_num_draft_tokens"].to(target_device)
            req_indices_per_token = correction_kwargs["req_indices_per_token"].to(target_device)
        else:
            prev_sampled_token_ids = prev_sampled_token_ids.to(target_device)
            assert prev_num_draft_tokens is not None
            assert req_indices_per_token is not None
            prev_num_draft_tokens = prev_num_draft_tokens.to(target_device)
            req_indices_per_token = req_indices_per_token.to(target_device)

        # Filter attn_metadata to draft model layers only.
        first_attn_metadata = {ln: attn_metadata[ln] for ln in self.attn_layer_names}

        layer_meta = next(iter(first_attn_metadata.values()), {})
        pad_decode = (
            self.pad_b1_to_b2
            and batch_size == 1
            and layer_meta["max_query_len"] <= layer_meta["decode_token_threshold"]
        )
        if pad_decode:
            # Each table (including the untrimmed correction table) routes every
            # recurrent write of row 1 to vLLM's reserved null block, ID zero.
            def pad(tensor, value=0, dim=0):
                axis = dim % tensor.ndim
                padding = (0, 0) * (tensor.ndim - axis - 1) + (0, tensor.shape[axis])
                return torch.nn.functional.pad(tensor, padding, value=value)

            input_ids = pad(input_ids)
            target_positions = pad(target_positions, dim=-1)
            hidden = target_hidden_states.reshape(
                -1, num_tokens, target_hidden_states.shape[-1]
            )
            target_hidden_states = pad(hidden, dim=1).flatten(0, 1)
            last_token_indices = pad(last_token_indices, 2 * num_tokens - 1)
            raw_sampled_token_ids = pad(raw_sampled_token_ids)
            prev_sampled_token_ids = pad(prev_sampled_token_ids)
            prev_num_draft_tokens = pad(prev_num_draft_tokens, self.num_speculative_tokens)
            req_indices_per_token = pad(req_indices_per_token, 1)
            row_fields = {
                "block_table_tensor", "raw_block_table_tensor", "full_block_table_tensor",
                "slot_mapping", "swa_kv_pos_offset", "seq_lens",
            }
            first_attn_metadata = {
                name: {
                    key: pad(value) if key in row_fields else value
                    for key, value in meta.items()
                }
                for name, meta in first_attn_metadata.items()
            }

        # Single fused forward: KV cache update + unrolled recurrent decode loop.
        draft_model_name = self.speculative_config.model

        compiler_scope = contextlib.nullcontext()
        args = None
        single_module_threshold = 10**12
        if num_tokens == batch_size and batch_size >= 6 and self.method == "mtp":
            layer_meta = next(iter(first_attn_metadata.values()), {})
            table = layer_meta.get("block_table_tensor")
            if torch.is_tensor(table) and table.ndim == 2 and table.shape[1] >= 2048:
                # The B=6 long-context graph (~295G MACs) crashes the BIR
                # linker even at -O1 when the runner forces modular flow.
                options = apply_scoped_compiler_args(self.compile_kwargs.get("options"))
                args = with_optimization_level(options.get("compiler_args", []), 1)
        elif (
            self.method == "mtp"
            and batch_size == 1
            and num_tokens > 1 + self.num_speculative_tokens
            and num_tokens in self._single_module_prefill_buckets
        ):
            # Trn2 K=6 large fused prefills fail BirLinker after partitioning.
            # Draft warmup and serving run outside the target prefill scope.
            options = apply_scoped_compiler_args(self.compile_kwargs.get("options"))
            args = options.get("compiler_args", [])
            # Q8192 has 1.74T MACs. A 1T cutoff requests modular flow
            # and the resulting partitioned graph fails in BirLinker.
            if num_tokens >= 8192:
                single_module_threshold = 10**14
            if self._draft_prefill_opt_level is not None:
                args = with_optimization_level(args, self._draft_prefill_opt_level)
        if args is not None:
            compiler_scope = scoped_compiler_args(
                [
                    re.sub(
                        r"--modular-flow-mac-threshold=10(?= |$)",
                        f"--modular-flow-mac-threshold={single_module_threshold}",
                        arg,
                    )
                    if arg.startswith("--internal-hlo2tensorizer-options=")
                    else arg
                    for arg in args
                ]
            )

        model_forward_start = time.perf_counter()
        with (
            contextlib.nullcontext()
            if is_warmup
            else model_forward_context(self.vllm_config)
        ), compiler_scope:
            # Mirror rank_tensor onto the input device; same-device .to()
            # is a no-op so this is safe to call unconditionally.
            rank_tensor = self.rank_tensor.to(target_device)
            draft_token_ids, drafts_only, _ = model(
                input_ids=input_ids,
                positions=target_positions,
                initial_target_hidden_states=target_hidden_states,
                attn_metadata=first_attn_metadata,
                sampling_positions=last_token_indices,
                rank=rank_tensor,
                raw_sampled_token_ids=raw_sampled_token_ids,
                prev_sampled_token_ids=prev_sampled_token_ids,
                prev_num_draft_tokens=prev_num_draft_tokens,
                req_indices_per_token=req_indices_per_token,
            )
        model_forward_elapsed = time.perf_counter() - model_forward_start
        bucket_name = f"draft_fused_s{num_tokens}"
        if is_warmup:
            COMPILATION_TIME.labels(
                model_name=draft_model_name, bucket_name=bucket_name
            ).set(model_forward_elapsed)
        else:
            NEFF_EXECUTION_COUNT.labels(
                model_name=draft_model_name, bucket_name=bucket_name
            ).inc()

        if pad_decode:
            return draft_token_ids[:1], drafts_only[:1]
        return draft_token_ids, drafts_only
