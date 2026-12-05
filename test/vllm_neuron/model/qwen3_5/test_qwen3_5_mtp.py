# SPDX-License-Identifier: Apache-2.0
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from vllm_neuron.model.qwen3_5 import model_bf16 as bf16, model_fp8 as fp8
from vllm_neuron.model.qwen3_5.mtp_model import (
    Qwen3_5MTPForCausalLM,
    Qwen3_5MTPForCausalLMFp8,
)
from vllm_neuron.model.neuron_config import OnDeviceSamplingConfig
from vllm_neuron.vllm.sample.rejection_sampler import RejectionSampler

from .test_state_slots_cpu import _tiny_config


@pytest.fixture
def config(monkeypatch):
    group = SimpleNamespace(
        world_size=1, rank_in_group=0, device_group=None, all_gather=lambda x, dim: x
    )
    monkeypatch.setattr(bf16, "get_tp_group", lambda: group)
    monkeypatch.setenv("VLLM_NEURON_DISABLE_NKI_DELTANET", "1")
    torch.manual_seed(941)
    cfg = _tiny_config([1, 2])
    cfg.neuron_config.on_device_sampling_config = None
    return replace(cfg, torch_dtype=torch.bfloat16)


def initialize(model):
    for name, param in model.named_parameters():
        if name.endswith(("conv_state", "recurrent_state")):
            param.zero_()
        else:
            param.copy_(
                torch.randn(param.shape) * (10 if param.dtype == fp8.FP8 else 0.05)
            )
    for name, buf in model.named_buffers():
        if name.endswith("_scale"):
            buf.fill_(0.005)


def metadata(pos, name, threshold):
    return {
        name: dict(
            block_table_tensor=torch.tensor([[0]]),
            block_size=64,
            slot_mapping=pos,
            max_query_len=len(pos),
            decode_token_threshold=threshold,
        )
    }


def cache(attn):
    attn.k_cache = torch.zeros(
        1, attn.num_key_value_heads_per_rank, 64, attn.head_dim, dtype=attn.dtype
    )
    attn.v_cache = torch.zeros_like(attn.k_cache)


@pytest.mark.parametrize("cls", [bf16.Qwen3_5ForCausalLM, fp8.Qwen3_5ForCausalLMFp8])
@pytest.mark.parametrize("k", [3, 5])
@pytest.mark.parametrize("ods", [False, True])
@torch.no_grad()
def test_verify_matches_serial(config, cls, ods, k):
    ref = cls(config)
    spec = cls(
        replace(
            config,
            neuron_config=replace(
                config.neuron_config,
                num_speculative_tokens=k,
                on_device_sampling_config=OnDeviceSamplingConfig(all_greedy=True)
                if ods
                else None,
                max_logprobs=1,
            ),
        )
    )
    initialize(ref)
    weights = {
        n: p
        for n, p in ref.state_dict().items()
        if not n.endswith(("conv_state", "recurrent_state"))
    }
    spec.load_state_dict(weights, strict=False)
    for model in (ref, spec):
        cache(model.model.layers[3].self_attn)

    def run(model, ids, offset, prev=None, prev_drafts=0):
        pos = torch.arange(offset, offset + len(ids))
        kw = {}
        verify = model is spec and len(ids) == k + 1
        if verify:
            kw["spec_decode_metadata"] = SimpleNamespace(
                max_spec_len=k,
                draft_token_ids=ids[1:],
                num_draft_tokens=[k],
                cu_num_draft_tokens=torch.tensor([k]),
            )
        if ods and prev is not None:
            pos += prev_drafts + 1 - int((prev >= 0).sum())
            kw.update(
                prev_sampled_token_ids=prev,
                prev_num_draft_tokens=torch.tensor([prev_drafts]),
                req_indices_per_token=torch.zeros(len(pos), dtype=torch.long),
                rotary_position_ids=pos.expand(3, -1),
            )
        out = model(
            input_ids=ids,
            positions=pos,
            sampling_positions=torch.arange(len(ids)),
            attn_metadata=metadata(
                pos, "layers.3.self_attn", k + 1 if model is spec else 1
            ),
            deltanet_padding_mask=torch.ones(len(pos)),
            batch_slot_indices=torch.tensor([0]),
            **kw,
        )
        if model is ref:
            return out
        if ods:
            sampled, hidden, logits = out[:3]
            if verify:
                assert torch.equal(out[3], sampled[sampled >= 0][-1:])
        else:
            logits, hidden = out
            sampled = logits.argmax(-1)
            if verify:
                sampled = RejectionSampler()(
                    kw["spec_decode_metadata"],
                    logits[:-1],
                    sampled[-1:].view(1, 1),
                    SimpleNamespace(all_greedy=True, all_random=False),
                )
        assert torch.equal(logits, ref.lm_head(hidden))
        return logits, sampled.reshape(1, -1)

    prompt = torch.arange(k + 3)
    initial = run(ref, prompt, 0)
    torch.testing.assert_close(run(spec, prompt, 0)[0], initial, atol=0.00099, rtol=0)
    token = initial[-1].argmax().view(1)
    offset = len(prompt)
    prev = torch.tensor([[0] + [-1] * k])
    prev_drafts = 0
    rounds = [(k + 1, n) for n in range(k + 1)] + [(1, 0), (k + 1, 2), (1, 0)]
    for width, accepted in rounds:
        tokens, logits = [], []
        # Keep the serial states at the committed boundary, then evaluate
        # the rejected suffix to check even the unsampled verification logits.
        for i in range(width):
            tokens.append(token)
            row = run(ref, token, offset + i)
            logits.append(row)
            token = row.argmax(-1)
            if i == accepted:
                committed = token
                states = {
                    n: p.clone()
                    for n, p in ref.named_parameters()
                    if n.endswith(("conv_state", "recurrent_state"))
                }
                token = (token + 1) % config.vocab_size
        actual, prev = run(spec, torch.cat(tokens), offset, prev, prev_drafts)
        assert (prev >= 0).sum() == accepted + 1
        emitted = torch.cat(logits[: accepted + 1]).argmax(-1)
        assert torch.equal(prev[prev >= 0], emitted)
        spec_params = dict(spec.named_parameters())
        for name, saved in states.items():
            if name.endswith("recurrent_state"):
                checkpoint = spec_params[name][0, accepted]
            else:
                width_conv = saved.size(-1)
                checkpoint = spec_params[name][0, :, accepted : accepted + width_conv]
            torch.testing.assert_close(checkpoint, saved[0], rtol=0.015, atol=0.00099)
        prev_drafts = width - 1
        expected = torch.cat(logits)
        torch.testing.assert_close(actual, expected, atol=0.00099, rtol=0)
        assert torch.equal(actual.argmax(-1), expected.argmax(-1))
        for name, param in ref.named_parameters():
            if name in states:
                param.copy_(states[name])
        token = committed
        offset += accepted + 1


@pytest.mark.parametrize("k", [3, 5])
@torch.no_grad()
def test_mtp_checkpoint_and_recurrent_drafts(config, tmp_path, monkeypatch, k):
    config = replace(config, hidden_size=128, head_dim=128, num_attention_heads=1)
    monkeypatch.setenv("VLLM_NEURON_QWEN3_5_FP8_LM_HEAD", "1")
    target = fp8.Qwen3_5ForCausalLMFp8(config)
    initialize(target)
    draft = Qwen3_5MTPForCausalLMFp8(config)
    draft.num_speculative_tokens = k
    weights = {}
    for key in (
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "norm",
        "layers.0.input_layernorm",
        "layers.0.post_attention_layernorm",
        "layers.0.self_attn.q_norm",
        "layers.0.self_attn.k_norm",
    ):
        weights["mtp." + key + ".weight"] = (torch.randn(128) * 0.05).bfloat16()
    weights["mtp.fc.weight"] = (torch.randn(128, 256) * 0.05).bfloat16()
    for key in (
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    ):
        rows = 256 if key == "self_attn.q_proj" else 128
        key = "mtp.layers.0." + key + ".weight"
        weights[key] = (torch.randn(rows, 128) * 10).to(fp8.FP8)
        weights[key + "_scale_inv"] = torch.full((rows // 128, 1), 0.005)
    ckpt = os.getenv("VLLM_NEURON_TEST_QWEN3_5_FP8_CHECKPOINT")
    path = Path(ckpt) / "mtp.safetensors" if ckpt else None
    if path is not None and path.is_file():
        with safe_open(path, framework="pt") as f:
            assert set(weights) == set(f.keys())
    save_file(weights, tmp_path / "mtp.safetensors")
    draft.load_weights(tmp_path, torch.device("cpu"))
    draft.alias_target_weights(SimpleNamespace(_orig_mod=target))
    assert draft.embed_tokens is target.model.embed_tokens
    assert draft.lm_head is target.lm_head and isinstance(draft.lm_head, fp8._Fp8Head)
    cache(draft.layer.self_attn)
    pos = torch.arange(4)
    ids = torch.arange(4)
    hidden = torch.randn(4, 128).bfloat16()
    meta = metadata(pos, draft.layer_name, 4)
    actual, drafts, extra = draft(ids, pos, hidden, meta, torch.tensor([2]))
    cache(draft.layer.self_attn)
    expected = []
    for i in range(k):
        x = torch.cat(
            (
                draft.pre_fc_norm_embedding(draft.embed_tokens(ids)),
                draft.pre_fc_norm_hidden(hidden),
            ),
            -1,
        )
        x = torch.nn.functional.linear(x, weights["mtp.fc.weight"])
        x = draft.layer(x, pos, draft.rotary_emb(pos, x.device, x.dtype), meta, False)
        hidden = draft.norm(x)[2:3] if i == 0 else draft.norm(x)
        ids = draft.lm_head(hidden).argmax(-1)
        expected.append(ids)
        pos = torch.tensor([3 + i])
        meta = metadata(pos, draft.layer_name, 4)
    assert extra is None
    assert torch.equal(drafts, torch.stack(expected, 1))
    assert torch.equal(actual, torch.cat([torch.tensor([[2]]), drafts], 1))


@torch.no_grad()
def test_real_mtp_load(config):
    from transformers import AutoConfig

    ckpt = os.getenv("VLLM_NEURON_TEST_QWEN3_5_FP8_CHECKPOINT")
    root = Path(ckpt) if ckpt else None
    if root is None or not (root / "mtp.safetensors").is_file():
        pytest.skip(
            "requires local FP8 checkpoint (set VLLM_NEURON_TEST_QWEN3_5_FP8_CHECKPOINT)"
        )
    hf = AutoConfig.from_pretrained(root, local_files_only=True)
    with torch.device("meta"):
        draft = Qwen3_5MTPForCausalLM.from_configs(hf, config.neuron_config, 64)
    assert isinstance(draft, Qwen3_5MTPForCausalLMFp8)
    draft.load_weights(root, torch.device("cpu"))
    assert all(p.device.type == "cpu" for p in draft.parameters())
    assert draft.layer.self_attn.qkvg_proj_weight.dtype == fp8.FP8
    with safe_open(root / "mtp.safetensors", framework="pt") as shard:
        assert torch.equal(draft.fc.weight, shard.get_tensor("mtp.fc.weight"))


@torch.no_grad()
def test_deltanet_independent_columns_after_batch_reorder(config):
    config.neuron_config.num_speculative_tokens = 3
    layer = bf16.Qwen3_5DeltaNet(config, 0)
    initialize(layer)
    slots = torch.tensor([1, 0])
    zero = torch.zeros(2, dtype=torch.long)
    width = layer.conv_kernel - 1

    def decode(inputs, rows, cols):
        return layer(
            inputs, None, False, batch_slot_indices=rows, prev_deltanet_col=cols
        )

    prefix = torch.randn(8, config.hidden_size).bfloat16()
    decode(prefix, slots, zero)
    # Swap batch order; one row accepted zero drafts, the other accepted two.
    cols = torch.tensor([0, 2])
    rows = slots.flip(0)
    expected_state = layer.recurrent_state[rows, cols].clone()
    expected_conv = torch.stack(
        [layer.conv_state[r, :, c : c + width] for r, c in zip(rows, cols)]
    )
    inputs = torch.randn(2, 4, config.hidden_size).bfloat16()
    actual = decode(inputs.flatten(0, 1), rows, cols).view_as(inputs)
    final_states = layer.recurrent_state[rows].clone()
    layer.recurrent_state[rows, 0] = expected_state
    layer.conv_state[rows, :, :width] = expected_conv
    for i in range(4):
        torch.testing.assert_close(
            decode(inputs[:, i], rows, zero), actual[:, i], rtol=0, atol=0
        )
        assert torch.equal(layer.recurrent_state[rows, 0], final_states[:, i])


def test_runner_slots_and_first_decode_dummy():
    from vllm_neuron.vllm.worker.deltanet_state_slots import (
        DeltaNetStateSlots,
        state_pool_rows,
    )
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    runner = object.__new__(NeuronModelRunner)
    runner.is_mtp_spec = True
    runner.device = torch.device("cpu")
    runner.input_batch = SimpleNamespace(req_ids=["b", "a"], num_reqs=2)
    runner._deltanet_state_slots = DeltaNetStateSlots(state_pool_rows([4]))
    runner._deltanet_state_slots.slots_for(["a", "b", "paused"])
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    runner.async_execution_buffer = {}
    meta = SimpleNamespace(bonus_logits_indices=torch.arange(4))
    rows = runner._build_deltanet_slot_indices(16, True, meta)
    assert rows[:2].tolist() == [1, 0]
    assert len(rows.unique()) == 4 and 2 not in rows
    ids, counts = runner._get_prev_spec_tensors_for_on_device_correction(meta)
    assert ids.tolist() == [[0, -1, -1, -1]] * 4
    assert counts.tolist() == [0] * 4


def test_runner_keeps_non_mtp_behavior_on_deltanet():
    from vllm_neuron.vllm.worker.deltanet_state_slots import (
        DeltaNetStateSlots,
        state_pool_rows,
    )
    from vllm_neuron.vllm.worker.neuron_model_runner import NeuronModelRunner

    runner = object.__new__(NeuronModelRunner)
    runner.is_mtp_spec = False
    runner.device = torch.device("cpu")
    runner.input_batch = SimpleNamespace(req_ids=["a"], num_reqs=1)
    runner._deltanet_state_slots = DeltaNetStateSlots(state_pool_rows([4]))
    runner.speculative_config = SimpleNamespace(num_speculative_tokens=3)
    runner.async_execution_buffer = {}
    meta = SimpleNamespace(bonus_logits_indices=torch.arange(4))
    # Other speculative methods carry several tokens per row, which one state
    # row cannot hold, so the runner still rejects them on a DeltaNet model.
    with pytest.raises(ValueError, match="supports only the MTP method"):
        runner._build_deltanet_slot_indices(16, True, meta)
    assert len(runner._build_deltanet_slot_indices(4, True, None)) == 4
    # Their first-step correction stays the all-accepted no-op.
    ids, counts = runner._get_prev_spec_tensors_for_on_device_correction(meta)
    assert ids.tolist() == [[0, 0, 0, 0]] * 4
    assert counts.tolist() == [3] * 4


@pytest.mark.parametrize(
    "target_cls,draft_cls",
    [
        (bf16.Qwen3_5ForCausalLM, Qwen3_5MTPForCausalLM),
        (fp8.Qwen3_5ForCausalLMFp8, Qwen3_5MTPForCausalLMFp8),
    ],
)
@pytest.mark.parametrize("k", [3, 5])
@torch.no_grad()
def test_proposer_target_round_trip(config, target_cls, draft_cls, k):
    from vllm_neuron.vllm.spec_decode.eagle import EagleProposer

    spec_config = replace(
        config,
        neuron_config=replace(
            config.neuron_config,
            num_speculative_tokens=k,
            on_device_sampling_config=OnDeviceSamplingConfig(all_greedy=True),
        ),
    )
    target = target_cls(spec_config)
    ref = target_cls(config)
    initialize(target)
    ref.load_state_dict(
        {
            n: v
            for n, v in target.state_dict().items()
            if not n.endswith(("conv_state", "recurrent_state", "verify_boundary"))
        },
        strict=False,
    )
    draft = draft_cls(spec_config, start_layer_idx=4)
    initialize(draft)
    draft.alias_target_weights(target)
    for attn in (
        draft.layer.self_attn,
        target.model.layers[3].self_attn,
        ref.model.layers[3].self_attn,
    ):
        cache(attn)

    proposer = object.__new__(EagleProposer)
    proposer.model = draft
    proposer.method = "mtp"
    proposer._single_module_prefill_buckets = set()
    proposer.num_speculative_tokens = k
    proposer.device = torch.device("cpu")
    proposer.rank_tensor = torch.tensor(0, dtype=torch.int32)
    proposer.attn_layer_names = [draft.layer_name]
    proposer.speculative_config = SimpleNamespace(model="tiny-qwen-mtp")
    ids = torch.arange(k + 3, dtype=torch.int32)
    pos = torch.arange(k + 3)
    last = torch.tensor([k + 2])

    def target_call(model, ids, pos, last, meta, rejection=None):
        return model(
            input_ids=ids,
            positions=pos,
            attn_metadata=meta,
            sampling_positions=last,
            batch_slot_indices=torch.tensor([0]),
            deltanet_padding_mask=torch.ones(len(ids)),
            spec_decode_metadata=rejection,
        )

    target_name = "layers.3.self_attn"
    meta = metadata(pos, target_name, k + 1)
    serial_hidden = []
    ref.model.register_forward_hook(lambda module, args, out: serial_hidden.append(out))
    serial_draft = draft_cls(spec_config, start_layer_idx=4)
    serial_draft.alias_target_weights(ref)
    serial_draft.load_state_dict(draft.state_dict())
    cache(serial_draft.layer.self_attn)

    def draft_step(token, position, target_hidden):
        position = torch.tensor([position])
        return serial_draft._step(
            token.reshape(1), position, target_hidden.reshape(1, -1),
            metadata(position, draft.layer_name, 1), None,
        )

    oracle_token = target_call(ref, ids, pos, last, meta).argmax(-1)
    prompt_hidden = serial_hidden.pop()
    shifted_prompt = torch.cat([ids[1:], oracle_token])
    for i in range(len(pos)):
        draft_hidden = draft_step(shifted_prompt[i], i, prompt_hidden[i])
    sampled, hidden, _ = target_call(target, ids, pos, last, meta)
    assert torch.equal(sampled, oracle_token)
    sampled = sampled.view(1, 1)
    cursor = len(pos)
    # The final unforced round consumes the fully accepted checkpoint.
    rounds = [*range(k + 1), None] if k == 5 else [None] * 5
    for accepted in rounds:
        meta[draft.layer_name] = meta[target_name]
        draft_logits = []
        with draft.lm_head.register_forward_hook(
            lambda module, args, out: draft_logits.append(out)
        ):
            stacked, drafts = proposer.propose(
                ids, pos, hidden, last, meta, sampled, is_warmup=True
            )
        expected_drafts = []
        for i in range(k):
            if i:
                draft_hidden = draft_step(expected_drafts[-1], cursor + i - 1, draft_hidden)
            serial_logits = serial_draft.lm_head(draft_hidden)
            torch.testing.assert_close(draft_logits[i], serial_logits, rtol=0, atol=0.00099)
            expected_drafts.append(serial_logits.argmax(-1))
        assert torch.equal(drafts, torch.stack(expected_drafts, dim=1))
        for name in ("k_cache", "v_cache"):
            actual_cache = getattr(draft.layer.self_attn, name)
            serial_cache = getattr(serial_draft.layer.self_attn, name)
            end = cursor + k - 1
            torch.testing.assert_close(
                actual_cache[:, :, :end], serial_cache[:, :, :end], atol=0.002, rtol=0.015
            )

        ids = stacked.flatten().clone()
        assert torch.equal(ids[:1], oracle_token)
        expected_tokens = []
        for i in range(k + 1):
            real_pos = torch.tensor([cursor + i])
            oracle_token = target_call(
                ref, oracle_token, real_pos, torch.tensor([0]),
                metadata(real_pos, target_name, 1),
            ).argmax(-1)
            expected_tokens.append(oracle_token)
            draft_hidden = draft_step(oracle_token, cursor + i, serial_hidden.pop())
            if i == k:
                break
            if accepted is not None:
                ids[i + 1] = (oracle_token + int(i == accepted)) % config.vocab_size
            if ids[i + 1] != oracle_token:
                break
        pos = torch.arange(cursor, cursor + k + 1)
        meta = metadata(pos, target_name, k + 1)
        rejection = SimpleNamespace(
            max_spec_len=k,
            draft_token_ids=ids[1:],
            num_draft_tokens=[k],
            cu_num_draft_tokens=torch.tensor([k]),
        )
        sampled, hidden, _, last_accepted = target_call(
            target, ids, pos, torch.arange(k + 1), meta, rejection
        )
        assert torch.equal(sampled[sampled >= 0], torch.cat(expected_tokens))
        if accepted is not None:
            assert len(expected_tokens) == accepted + 1
        cursor += len(expected_tokens)
        assert torch.equal(last_accepted, oracle_token)
        last = torch.tensor([k])


@pytest.mark.parametrize("use_fp8", [False, True])
@torch.no_grad()
def test_distributed_draft_argmax(config, monkeypatch, use_fp8):
    config = replace(config, hidden_size=128)
    monkeypatch.setenv("VLLM_NEURON_QWEN3_5_FP8_LM_HEAD", "1")
    cls = fp8.Qwen3_5ForCausalLMFp8 if use_fp8 else bf16.Qwen3_5ForCausalLM
    target = cls(config)
    initialize(target)
    draft = Qwen3_5MTPForCausalLM(config)
    draft.alias_target_weights(target)
    draft.lm_head.gather_output = False
    draft.num_speculative_tokens = 1
    hidden = torch.randn(3, 128).bfloat16()
    hidden[0].zero_()  # Every vocabulary entry ties.
    monkeypatch.setattr(draft, "_step", lambda *args: hidden)
    local = draft.lm_head(hidden)
    other = local.clone()  # Row one ties across ranks.
    other[2, 3:5] = local[2].max() + 10
    peer_val, peer_idx = other.max(-1, keepdim=True)

    def gather(x, dim):
        assert x.shape == (3, 2) and x.dtype == torch.float32
        peer = torch.cat((peer_val.float(), peer_idx.float()), dim=1)
        return torch.cat([x, peer], dim)

    draft.tp_group = SimpleNamespace(world_size=2, all_gather=gather)
    pos = torch.arange(3)
    _, actual, _ = draft(pos, pos, hidden, metadata(pos, draft.layer_name, 1), pos)
    assert actual.dtype == torch.int32
    assert torch.equal(actual[:, 0], torch.cat([local, other], 1).argmax(-1))


def test_fp8_cache_identity(config, tmp_path, monkeypatch):
    from vllm_neuron.model.qwen3_5 import fp8_loader

    shard = tmp_path / "layer.safetensors"
    shard.touch()
    model = SimpleNamespace(config=config, rank=0, world_size=2, lm_head=None)

    def path():
        return fp8_loader._cache_path(
            tmp_path, {"weight": shard.name}, model, tmp_path, fp8._assign_projection
        )

    original = path()
    edited = tmp_path / "edited.py"
    edited.write_text("# forward changed")
    monkeypatch.setattr(bf16, "__file__", str(edited))
    monkeypatch.setattr(fp8, "__file__", str(edited))
    assert path() == original
    model.config = replace(
        config,
        neuron_config=replace(
            config.neuron_config, num_speculative_tokens=3, num_seqs_buckets=[4, 8]
        ),
    )
    assert path() == original
    model.rank = 1
    rank_one = path()
    model.world_size = 4
    four_ranks = path()
    model.lm_head = fp8._Fp8Head.__new__(fp8._Fp8Head)
    fp8_path = path()
    shard.write_bytes(b"changed")
    checkpoint_path = path()
    monkeypatch.setattr(fp8_loader, "__file__", str(edited))
    assert len({original, rank_one, four_ranks, fp8_path, checkpoint_path, path()}) == 6


@pytest.mark.parametrize("device", ["cpu", "meta"])
@torch.no_grad()
def test_spec_deltanet_dispatch(config, monkeypatch, device):
    from vllm_neuron.nki.deltanet.decode_spec_verify_inplace import (
        deltanet_spec_verify_inplace,
    )

    config = replace(
        config,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        neuron_config=replace(config.neuron_config, num_speculative_tokens=3),
    )
    layer = bf16.Qwen3_5DeltaNet(config, 0).to(device)
    layer._dn_decode_kernel = "inplace"
    layer._dn_fused_conv_decode = True
    monkeypatch.delenv("VLLM_NEURON_DISABLE_NKI_DELTANET")
    monkeypatch.setattr(bf16, "_decode_kernel_grids", lambda: (2,))
    hidden = torch.zeros(8, config.hidden_size, dtype=torch.bfloat16, device=device)
    assert layer._fused_conv_decode_grid(hidden, 2) == 0
    monkeypatch.setattr(bf16, "can_run_kernel", lambda x: True)
    assert layer._fused_conv_decode_grid(hidden[:4], 1) == 0
    assert layer._fused_conv_decode_grid(hidden, 2) == 2

    def launch(
        qkvz,
        a,
        b,
        weight,
        conv,
        log,
        bias,
        norm,
        rec,
        slot,
        col,
        eye,
        Hk,
        norm_eps,
        fast_bf16,
    ):
        assert qkvz.shape == (2, 4, 1536)
        assert a.shape == b.shape == (2, 4, 4)
        assert weight.shape == (1024, 4) and conv.shape[1:] == (1024, 6)
        assert rec.shape[1:] == (4, 4, 128, 128)
        assert (
            slot.shape == col.shape == (2, 1) and slot.dtype == col.dtype == torch.int32
        )
        assert log.shape == bias.shape == (4, 1) and norm.shape == (1, 128)
        assert eye.shape == (128, 128) and Hk == 2
        return qkvz[..., -512:], torch.ones_like(conv), torch.ones_like(rec)

    def wrap(kernel):
        assert kernel is deltanet_spec_verify_inplace
        return {2: launch}

    if device == "cpu":
        monkeypatch.setattr(bf16, "wrap_nki", wrap)
    else:
        monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
    slots = torch.arange(2, device=device)
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm.code)
        return gm.forward

    run = (
        torch.compile(layer, fullgraph=True, backend=backend)
        if device == "meta"
        else layer
    )
    assert (
        run(hidden, None, False, slots, prev_deltanet_col=slots).shape == hidden.shape
    )
    if device == "meta":
        assert any("nki_kernel_wrapper" in graph for graph in graphs)
    else:
        assert layer.conv_state.eq(1).all() and layer.recurrent_state.eq(1).all()


def test_platform_mtp_qwen_fp8():
    from transformers import AutoConfig
    from vllm_neuron.vllm.platform import NeuronPlatform

    ckpt = os.getenv("VLLM_NEURON_TEST_QWEN3_5_FP8_CHECKPOINT")
    path = Path(ckpt) if ckpt else None
    if path is None or not path.exists():
        pytest.skip(
            "requires local Qwen3.8 FP8 config (set VLLM_NEURON_TEST_QWEN3_5_FP8_CHECKPOINT)"
        )
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=AutoConfig.from_pretrained(path),
            max_model_len=32768,
            runner_type="generate",
            is_hybrid=True,
            multimodal_config=SimpleNamespace(language_model_only=False),
        ),
        speculative_config=SimpleNamespace(method="mtp", num_speculative_tokens=3),
        additional_config={},
        parallel_config=SimpleNamespace(
            data_parallel_size=1,
            tensor_parallel_size=4,
            decode_context_parallel_size=1,
            worker_cls="auto",
            distributed_executor_backend="mp",
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=32,
            max_num_batched_tokens=8192,
            enable_chunked_prefill=True,
            async_scheduling=False,
            scheduler_cls=None,
        ),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False, gpu_memory_utilization=1.0
        ),
        kv_transfer_config=None,
        ec_transfer_config=None,
    )
    NeuronPlatform.check_and_update_config(cfg)
    assert cfg.additional_config["neuron_config"]["_qwen3_5_defaults_applied"]
    assert cfg.speculative_config.num_speculative_tokens == 3


@pytest.mark.parametrize("device", ["cpu", "meta"])
@torch.no_grad()
def test_attention_verify_dispatch(config, monkeypatch, device):
    from importlib import import_module

    op = import_module("vllm_neuron.functional.attention.attention_decode_block_kv")
    config = replace(
        config,
        head_dim=128,
        neuron_config=replace(config.neuron_config, num_speculative_tokens=3),
    )
    layer = bf16.Qwen3_5FullAttention(config, 3).to(device)
    initialize(layer)
    layer._attn_decode_kernel = "tkg"
    B, H, S, D = 2, 2, 4, 128
    layer.k_cache = torch.full((2, 1, 64, D), 32.0, dtype=layer.dtype, device=device)
    layer.v_cache = torch.full_like(layer.k_cache, -16.0)
    pos = torch.arange(7, 11, device=device).repeat(B)
    table = torch.tensor([[1], [0]], device=device)
    slots = torch.cat((64 + pos[:S], torch.full_like(pos[S:], -1)))
    meta = {
        "layers.3.self_attn": dict(
            block_table_tensor=table, block_size=64, slot_mapping=slots
        )
    }
    hidden = torch.randn(B * S, config.hidden_size, dtype=layer.dtype, device=device)
    cos = hidden.new_ones(B * S, layer.rotary_dim)
    sin = torch.zeros_like(cos)
    if device == "cpu":
        # Force model dispatch but use the functional CPU implementation.
        monkeypatch.setattr(
            bf16.NF, "can_use_attention_decode_block_kv", lambda *_: True
        )
        checked = []

        def attention(q, k, v, kc, vc, blocks, positions, scale, *, allow_dynamic_fa):
            assert q.shape == (B, H, S, D) and k.shape == v.shape == (B, S, D)
            assert torch.equal(kc[1, 0, 7:11], k[0])
            assert (vc[0, 0, 0] == v[1]).all(dim=1).any()
            actual = op.attention_decode_block_kv(
                q,
                k,
                v,
                kc,
                vc,
                blocks,
                positions,
                scale,
                allow_dynamic_fa=allow_dynamic_fa,
            )
            for row, prior in enumerate((7, 0)):
                for step in range(S):
                    keys = torch.cat([kc[1, 0, :prior], k[row, : step + 1]])
                    values = torch.cat([vc[1, 0, :prior], v[row, : step + 1]])
                    ref = torch.nn.functional.scaled_dot_product_attention(
                        q[row, :, step : step + 1].float(),
                        keys.float(),
                        values.float(),
                        scale=scale,
                    )
                    torch.testing.assert_close(
                        actual[row, step], ref.flatten().to(q.dtype)
                    )
            checked.append(True)
            return actual

        monkeypatch.setattr(bf16.NF, "attention_decode_block_kv", attention)
        layer.forward_decode(hidden, pos, (cos, sin), meta)
        assert checked
    else:
        monkeypatch.setattr(op, "can_run_kernel", lambda x: True)
        monkeypatch.setenv("NEURON_PLATFORM_TARGET_OVERRIDE", "trn2")
        graphs = []

        def backend(gm, inputs):
            graphs.append(gm.code)
            return gm.forward

        run = torch.compile(layer.forward_decode, fullgraph=True, backend=backend)
        assert run(hidden, pos, (cos, sin), meta).shape == hidden.shape
        assert any("nki_kernel_wrapper" in graph for graph in graphs)


def test_corrected_slots_stay_in_request():
    from vllm_neuron.functional.spec_decode_correction import (
        _compute_slot_mapping_per_token,
    )

    table = torch.tensor([[3, 7], [4, -1]], dtype=torch.int32)
    mapping = torch.compile(
        _compute_slot_mapping_per_token, backend="eager", fullgraph=True
    )
    positions = torch.tensor([7, -3, 8, 8, 0, 4], dtype=torch.int32)
    requests = torch.tensor([0, 1, 0, 1, 1, 1])
    assert mapping(positions, table, requests, 4).tolist() == [31, -1, -1, -1, 16, -1]


@pytest.mark.parametrize("k", [3, 5])
@torch.no_grad()
def test_mtp_corrected_padding_only_writes_null_block(config, k):
    target = bf16.Qwen3_5ForCausalLM(config)
    initialize(target)
    draft = Qwen3_5MTPForCausalLM(config)
    initialize(draft)
    draft.alias_target_weights(target)
    draft.num_speculative_tokens = k
    attn = draft.layer.self_attn
    hidden = torch.randn(4, config.hidden_size).bfloat16()
    table = torch.tensor([[1, 2], [3, 4], [4, 3], [4, 4]])
    # Correction starts these rows at the last slot of block 1, -k, capacity, and -k.
    positions = torch.tensor([3, 0, 8, 0], dtype=torch.int32)
    previous = torch.ones(4, k + 1, dtype=torch.long)
    previous[[1, 3], 1:] = -1

    def run(rows, compiled):
        attn.k_cache = torch.zeros(
            5, attn.num_key_value_heads_per_rank, 4, attn.head_dim, dtype=attn.dtype
        )
        attn.v_cache = torch.zeros_like(attn.k_cache)
        meta = metadata(positions[:rows], draft.layer_name, rows)
        meta[draft.layer_name].update(
            block_table_tensor=table[:rows, :1],
            full_block_table_tensor=table[:rows],
            block_size=4,
        )
        model = (
            torch.compile(draft, backend="eager", fullgraph=True) if compiled else draft
        )
        indices = torch.arange(rows)
        outputs = model(
            indices,
            positions[:rows],
            hidden[:rows],
            meta,
            indices,
            prev_sampled_token_ids=previous[:rows],
            prev_num_draft_tokens=torch.full((rows,), k),
            req_indices_per_token=indices,
        )
        return outputs[:2], (attn.k_cache, attn.v_cache)

    expected, reference = run(1, False)
    actual, caches = run(4, True)
    for result, active in zip(actual, expected):
        assert torch.equal(result[:1], active)
    for cache_tensor, active in zip(caches, reference):
        assert cache_tensor[0, :, 0].ne(0).any()
        assert cache_tensor[0, :, 1:].eq(0).all()
        assert cache_tensor[2, :, : k - 1].ne(0).any(dim=-1).all()
        assert torch.equal(cache_tensor[1:], active[1:])


@torch.no_grad()
def test_verify_padded_target_across_blocks(config):
    config.neuron_config.num_speculative_tokens = 5
    config.neuron_config.num_seqs_buckets = [4]
    single = bf16.Qwen3_5ForCausalLM(config)
    padded = bf16.Qwen3_5ForCausalLM(config)
    initialize(single)
    # Occupied request slots 1..3 must retain their nonzero checkpoints.
    for name, param in single.named_parameters():
        if name.endswith(("conv_state", "recurrent_state")):
            param[1:4].normal_()
    padded.load_state_dict(single.state_dict())
    for model in (single, padded):
        attn = model.model.layers[3].self_attn
        attn.k_cache = torch.zeros(5, 1, 4, attn.head_dim, dtype=attn.dtype)
        attn.v_cache = torch.zeros_like(attn.k_cache)

    def verify(model, slots, start, tokens):
        rows = len(slots)
        pos = torch.arange(start, start + 6)
        positions = torch.cat([pos, torch.zeros(6 * (rows - 1), dtype=torch.long)])
        # Active logical blocks occupy physical blocks 3, 1, 4 in that order.
        table = torch.tensor([[3, 1, 4]] + [[0, 0, 0]] * (rows - 1))
        mapping = torch.cat([table[0, pos // 4] * 4 + pos % 4, positions[6:] - 1])
        meta = metadata(positions, "layers.3.self_attn", 6)
        meta["layers.3.self_attn"].update(
            block_table_tensor=table, block_size=4, slot_mapping=mapping, max_query_len=6
        )
        return model(
            input_ids=torch.cat([tokens, torch.zeros_like(positions[6:])]),
            positions=positions,
            attn_metadata=meta,
            sampling_positions=torch.arange(6),
            batch_slot_indices=torch.tensor(slots),
            deltanet_padding_mask=mapping.ge(0).float(),
        )

    for start in (0, 5):
        tokens = torch.randint(config.vocab_size, (6,))
        logits, hidden = verify(single, [0], start, tokens)
        actual, padded_hidden = verify(padded, [0, 4, 5, 6], start, tokens)
        torch.testing.assert_close(actual, logits, rtol=0, atol=0.00099)
        torch.testing.assert_close(padded_hidden[:6], hidden, rtol=0, atol=0.00099)
        padded_state = padded.state_dict()
        for name, value in single.state_dict().items():
            if name.endswith(("conv_state", "recurrent_state", "verify_boundary")):
                assert torch.equal(value[1:4], padded_state[name][1:4])
                torch.testing.assert_close(padded_state[name][0], value[0], rtol=0, atol=0.00099)
        for name in ("k_cache", "v_cache"):
            expected = getattr(single.model.layers[3].self_attn, name)
            actual = getattr(padded.model.layers[3].self_attn, name)
            assert torch.equal(actual[1:], expected[1:])


@torch.no_grad()
def test_compact_head_selects_exact_fp8_columns_and_scales(
    config, monkeypatch, tmp_path
):
    import json
    from vllm_neuron.model.qwen3_5.draft_vocab import draft_ids

    cfg = replace(config, hidden_size=128, vocab_size=512, tie_word_embeddings=False)
    monkeypatch.setenv("VLLM_NEURON_QWEN3_5_FP8_LM_HEAD", "1")
    target = fp8.Qwen3_5ForCausalLMFp8(cfg)
    draft = Qwen3_5MTPForCausalLMFp8(cfg)
    rows = torch.randn(512, 128).bfloat16()
    save_file({"lm_head.weight": rows}, tmp_path / "weights.safetensors")
    index = {"weight_map": {"lm_head.weight": "weights.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    tokenizer = {
        "added_tokens": [{"id": i} for i in (3, 498, 499, 499, 520)],
        "model": {"vocab": {str(i): i for i in reversed(range(498))}},
    }
    (tmp_path / "tokenizer.json").write_text(json.dumps(tokenizer))
    for invalid in (-1, 127, 640):
        with pytest.raises(ValueError):
            draft_ids(tmp_path, invalid, 512, 1)
    fp8._assign_projection(target.lm_head, "proj", rows.T)
    draft.draft_vocab_size = 128
    draft.draft_checkpoint = tmp_path
    draft.alias_target_weights(target)
    ids = list(range(126)) + [498, 499]
    assert draft.draft_token_ids.tolist() == ids
    assert draft.draft_token_ids.dtype == torch.int32
    assert torch.equal(
        draft.lm_head.proj_weight.view(torch.uint8),
        target.lm_head.proj_weight.view(torch.uint8)[:, ids],
    )
    assert torch.equal(draft.lm_head.proj_scale, target.lm_head.proj_scale[:, ids])
