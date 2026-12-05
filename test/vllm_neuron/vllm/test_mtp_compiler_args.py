# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from libtorch_neuronx_lite.compile.compiler_args import (
    apply_scoped_compiler_args,
    scoped_compiler_args,
)

from vllm_neuron.vllm.spec_decode.eagle import EagleProposer


@pytest.mark.parametrize("outer_scope", [False, True])
@pytest.mark.parametrize(
    "method,batch,step,cols,override",
    [
        *[
            ("mtp", b, s, c, (b, s, c) == (6, 1, 2048))
            for b in (2, 4, 6)
            for s in (1, 6)
            for c in (256, 512, 1024, 2048)
        ],
        ("mtp", 8, 1, 4096, True),
        ("mtp", 6, 1, 2047, False),
        ("mtp", 6, 1, None, False),
        ("eagle3", 6, 1, 2048, False),
        ("mtp", 1, 512, 2048, False),
        ("mtp", 1, 1024, 2048, True),
        ("mtp", 1, 2048, 2048, True),
        ("mtp", 1, 4096, 2048, True),
        ("mtp", 1, 8192, 2048, True),
        ("eagle3", 1, 1024, 2048, False),
    ],
)
def test_warmup_and_propose_compiler_args(
    method, batch, step, cols, override, outer_scope
):
    tensorizer = (
        "--internal-hlo2tensorizer-options=--modular-flow-mac-threshold=10 --other"
    )
    base = ["--auto-cast=none", "-O2", tensorizer]
    options = {"compiler_args": base}
    outer = [*base, "--verbose=35"] if outer_scope else None
    seen = []

    def model(**kwargs):
        seen.append(apply_scoped_compiler_args(options)["compiler_args"])
        return None, None, None

    model.config = SimpleNamespace(hidden_size=4)
    proposer = object.__new__(EagleProposer)
    proposer.model = model
    proposer._single_module_prefill_buckets = {1024, 2048, 4096, 8192}
    if step == 8192:
        proposer._draft_prefill_opt_level = 1
    proposer.method = method
    proposer.num_speculative_tokens = 5
    proposer.device = torch.device("cpu")
    proposer.rank_tensor = torch.tensor(0)
    proposer.attn_layer_names = ["draft"]
    proposer.speculative_config = SimpleNamespace(model="test")
    proposer.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enforce_eager=True),
        scheduler_config=SimpleNamespace(async_scheduling=False),
    )
    proposer.compile_kwargs = {"options": options}
    meta = {"draft": {"full_block_table_tensor": torch.empty(batch, 4096)}}
    if cols is not None:
        meta["draft"]["block_table_tensor"] = torch.empty(batch, cols)

    num_tokens = batch * step
    expected = list(outer or base)
    if override:
        if step in (1, 8192):
            expected[1] = "-O1"
        threshold = 10**14 if step == 8192 else 10**12
        expected[2] = tensorizer.replace("threshold=10 ", f"threshold={threshold} ")
    with scoped_compiler_args(outer):
        proposer.warmup(num_tokens, batch, meta)
        proposer.propose(
            attn_metadata=meta, **proposer._build_synthetic_inputs(num_tokens, batch)
        )
        assert apply_scoped_compiler_args(options)["compiler_args"] is (outer or base)
    assert seen == [expected, expected]
    assert base == ["--auto-cast=none", "-O2", tensorizer]


@pytest.mark.parametrize("inherit,level,expected", [
    (None, "1", None), ("0", "1", None), ("1", None, None), ("1", "1", 1),
])
def test_draft_prefill_level_from_environment(monkeypatch, inherit, level, expected):
    from vllm_neuron.vllm.spec_decode import eagle
    for name, value in (("VLLM_NEURON_MTP_PREFILL_INHERIT_OPT_LEVEL", inherit),
                        ("VLLM_NEURON_PREFILL_OPT_LEVEL", level)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("VLLM_NEURON_MTP_PREFILL_SINGLE_MODULE_BUCKETS", "1024,4096,8192")
    monkeypatch.setattr(eagle, "get_world_group", lambda: None)
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(method="mtp", draft_model_config=None,
                                           num_speculative_tokens=7),
        kv_transfer_config=None,
    )
    proposer = EagleProposer(config, torch.device("cpu"))
    assert proposer._single_module_prefill_buckets == {1024, 4096, 8192}
    assert proposer._draft_prefill_opt_level == expected


def test_single_module_buckets_in_kernel_env_fingerprint(monkeypatch):
    from vllm_neuron.vllm import inductor_cache

    monkeypatch.setenv("VLLM_NEURON_MTP_PREFILL_SINGLE_MODULE_BUCKETS", "1024,4096")
    opts = inductor_cache._kernel_env_options()
    assert opts.get("VLLM_NEURON_MTP_PREFILL_SINGLE_MODULE_BUCKETS") == "1024,4096"
