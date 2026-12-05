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
    proposer._single_module_prefill_buckets = {1024, 2048, 4096}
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
        if step == 1:
            expected[1] = "-O1"
        expected[2] = tensorizer.replace("threshold=10 ", "threshold=1000000000000 ")
    with scoped_compiler_args(outer):
        proposer.warmup(num_tokens, batch, meta)
        proposer.propose(
            attn_metadata=meta, **proposer._build_synthetic_inputs(num_tokens, batch)
        )
        assert apply_scoped_compiler_args(options)["compiler_args"] is (outer or base)
    assert seen == [expected, expected]
    assert base == ["--auto-cast=none", "-O2", tensorizer]
