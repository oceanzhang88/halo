#!/usr/bin/env python
"""Which activations latch the softcapped SwiGLU kernels and which operands reach them, through Inkling 2's EP layers.
The CPU path is eager, so this pins the latch and the dispatch; ``tests/gpu/kernels/test_softcapped_swiglu.py`` pins the
kernels against the module bit for bit."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from transformers.activations import ACT2FN
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU, Inkling2SparseMoeBlock
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopSparseMoeBlock,
)

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels import fused_glu, softcapped_swiglu
from halo.kernels.softcapped_swiglu import EXACT_SHAPES, SoftcappedSwiGLU, resolve_softcapped_swiglu
from tests.common.fake_cuda import CudaLike
from tests.common.parallelism import single_process_ep_config

MINI_WIDTH, GATE_CAP, UP_CAP = min(EXACT_SHAPES)
E, K, H = 4, 2, 8
MODULE_CLASSES = (Inkling2SoftcappedSwiGLU, Inkling2LoopSoftcappedSwiGLU)


def _module(module_cls: type, gate_cap: float, up_cap: float) -> nn.Module:
    return module_cls(SimpleNamespace(mlp_gate_softcap=gate_cap, mlp_up_softcap=up_cap))


class _CappedSigmoid(Inkling2LoopSoftcappedSwiGLU):
    """The sigmoid of the capped gate: the same caps and attributes, another function."""

    def forward(self, gate, up):
        capped = self.gate_softcap(gate.float())
        return (capped * torch.sigmoid(capped) * self.up_softcap(up.float())).to(gate.dtype)


class _Unprobeable(Inkling2LoopSoftcappedSwiGLU):
    def forward(self, gate, up):
        raise RuntimeError("needs CUDA")


class _RecordedKernel:
    """Stands in for the fused Function: records its arguments and returns the module's result, so a call proves both
    the plumbing and what it hands over."""

    def __init__(self, module: nn.Module):
        self.module = module
        self.calls: list[tuple] = []

    def apply(self, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        self.calls.append((tuple(gate_up.shape), gate_up.dtype, gate_cap, up_cap))
        return self.module.forward(*gate_up.as_subclass(torch.Tensor).chunk(2, dim=-1))


def _block(block_cls: type, config_cls: type, gate_cap: float, up_cap: float, width: int = MINI_WIDTH) -> nn.Module:
    config = config_cls(
        n_routed_experts=E,
        num_experts_per_tok=K,
        route_scale=2.5,
        mlp_gate_softcap=gate_cap,
        mlp_up_softcap=up_cap,
        hidden_size=H,
        moe_intermediate_size=width,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
    )
    block = block_cls(config)
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    return block


LAYERS = (
    (EPInkling2MoELayer, Inkling2SparseMoeBlock, Inkling2TextConfig),
    (EPInkling2LoopMoELayer, Inkling2LoopSparseMoeBlock, Inkling2LoopTextConfig),
)


def _layer(layer_cls, block_cls, config_cls, gate_cap: float = GATE_CAP, up_cap: float = UP_CAP):
    return layer_cls(_block(block_cls, config_cls, gate_cap, up_cap), single_process_ep_config(E)).cpu()


def test_every_exact_width_tiles_whole():
    """The kernels mask rows only, so a width off the column tile would read and write past each row."""
    assert all(width % softcapped_swiglu._BLOCK_COLS == 0 for width, _, _ in EXACT_SHAPES)


@pytest.mark.parametrize("module_cls", MODULE_CLASSES, ids=lambda cls: cls.__name__)
def test_the_release_activations_latch_at_their_caps(module_cls):
    combine = resolve_softcapped_swiglu(_module(module_cls, GATE_CAP, UP_CAP))
    assert isinstance(combine, SoftcappedSwiGLU)
    assert (combine.gate_cap, combine.up_cap) == (GATE_CAP, UP_CAP)
    assert all(isinstance(cap, float) for cap in (combine.gate_cap, combine.up_cap))


def test_integer_caps_latch_as_floats():
    """A cap read as ``4`` reaches the kernels as ``4.0``: an integer constexpr would hand the fp32 multiply an int."""
    combine = resolve_softcapped_swiglu(_module(Inkling2LoopSoftcappedSwiGLU, int(GATE_CAP), int(UP_CAP)))
    assert isinstance(combine, SoftcappedSwiGLU)
    assert all(type(cap) is float for cap in (combine.gate_cap, combine.up_cap))


@pytest.mark.parametrize(
    "act_fn",
    (
        _module(Inkling2LoopSoftcappedSwiGLU, 0.5, 0.3),
        _module(Inkling2LoopSoftcappedSwiGLU, UP_CAP, GATE_CAP),
        _CappedSigmoid(SimpleNamespace(mlp_gate_softcap=GATE_CAP, mlp_up_softcap=UP_CAP)),
        _Unprobeable(SimpleNamespace(mlp_gate_softcap=GATE_CAP, mlp_up_softcap=UP_CAP)),
        ACT2FN["silu"],
    ),
    ids=("other_caps", "swapped_caps", "capped_sigmoid", "unprobeable", "silu"),
)
def test_any_other_activation_keeps_its_eager_combine(act_fn):
    assert resolve_softcapped_swiglu(act_fn) is None


@pytest.mark.parametrize("kernel", ("_softcapped_swiglu_fwd_kernel", "_softcapped_swiglu_bwd_kernel"))
def test_a_row_count_selects_no_new_binary(kernel):
    """The routed row count changes every step; specialized, its class (1, a multiple of 16, neither) would compile a
    binary the warm-up did not."""
    params = {param.name: param for param in getattr(softcapped_swiglu, kernel).params}
    assert params["rows"].do_not_specialize


@pytest.mark.parametrize(("layer_cls", "block_cls", "config_cls"), LAYERS, ids=lambda v: getattr(v, "__name__", v))
def test_the_layer_hands_a_fitting_operand_to_the_kernels(layer_cls, block_cls, config_cls, monkeypatch):
    layer = _layer(layer_cls, block_cls, config_cls)
    assert isinstance(layer._fused_glu_mul, SoftcappedSwiGLU)
    assert layer._glu_combine_name() == "SoftcappedSwiGLU"
    recorder = _RecordedKernel(layer.act_fn)
    monkeypatch.setattr(softcapped_swiglu, "_PackedSoftcappedSwiGLU", recorder)
    gate_up = torch.randn(5, 2 * MINI_WIDTH, dtype=torch.bfloat16)
    out = layer._glu_combine_packed(gate_up.as_subclass(CudaLike))
    assert recorder.calls == [((5, 2 * MINI_WIDTH), torch.bfloat16, GATE_CAP, UP_CAP)]
    assert torch.equal(out, layer.act_fn.forward(*gate_up.chunk(2, dim=-1)))


def _off_contract_operands() -> dict[str, torch.Tensor]:
    gate_up = torch.randn(5, 2 * MINI_WIDTH, dtype=torch.bfloat16)
    return {
        "cpu": gate_up,
        "fp32": gate_up.float().as_subclass(CudaLike),
        "strided": torch.randn(5, 2 * MINI_WIDTH + 128, dtype=torch.bfloat16)[:, : 2 * MINI_WIDTH].as_subclass(
            CudaLike
        ),
        "three_dims": gate_up.view(1, 5, -1).as_subclass(CudaLike),
        "empty": gate_up[:0].as_subclass(CudaLike),
        "other_width": gate_up[:, : 2 * (MINI_WIDTH - 128)].contiguous().as_subclass(CudaLike),
    }


@pytest.mark.parametrize("name", tuple(_off_contract_operands()))
def test_an_off_contract_operand_runs_the_module(name, monkeypatch):
    layer = _layer(EPInkling2LoopMoELayer, Inkling2LoopSparseMoeBlock, Inkling2LoopTextConfig)
    recorder = _RecordedKernel(layer.act_fn)
    monkeypatch.setattr(softcapped_swiglu, "_PackedSoftcappedSwiGLU", recorder)
    operand = _off_contract_operands()[name]
    out = layer._glu_combine_packed(operand)
    assert recorder.calls == []
    plain = operand.as_subclass(torch.Tensor)
    assert torch.equal(out.as_subclass(torch.Tensor), layer.act_fn.forward(*plain.chunk(2, dim=-1)))


def test_the_switch_keeps_every_operand_on_the_module(monkeypatch):
    """``HALO_FUSED_GLU=0`` turns these kernels off with the other GLU kernels, and the construction line says so."""
    layer = _layer(EPInkling2LoopMoELayer, Inkling2LoopSparseMoeBlock, Inkling2LoopTextConfig)
    recorder = _RecordedKernel(layer.act_fn)
    monkeypatch.setattr(softcapped_swiglu, "_PackedSoftcappedSwiGLU", recorder)
    monkeypatch.setattr(fused_glu, "_FUSED_GLU_ENABLED", False)
    layer._glu_combine_packed(torch.randn(5, 2 * MINI_WIDTH, dtype=torch.bfloat16).as_subclass(CudaLike))
    assert recorder.calls == []
    assert layer._glu_combine_name() == "eager"


def test_separate_halves_run_the_module():
    """Under expert TP the halves are stored apart and reach the latch one by one, which the module computes."""
    layer = _layer(EPInkling2LoopMoELayer, Inkling2LoopSparseMoeBlock, Inkling2LoopTextConfig)
    gate, up = torch.randn(2, 5, MINI_WIDTH).unbind(0)
    assert torch.equal(layer._glu_combine(gate, up), layer.act_fn.forward(gate, up))


def test_a_layer_at_other_caps_keeps_the_module_forward(monkeypatch):
    layer = _layer(EPInkling2LoopMoELayer, Inkling2LoopSparseMoeBlock, Inkling2LoopTextConfig, 0.5, 0.3)
    assert not isinstance(layer._fused_glu_mul, SoftcappedSwiGLU)
    assert layer._fused_glu_mul == layer.act_fn.forward
    recorder = _RecordedKernel(layer.act_fn)
    monkeypatch.setattr(softcapped_swiglu, "_PackedSoftcappedSwiGLU", recorder)
    layer._glu_combine_packed(torch.randn(5, 2 * MINI_WIDTH, dtype=torch.bfloat16).as_subclass(CudaLike))
    assert recorder.calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
