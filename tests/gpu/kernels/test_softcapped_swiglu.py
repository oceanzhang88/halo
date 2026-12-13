#!/usr/bin/env python
"""The softcapped SwiGLU kernels equal Inkling 2's eager module bit for bit, the output and both halves of the gradient,
at every shape ``EXACT_SHAPES`` names, on near-zero, subnormal and saturated values and past 2**31 elements; one binary
serves every row count; an operand off the kernels' contract, or ``HALO_FUSED_GLU=0``, runs the module itself; and
Inkling-2-Mini's EP layer runs the kernels at ep1 with the same output and input gradient as the eager combine."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopSparseMoeBlock,
)

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.kernels import fused_glu, softcapped_swiglu
from halo.kernels.softcapped_swiglu import EXACT_SHAPES, SoftcappedSwiGLU, resolve_softcapped_swiglu
from tests.common.harness import gpu_test_main, record_check
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log

MODULE_CLASSES = (Inkling2SoftcappedSwiGLU, Inkling2LoopSoftcappedSwiGLU)
# (label, rows, values, upstream-gradient layout). 524,288 rows is 65,536 tokens routed to 8 experts each, the largest
# micro-batch Inkling-2-Mini's reference row trains.
CASES = (
    ("single", 1, "normal", "contiguous"),
    ("ragged", 17, "normal", "transposed"),
    ("near_zero", 7, "near_zero", "expanded"),
    ("subnormal", 1, "subnormal", "contiguous"),
    ("saturated", 129, "saturated", "contiguous"),
    ("representative", 65_536, "normal", "contiguous"),
    ("largest_routed_batch", 524_288, "normal", "contiguous"),
)
# The eager reference runs in slices of this many rows, so a case past 2**31 elements fits beside the fused one.
REFERENCE_ROWS = 65_536
# Device memory the past-2**31 case needs: its operand, gradients and reference at the widest shape.
PAST_INT32_MIN_GIB = 40


def _module(module_cls: type, gate_cap: float, up_cap: float) -> nn.Module:
    return module_cls(SimpleNamespace(mlp_gate_softcap=gate_cap, mlp_up_softcap=up_cap))


def _subnormal_operands(width: int) -> tuple[torch.Tensor, torch.Tensor]:
    """One row of (gate, up, upstream gradient) triples: an argument that underflows each softcap at either sign, a
    forward product that underflows, and a backward product whose only subnormal factor is the upstream gradient."""
    tiny = torch.finfo(torch.float32).tiny
    triples = torch.tensor(
        (
            (-tiny, tiny, 1.0),
            (tiny, -tiny, 1.0),
            (tiny / 2, 8.0, 1.0),
            (8.0, tiny / 8, 1.0),
            (-8.0, -tiny / 8, -1.0),
            (2.0, -3.0, tiny / 8),
            (-2.0, 3.0, -tiny / 8),
        ),
        device="cuda",
        dtype=torch.bfloat16,
    )
    gate_up = torch.zeros((1, 2 * width), device="cuda", dtype=torch.bfloat16)
    grad = torch.zeros((1, width), device="cuda", dtype=torch.bfloat16)
    count = triples.shape[0]
    gate_up[0, :count], gate_up[0, width : width + count], grad[0, :count] = triples.unbind(1)
    return gate_up, grad


def _operands(rows: int, width: int, values: str, grad_layout: str) -> tuple[torch.Tensor, torch.Tensor]:
    """A ``[rows, 2 * width]`` bf16 ``[gate | up]`` and an upstream gradient in ``grad_layout``."""
    if values == "subnormal":
        return _subnormal_operands(width)
    generator = torch.Generator(device="cuda").manual_seed(rows + width)
    options = {"device": "cuda", "dtype": torch.bfloat16, "generator": generator}
    gate_up = torch.randn((rows, 2 * width), **options)
    gate, up = gate_up.chunk(2, dim=-1)
    if values == "near_zero":
        gate_up.mul_(2**-12)
        tiny = torch.finfo(torch.bfloat16).tiny
        edges = torch.tensor((-0.0, 0.0, -tiny, tiny, -(2**-12), 2**-12, -(2**-7), 2**-7), device="cuda")
        gate[0, : edges.numel()] = edges
        up[0, : edges.numel()] = -edges
    elif values == "saturated":
        # Both softcaps saturate, and sigmoid(g) is subnormal near g = -88 and exp(-g) overflows below it.
        gate.mul_(56.0)
        up.mul_(120.0)
        edges = torch.tensor(
            (-512, -128, -100, -88.5, -88, -87.5, -25, -4, -1.375, 0, 4, 25, 100, 128, 512), device="cuda"
        )
        gate[0, : edges.numel()] = edges
        up[0, : edges.numel()] = edges.flip(0)
    if grad_layout == "transposed":
        grad = torch.randn((width, rows), **options).T
    elif grad_layout == "expanded":
        grad = torch.randn((1, width), **options).expand(rows, -1)
    else:
        grad = torch.randn((rows, width), **options)
    return gate_up, grad


def _eager(module: nn.Module, gate_up: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The module's forward and its autograd input gradient as the EP layer runs them (halves of a fused projection,
    under bf16 autocast), slice by slice: every op is elementwise, so slicing moves no bit."""
    outputs, grads = [], []
    for values, upstream in zip(gate_up.split(REFERENCE_ROWS), grad.split(REFERENCE_ROWS), strict=True):
        operand = values.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = module.forward(*operand.chunk(2, dim=-1))
        out.backward(upstream)
        outputs.append(out.detach())
        grads.append(operand.grad)
    return torch.cat(outputs), torch.cat(grads)


class _KernelCalls:
    """Counts the fused Function's applications, so a combine that fell back to the module cannot pass as exact."""

    def __init__(self):
        self.count = 0
        self._apply = softcapped_swiglu._PackedSoftcappedSwiGLU.apply

    def __call__(self, *args):
        self.count += 1
        return self._apply(*args)


def _differing(actual: torch.Tensor, expected: torch.Tensor) -> int:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16
    return int((actual.view(torch.int16) != expected.view(torch.int16)).sum())


def _check_bitwise(module: nn.Module, combine: SoftcappedSwiGLU, rows: int, width: int, values: str, layout: str):
    gate_up, grad = _operands(rows, width, values, layout)
    expected_out, expected_grad = _eager(module, gate_up, grad)
    operand = gate_up.clone().requires_grad_(True)
    calls = _KernelCalls()
    with (
        patch.object(softcapped_swiglu._PackedSoftcappedSwiGLU, "apply", calls),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        out = combine.packed(operand)
    out.backward(grad)
    assert calls.count == 1, f"the combine ran the kernel {calls.count} times, not once"
    assert out.is_contiguous() and operand.grad.is_contiguous()
    gate_grad, up_grad = operand.grad.chunk(2, dim=-1)
    expected_gate, expected_up = expected_grad.chunk(2, dim=-1)
    differing = {
        "output": _differing(out, expected_out),
        "gate_grad": _differing(gate_grad, expected_gate),
        "up_grad": _differing(up_grad, expected_up),
    }
    assert not any(differing.values()), f"{rows} rows of {values}: elements differing from eager {differing}"


def test_kernels_match_the_module_bit_for_bit(module_cls: type, width: int, gate_cap: float, up_cap: float):
    """The softcap divides as torch's CUDA division by a CPU scalar does, a multiply by ``1 / cap`` computed in fp64 and
    rounded to fp32; a reciprocal taken in fp32, a fused multiply-add or a flushed subnormal moves bits here."""
    module = _module(module_cls, gate_cap, up_cap)
    combine = resolve_softcapped_swiglu(module)
    assert isinstance(combine, SoftcappedSwiGLU), f"{module_cls.__name__} at caps {gate_cap}, {up_cap} not latched"
    for label, rows, values, layout in CASES:
        _check_bitwise(module, combine, rows, width, values, layout)
        log(f"  {module_cls.__name__} width {width} {label}: bit-identical")
        torch.cuda.empty_cache()


def test_past_int32_offsets(width: int, gate_cap: float, up_cap: float):
    """Rows address in int64: past 2**31 elements an int32 offset wraps negative."""
    rows = 2**31 // (2 * width) + 1
    module = _module(Inkling2LoopSoftcappedSwiGLU, gate_cap, up_cap)
    _check_bitwise(module, resolve_softcapped_swiglu(module), rows, width, "normal", "contiguous")
    torch.cuda.empty_cache()


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_one_compile_serves_every_row_count(width: int, gate_cap: float, up_cap: float):
    """The routed row count changes every step; its class (1, a multiple of 16, neither) must not select a new binary,
    which would compile mid-run."""
    kernels = (softcapped_swiglu._softcapped_swiglu_fwd_kernel, softcapped_swiglu._softcapped_swiglu_bwd_kernel)
    combine = resolve_softcapped_swiglu(_module(Inkling2LoopSoftcappedSwiGLU, gate_cap, up_cap))

    def run(rows: int) -> None:
        operand = torch.randn((rows, 2 * width), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        combine.packed(operand).sum().backward()

    run(16)
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    for rows in (1, 17, 33, 48, 1025, 70_001):
        run(rows)
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a row count compiled a new binary"


def _no_kernel(*_args):
    raise AssertionError("an operand off the kernels' contract reached them")


def test_off_contract_operands_run_the_module(width: int, gate_cap: float, up_cap: float):
    """A strided, fp32, 3-D or other-width ``[gate | up]`` runs the module's forward, never the kernels."""
    module = _module(Inkling2LoopSoftcappedSwiGLU, gate_cap, up_cap)
    combine = resolve_softcapped_swiglu(module)
    rows = 33
    wide = torch.randn((rows, 2 * width + 64), device="cuda", dtype=torch.bfloat16)
    operands = {
        "column_window": wide[:, : 2 * width],
        "transposed": torch.randn((2 * width, rows), device="cuda", dtype=torch.bfloat16).T,
        "fp32": torch.randn((rows, 2 * width), device="cuda"),
        "three_dims": torch.randn((2, rows, 2 * width), device="cuda", dtype=torch.bfloat16),
        "other_width": torch.randn((rows, 2 * width - 2 * 128), device="cuda", dtype=torch.bfloat16),
    }
    with patch.object(softcapped_swiglu._PackedSoftcappedSwiGLU, "apply", _no_kernel):
        for name, operand in operands.items():
            assert not combine.supports_fused(operand), name
            expected = module.forward(*operand.chunk(2, dim=-1))
            assert torch.equal(combine.packed(operand), expected), name


def test_the_switch_runs_the_module(width: int, gate_cap: float, up_cap: float):
    """``HALO_FUSED_GLU=0`` turns these kernels off with the other GLU kernels."""
    module = _module(Inkling2LoopSoftcappedSwiGLU, gate_cap, up_cap)
    combine = resolve_softcapped_swiglu(module)
    operand = torch.randn((16, 2 * width), device="cuda", dtype=torch.bfloat16)
    with (
        patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
        patch.object(softcapped_swiglu._PackedSoftcappedSwiGLU, "apply", _no_kernel),
    ):
        assert torch.equal(combine.packed(operand), module.forward(*operand.chunk(2, dim=-1)))


def _mini_layer(width: int, gate_cap: float, up_cap: float) -> EPInkling2LoopMoELayer:
    """Inkling-2-Mini's block at a real expert width over a narrow hidden size, its experts frozen as the attention-LoRA
    row trains them, wrapped at ep1 on grouped GEMM."""
    experts, hidden = 8, 256
    torch.manual_seed(0)
    config = Inkling2LoopTextConfig(
        n_routed_experts=experts,
        num_experts_per_tok=2,
        route_scale=2.5,
        mlp_gate_softcap=gate_cap,
        mlp_up_softcap=up_cap,
        hidden_size=hidden,
        moe_intermediate_size=width,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=32,
    )
    block = Inkling2LoopSparseMoeBlock(config).to(torch.bfloat16)
    block.gate.float()
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.05)
    layer = EPInkling2LoopMoELayer(block, single_process_ep_config(experts, use_grouped_gemm=True)).cuda()
    for _, parameter in layer.expert_named_params():
        parameter.requires_grad_(False)
    return layer


def test_mini_layer_runs_the_kernels_with_the_eager_result():
    """The layer latches the combine and its packed path, warm-up included, runs the kernels; its output and input
    gradient equal the same layer's under ``HALO_FUSED_GLU=0`` bit for bit."""
    width, gate_cap, up_cap = min(EXACT_SHAPES)
    layer = _mini_layer(width, gate_cap, up_cap)
    assert isinstance(layer._fused_glu_mul, SoftcappedSwiGLU)
    hidden = torch.randn((2, 96, 256), device="cuda", dtype=torch.bfloat16)
    grad = torch.randn_like(hidden)

    def step() -> tuple[torch.Tensor, torch.Tensor]:
        inputs = hidden.clone().requires_grad_(True)
        out = layer(inputs)
        out.backward(grad)
        return out.detach(), inputs.grad

    calls = _KernelCalls()
    with patch.object(softcapped_swiglu._PackedSoftcappedSwiGLU, "apply", calls):
        fused_out, fused_grad = step()
    assert calls.count >= 1, "the layer's packed combine never reached the kernels"
    with (
        patch.object(fused_glu, "_FUSED_GLU_ENABLED", False),
        patch.object(softcapped_swiglu._PackedSoftcappedSwiGLU, "apply", _no_kernel),
    ):
        eager_out, eager_grad = step()
    assert _differing(fused_out, eager_out) == 0, "the layer's output moved"
    assert _differing(fused_grad, eager_grad) == 0, "the layer's input gradient moved"


@gpu_test_main(exact_world_size=1, prefix="softcapped_swiglu", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    total_gib = torch.cuda.mem_get_info()[1] / 2**30
    for width, gate_cap, up_cap in sorted(EXACT_SHAPES):
        shape = f"{width}-{gate_cap}-{up_cap}"
        for module_cls in MODULE_CLASSES:
            record_check(
                checks,
                f"kernels_match_the_module_bit_for_bit[{module_cls.__name__}-{shape}]",
                lambda: test_kernels_match_the_module_bit_for_bit(module_cls, width, gate_cap, up_cap),
            )
        if total_gib >= PAST_INT32_MIN_GIB:
            record_check(
                checks, f"past_int32_offsets[{shape}]", lambda: test_past_int32_offsets(width, gate_cap, up_cap)
            )
        else:
            log(f"past_int32_offsets[{shape}] not run: needs ~{PAST_INT32_MIN_GIB} GiB, have {total_gib:.0f} GiB")
        record_check(
            checks,
            f"one_compile_serves_every_row_count[{shape}]",
            lambda: test_one_compile_serves_every_row_count(width, gate_cap, up_cap),
        )
        record_check(
            checks,
            f"off_contract_operands_run_the_module[{shape}]",
            lambda: test_off_contract_operands_run_the_module(width, gate_cap, up_cap),
        )
        record_check(
            checks,
            f"the_switch_runs_the_module[{shape}]",
            lambda: test_the_switch_runs_the_module(width, gate_cap, up_cap),
        )
    record_check(
        checks,
        "mini_layer_runs_the_kernels_with_the_eager_result",
        test_mini_layer_runs_the_kernels_with_the_eager_result,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
