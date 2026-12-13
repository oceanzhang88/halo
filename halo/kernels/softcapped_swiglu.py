"""Inkling 2's softcapped SwiGLU over a packed ``[gate | up]`` bf16 expert projection: one Triton kernel per direction,
bit-identical on CUDA to the module's eager forward and to the gradient autograd takes through it, and the combine latch
that runs them where an operand fits. The backward keeps only the bf16 input, not the eager graph's fp32 intermediates."""

from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra import libdevice

from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.lowp.fake_quant_triton import mul_rn

logger = logging.getLogger(__name__)

# (expert width, gate softcap, up softcap) the GPU test proves bit for bit: Inkling-2-Mini's experts, then Inkling 2's.
EXACT_SHAPES = frozenset({(1152, 4.0, 25.0), (2304, 4.0, 25.0)})
# Each width above is a multiple of the columns per program, so no column is masked.
_BLOCK_COLS = 128
_BLOCK_ROWS = 8

# Gate and up values over both softcaps' linear and saturated ranges and the sigmoid's tails: a sigmoid of the capped
# gate, a cap applied to the wrong half or a dropped cap computes another function on this grid.
_PROBE_VALUES = (-64.0, -8.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 8.0, 64.0)


@triton.jit
def _add_rn(a, b):
    """IEEE fp32 sum with subnormals preserved, the companion of ``mul_rn``."""
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _softcap_tanh(x, CAP: tl.constexpr):
    """``tanh(x / CAP)``. torch divides by a CPU scalar as a multiply by ``1 / CAP`` taken in fp64 and rounded to fp32,
    which is what this constexpr reciprocal becomes. libdevice's ``tanh`` flushes a subnormal argument, whose ``tanh``
    rounds to the argument itself."""
    scaled = mul_rn(x, 1.0 / CAP)
    subnormal = (scaled.to(tl.uint32, bitcast=True) & 0x7FFFFFFF) < 0x00800000
    return tl.where(subnormal, scaled, libdevice.tanh(scaled))


@triton.jit
def _activation_terms(gate, up, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    """``tanh(gate / GATE_CAP)``, ``tanh(up / UP_CAP)`` and ``sigmoid(gate)``, the last as torch's ``1 / (1 + exp(-g))``
    with an IEEE division."""
    gate_tanh = _softcap_tanh(gate, GATE_CAP)
    up_tanh = _softcap_tanh(up, UP_CAP)
    sigmoid = tl.math.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    return gate_tanh, up_tanh, sigmoid


@triton.jit
def _load_halves(gate_up_ptr, rows, WIDTH: tl.constexpr, BLOCK_ROWS: tl.constexpr, BLOCK_COLS: tl.constexpr):
    """This program's tile of the gate half and the up half in fp32, with its row and column indices and row mask; rows
    index in int64, as ``rows * 2 * WIDTH`` passes 2**31 at large routed batches."""
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    col = tl.program_id(1) * BLOCK_COLS + tl.arange(0, BLOCK_COLS)
    mask = (row < rows)[:, None]
    offset = row[:, None] * (2 * WIDTH) + col[None, :]
    gate = tl.load(gate_up_ptr + offset, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + offset + WIDTH, mask=mask, other=0.0).to(tl.float32)
    return row, col, mask, offset, gate, up


# ``rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile its own binary.
@triton.jit(do_not_specialize=["rows"])
def _softcapped_swiglu_fwd_kernel(
    gate_up_ptr,
    out_ptr,
    rows,
    WIDTH: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row, col, mask, _, gate, up = _load_halves(gate_up_ptr, rows, WIDTH, BLOCK_ROWS, BLOCK_COLS)
    gate_tanh, up_tanh, sigmoid = _activation_terms(gate, up, GATE_CAP, UP_CAP)
    # The module's ``(tanh(g / c) * c) * sigmoid(g) * (tanh(u / c') * c')``, left to right.
    out = mul_rn(mul_rn(mul_rn(gate_tanh, GATE_CAP), sigmoid), mul_rn(up_tanh, UP_CAP))
    out_offset = row[:, None] * WIDTH + col[None, :]
    tl.store(out_ptr + out_offset, out.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _softcapped_swiglu_bwd_kernel(
    gate_up_ptr,
    grad_out_ptr,
    grad_gate_up_ptr,
    rows,
    WIDTH: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_COLS: tl.constexpr,
):
    row, col, mask, offset, gate, up = _load_halves(gate_up_ptr, rows, WIDTH, BLOCK_ROWS, BLOCK_COLS)
    grad = tl.load(grad_out_ptr + row[:, None] * WIDTH + col[None, :], mask=mask, other=0.0).to(tl.float32)
    gate_tanh, up_tanh, sigmoid = _activation_terms(gate, up, GATE_CAP, UP_CAP)
    gate_capped = mul_rn(gate_tanh, GATE_CAP)
    up_capped = mul_rn(up_tanh, UP_CAP)
    # The forward's two products, differentiated one at a time.
    grad_product = mul_rn(grad, up_capped)
    grad_gate_capped = mul_rn(grad_product, sigmoid)
    grad_sigmoid = mul_rn(grad_product, gate_capped)
    grad_up_capped = mul_rn(grad, mul_rn(gate_capped, sigmoid))
    # Back through ``tanh(x * (1 / c)) * c``: the multiply by ``c``, torch's ``g * (1 - t * t)``, whose ``1 - t * t``
    # nvcc fuses, then the multiply by the reciprocal.
    grad_gate_tanh = mul_rn(
        mul_rn(mul_rn(grad_gate_capped, GATE_CAP), tl.fma(-gate_tanh, gate_tanh, 1.0)), 1.0 / GATE_CAP
    )
    grad_up = mul_rn(mul_rn(mul_rn(grad_up_capped, UP_CAP), tl.fma(-up_tanh, up_tanh, 1.0)), 1.0 / UP_CAP)
    # torch's sigmoid backward, ``g * (1 - s) * s``, then the sum of the gate's two paths.
    grad_gate = _add_rn(grad_gate_tanh, mul_rn(mul_rn(grad_sigmoid, 1.0 - sigmoid), sigmoid))
    tl.store(grad_gate_up_ptr + offset, grad_gate.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)
    tl.store(grad_gate_up_ptr + offset + WIDTH, grad_up.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask=mask)


def _launch_meta(rows: int, width: int, gate_cap: float, up_cap: float) -> tuple[tuple[int, int], dict]:
    """The grid and the compile-time arguments; fp fusion off, since a contracted multiply-add rounds once where the eager
    ops round twice."""
    grid = (triton.cdiv(rows, _BLOCK_ROWS), width // _BLOCK_COLS)
    meta = {
        "WIDTH": width,
        "GATE_CAP": gate_cap,
        "UP_CAP": up_cap,
        "BLOCK_ROWS": _BLOCK_ROWS,
        "BLOCK_COLS": _BLOCK_COLS,
        "enable_fp_fusion": False,
    }
    return grid, meta


class _PackedSoftcappedSwiGLU(torch.autograd.Function):
    """Over a contiguous ``[rows, 2W]`` bf16 ``[gate | up]``; the gradient comes back as one ``[rows, 2W]`` buffer.
    First order only: a double backward raises."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        ctx.save_for_backward(gate_up)
        ctx.caps = (gate_cap, up_cap)
        rows, width = gate_up.shape[0], gate_up.shape[1] // 2
        out = torch.empty((rows, width), device=gate_up.device, dtype=gate_up.dtype)
        grid, meta = _launch_meta(rows, width, gate_cap, up_cap)
        _softcapped_swiglu_fwd_kernel[grid](gate_up, out, rows, **meta)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        (gate_up,) = ctx.saved_tensors
        rows, width = gate_up.shape[0], gate_up.shape[1] // 2
        grad_gate_up = torch.empty_like(gate_up)
        grid, meta = _launch_meta(rows, width, *ctx.caps)
        _softcapped_swiglu_bwd_kernel[grid](gate_up, grad_out.contiguous(), grad_gate_up, rows, **meta)
        return grad_gate_up, None, None


class SoftcappedSwiGLU:
    """A layer's combine latch for Inkling 2's softcapped SwiGLU: called on separate halves it runs the module's own
    ``forward``; :meth:`packed` runs the fused kernels over a ``[gate | up]`` it :meth:`supports_fused`, the module's
    ``forward`` over any other."""

    def __init__(self, forward: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], gate_cap: float, up_cap: float):
        self._forward = forward
        self.gate_cap, self.up_cap = gate_cap, up_cap
        self._packed_widths = frozenset(
            2 * width for width, gate, up in EXACT_SHAPES if (gate, up) == (gate_cap, up_cap)
        )

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        return self._forward(gate, up)

    def supports_fused(self, gate_up: torch.Tensor) -> bool:
        """A contiguous, non-empty 2-D bf16 CUDA ``[gate | up]`` at a width :data:`EXACT_SHAPES` pairs with these caps,
        under ``HALO_FUSED_GLU``."""
        return (
            fused_glu_enabled()
            and gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
            and gate_up.dim() == 2
            and gate_up.shape[0] > 0
            and gate_up.shape[1] in self._packed_widths
            and gate_up.is_contiguous()
        )

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if self.supports_fused(gate_up):
            return _PackedSoftcappedSwiGLU.apply(gate_up, self.gate_cap, self.up_cap)
        return self._forward(*gate_up.chunk(2, dim=-1))


def _softcapped_swiglu_reference(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """The function the kernels compute: the sigmoid reads the raw gate, the softcaps bound its linear factor and up."""
    gate_capped = torch.tanh(gate / gate_cap) * gate_cap
    up_capped = torch.tanh(up / up_cap) * up_cap
    return gate_capped * torch.sigmoid(gate) * up_capped


def _computes_softcapped_swiglu(forward: Callable, gate_cap: float, up_cap: float) -> bool:
    """Bit for bit over the probe grid in fp32 on CPU. Behavioural, so a patched or reworded upstream forward keeps the
    eager combine; latched at construction, like the other fused combines."""
    values = torch.tensor(_PROBE_VALUES, dtype=torch.float32)
    gate, up = values.repeat_interleave(values.numel()), values.repeat(values.numel())
    try:
        with torch.no_grad():
            out = forward(gate, up)
    except Exception:
        logger.warning(f"{forward!r} could not be probed as a softcapped SwiGLU; keeping its eager combine.")
        return False
    expected = _softcapped_swiglu_reference(gate, up, gate_cap, up_cap)
    return isinstance(out, torch.Tensor) and out.dtype == expected.dtype and torch.equal(out, expected)


def resolve_softcapped_swiglu(act_fn: object) -> SoftcappedSwiGLU | None:
    """The fused combine for ``act_fn``, an Inkling 2 ``SoftcappedSwiGLU`` whose ``gate_softcap`` and ``up_softcap``
    :data:`EXACT_SHAPES` names and whose ``forward`` computes that function; None for any other activation."""
    caps = tuple(getattr(getattr(act_fn, name, None), "softcap", None) for name in ("gate_softcap", "up_softcap"))
    if not all(isinstance(cap, (int, float)) for cap in caps):
        return None
    gate_cap, up_cap = (float(cap) for cap in caps)
    if not any((gate, up) == (gate_cap, up_cap) for _, gate, up in EXACT_SHAPES):
        return None
    if not _computes_softcapped_swiglu(act_fn.forward, gate_cap, up_cap):
        return None
    return SoftcappedSwiGLU(act_fn.forward, gate_cap, up_cap)
