"""Op-level time and memory of Inkling 2's softcapped SwiGLU: the eager module against Halo's fused kernels, over a
packed ``[gate | up]`` bf16 projection, with the output and the input gradient checked bit for bit in the same run.

Inside the Halo image, from the root of a checkout, with no network:
``PYTHONPATH=. python competition/bench/softcapped_swiglu_op.py``. It prints one JSON line per (width, rows) and a
summary line last, and writes nothing.
"""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
import triton
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.kernels import softcapped_swiglu
from halo.kernels.softcapped_swiglu import EXACT_SHAPES, SoftcappedSwiGLU, resolve_softcapped_swiglu

# Inkling-2-Mini's expert width is 1152 and Inkling 2's 2304; each runs its own model's module class.
MODULE_CLASSES = {1152: Inkling2LoopSoftcappedSwiGLU, 2304: Inkling2SoftcappedSwiGLU}
# 524,288 rows is 65,536 tokens routed to 8 experts each, the largest micro-batch Inkling-2-Mini's reference row trains.
DEFAULT_ROWS = (8_192, 32_768, 65_536, 524_288)
MIB = 2**20


def _sides(width: int) -> tuple[torch.nn.Module, SoftcappedSwiGLU]:
    """The model's own activation module at its caps and the combine Halo's EP layer latches for it."""
    _, gate_cap, up_cap = next(shape for shape in EXACT_SHAPES if shape[0] == width)
    module = MODULE_CLASSES[width](SimpleNamespace(mlp_gate_softcap=gate_cap, mlp_up_softcap=up_cap))
    combine = resolve_softcapped_swiglu(module)
    if not isinstance(combine, SoftcappedSwiGLU):
        raise SystemExit(f"{type(module).__name__} at caps {gate_cap}, {up_cap} did not latch the fused combine")
    return module, combine


def _forward(fn, gate_up: torch.Tensor) -> torch.Tensor:
    """Under bf16 autocast, as the EP layer runs its expert FFN."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return fn(gate_up)


def _forward_backward(fn, gate_up: torch.Tensor, grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = _forward(fn, gate_up)
    (grad_in,) = torch.autograd.grad(out, gate_up, grad)
    return out, grad_in


def _forward_no_grad(fn, gate_up: torch.Tensor) -> torch.Tensor:
    """The first pass of a reentrant checkpoint, which the recompute's forward and backward follow."""
    with torch.no_grad():
        return _forward(fn, gate_up)


def _peak_mib_above_inputs(run) -> float:
    """Peak allocation while ``run()`` executes, less what was allocated before it (the inputs among it)."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = run()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    del result
    return peak / MIB


def _time_ms(runs: dict, repeats: int) -> dict[str, list[float]]:
    """GPU milliseconds per call of each run, alternating which side goes first; synchronized on both sides of every
    timed region."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = {name: [] for name in runs}
    names = list(runs)
    for repeat in range(repeats):
        for name in names if repeat % 2 == 0 else reversed(names):
            torch.cuda.synchronize()
            start.record()
            result = runs[name]()
            end.record()
            torch.cuda.synchronize()
            samples[name].append(start.elapsed_time(end))
            del result
    return samples


def _differing(actual: torch.Tensor, expected: torch.Tensor) -> int:
    return int((actual.view(torch.int16) != expected.view(torch.int16)).sum())


def _case(width: int, rows: int, repeats: int, warmup: int, seed: int) -> dict:
    module, combine = _sides(width)
    generator = torch.Generator(device="cuda").manual_seed(seed + rows + width)
    gate_up = torch.randn((rows, 2 * width), device="cuda", dtype=torch.bfloat16, generator=generator)
    gate_up.requires_grad_(True)
    grad = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16, generator=generator)
    if not combine.supports_fused(gate_up):
        raise SystemExit(f"a [{rows}, {2 * width}] bf16 operand does not reach the fused kernels")
    # The eager side is the EP layer's base path: the module's forward over the halves of the fused projection.
    sides = {"eager": lambda operand: module.forward(*operand.chunk(2, dim=-1)), "fused": combine.packed}

    out_e, grad_e = _forward_backward(sides["eager"], gate_up, grad)
    out_f, grad_f = _forward_backward(sides["fused"], gate_up, grad)
    differing = {"output": _differing(out_f, out_e), "input_grad": _differing(grad_f, grad_e)}
    del out_e, grad_e, out_f, grad_f
    if any(differing.values()):
        raise AssertionError(f"width {width}, {rows} rows: elements differing from eager {differing}")

    fwd_bwd = {name: (lambda fn=fn: _forward_backward(fn, gate_up, grad)) for name, fn in sides.items()}
    fwd = {name: (lambda fn=fn: _forward_no_grad(fn, gate_up)) for name, fn in sides.items()}
    _time_ms(fwd_bwd, warmup)
    _time_ms(fwd, warmup)
    peak = {name: _peak_mib_above_inputs(run) for name, run in fwd_bwd.items()}
    fwd_bwd_ms = _time_ms(fwd_bwd, repeats)
    fwd_ms = _time_ms(fwd, repeats)
    median = {name: statistics.median(times) for name, times in fwd_bwd_ms.items()}
    fwd_median = {name: statistics.median(times) for name, times in fwd_ms.items()}
    return {
        "op": "inkling2_softcapped_swiglu",
        "width": width,
        "rows": rows,
        "dtype": "bfloat16",
        "repeats": repeats,
        "bit_identical": True,
        "fwd_bwd_ms_median": median,
        "fwd_bwd_ms_min": {name: min(times) for name, times in fwd_bwd_ms.items()},
        "fwd_bwd_speedup": median["eager"] / median["fused"],
        "fwd_no_grad_ms_median": fwd_median,
        "fwd_no_grad_speedup": fwd_median["eager"] / fwd_median["fused"],
        "fwd_bwd_peak_mib_above_inputs": peak,
    }


def _environment() -> dict:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    kernel_source = Path(softcapped_swiglu.__file__).read_bytes()
    return {
        "device": props.name,
        "capability": list(torch.cuda.get_device_capability()),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "transformers": transformers.__version__,
        "kernel_sha256": hashlib.sha256(kernel_source).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    widths = sorted(width for width, _, _ in EXACT_SHAPES)
    parser.add_argument("--widths", type=int, nargs="+", default=widths, choices=widths)
    parser.add_argument("--rows", type=int, nargs="+", default=list(DEFAULT_ROWS))
    parser.add_argument("--repeats", type=int, default=20, help="timed calls per side, direction and case")
    parser.add_argument("--warmup", type=int, default=5, help="untimed calls per side and direction first")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU")

    cases = []
    for width in args.widths:
        for rows in args.rows:
            try:
                case = _case(width, rows, args.repeats, args.warmup, args.seed)
            except torch.cuda.OutOfMemoryError:
                case = {"op": "inkling2_softcapped_swiglu", "width": width, "rows": rows, "error": "out of memory"}
            torch.cuda.empty_cache()
            cases.append(case)
            print(json.dumps(case, sort_keys=True), flush=True)  # noqa: T201

    measured = [case for case in cases if "error" not in case]
    speedups = [case["fwd_bwd_speedup"] for case in measured]
    summary = {
        "summary": True,
        **_environment(),
        "cases": len(cases),
        "measured": len(measured),
        "all_bit_identical": len(measured) == len(cases) and all(case["bit_identical"] for case in measured),
        "fwd_bwd_speedup_geomean": math.exp(statistics.fmean(map(math.log, speedups))) if speedups else None,
        "fwd_bwd_speedup_min": min(speedups, default=None),
        "fwd_bwd_speedup_max": max(speedups, default=None),
    }
    print(json.dumps(summary, sort_keys=True), flush=True)  # noqa: T201
    return 0 if summary["all_bit_identical"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
