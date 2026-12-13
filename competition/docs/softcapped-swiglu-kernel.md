# Fused softcapped SwiGLU for Inkling 2's experts

Inkling 2 and Inkling-2-Mini compute each expert's activation as a softcapped SwiGLU: the sigmoid reads the raw gate,
`tanh` softcaps bound the gate's linear factor (cap 4) and the up half (cap 25), and the product runs in fp32. Halo's EP
layers ran it through the module's own eager forward: twelve fp32 elementwise kernels per call, which keep six fp32
tensors of the expert width for the backward.

This change runs it as one Triton kernel for the forward and one for the backward, over the packed `[gate | up]`
projection the grouped GEMM writes. The output and both gradient halves equal the eager path bit for bit, which the GPU
test proves at both expert widths on an RTX PRO 6000 Blackwell ([Results](#results)), so the training the row runs
stays the same.

On the reference row `inkling2-mini-sft-lora-1gpu`, measured on one RTX PRO 6000 Blackwell with 3 repeats a side, 25
steps and seed 42, the change trains 1,557.9 → 1,814.2 tokens/s/GPU (geometric mean over the row's points), a gain of
1.1645. All 7 points that fit are outside noise, with speedups from 1.062 to 1.197. Peak memory does not change, and
16k and 32k tokens do not fit on either side ([Step time](#step-time)). Only Inkling-2-Mini's row is timed. Inkling
2's row needs 4 GPUs and was not run.

Team lead: @oceanzhang88

## What changed

| File | Change |
|---|---|
| `halo/kernels/softcapped_swiglu.py` | New. The forward and backward kernels, the `torch.autograd.Function` around them, the `SoftcappedSwiGLU` combine and `resolve_softcapped_swiglu`, which decides whether a module gets it. |
| `halo/distributed/expert_parallel/families/inkling2.py` | `EPInkling2MoELayer` latches the combine where `resolve_softcapped_swiglu` returns one, and its `_glu_combine_packed` hands the packed projection to it. |
| `tests/gpu/kernels/test_softcapped_swiglu.py`, `tests/gpu/manifest.py` | New GPU test and its manifest row. |
| `tests/cpu/kernels/test_softcapped_swiglu.py` | New CPU test of the latch and the dispatch. |

The change adds no config key or environment variable, and `pyproject.toml`, `uv.lock` and the image stay as they are.
The kit's row runs its own config on both commits, so the fused path is the default.

## When the kernels run

The layer latches the kernels at construction when the expert activation passes two checks. First, its
`gate_softcap.softcap` and `up_softcap.softcap` read as numbers that `EXACT_SHAPES` pairs. Second, its `forward`
computes the softcapped SwiGLU bit for bit on a probe grid on CPU. A patched or reworded upstream forward keeps the eager
combine. The layer's construction line names the combine: `glu_combine=SoftcappedSwiGLU`.

Per call, the kernels take the operand when all of these hold, and the module's own forward runs otherwise:

- the tensor is on CUDA, bf16, 2-D, contiguous and has at least one row;
- its width is `2 * W` for a `(W, gate cap, up cap)` in `EXACT_SHAPES` with the module's caps;
- `HALO_FUSED_GLU` is not `0`.

`EXACT_SHAPES` holds two triples and nothing else engages. `(1152, 4.0, 25.0)` is Inkling-2-Mini's expert and
`(2304, 4.0, 25.0)` is Inkling 2's. The same GPU test proves both bit-identical at the op level ([Results](#results)).

There is no bound on the row count. Rows are addressed in int64, so a micro-batch past 2**31 elements runs the same
kernel. On `inkling2-mini-sft-lora-1gpu` at EP1 the projection has `tokens * 8` rows: up to 524,288 at the row's
65,536-token cap. Both kernels leave the row count unspecialized, so one binary serves every routed batch. The EP
warm-up runs the forward and backward before the first dispatch, as it does for the other GLU kernels.

## Rounding, step by step

The eager forward and its autograd backward on CUDA are a fixed sequence of fp32 operations, each rounded once to
nearest. The kernels perform the same operations in the same order with the same roundings. The table follows one
element through the forward, `(tanh(g / 4) * 4) * sigmoid(g) * (tanh(u / 25) * 25)`, in torch 2.11.0.

| Eager step | What torch's CUDA kernel computes | Kernel |
|---|---|---|
| `gate.float()`, `up.float()` | exact widening | `.to(tl.float32)` on load |
| `x / cap`, a CPU scalar divisor | `x * inv`, with `inv = float(1.0 / double(cap))`: the reciprocal in fp64, rounded to fp32 (`BinaryDivTrueKernel.cu`) | `mul_rn(x, 1.0 / CAP)`, the constexpr reciprocal evaluated in fp64 and rounded to fp32 when it becomes an operand |
| `torch.tanh` | libdevice `tanhf` | libdevice `tanh`. Triton links libdevice in its flush-to-zero mode, which differs only on a subnormal argument, so the kernel returns the argument itself below 2**-126, as `tanhf` does there |
| `* cap` | one fp32 multiply | `mul_rn` |
| `torch.sigmoid` | `1 / (1 + exp(-g))`, libdevice `expf`, IEEE division | the same, with `tl.math.div_rn` |
| the two products | one rounding each, left to right | `mul_rn` each, in that order |
| `.to(bf16)` | round to nearest even | `fp_downcast_rounding="rtne"` |

The backward follows the autograd graph of that forward. Each product's gradient is one multiply. `TanhBackward`
computes `g * (1 - t * t)`, and nvcc contracts `1 - t * t` into a fused multiply-add in torch's kernel, so the kernel
uses `tl.fma(-t, t, 1.0)` there and nowhere else. The division's gradient is the same reciprocal multiply as the
forward. `SigmoidBackward` computes `(g * (1 - s)) * s`. The gate's two paths meet in one fp32 add, whose result does
not depend on their order. Both halves are rounded to bf16 into one `[rows, 2W]` buffer, which is what the backward of
`chunk` assembles.

The compiler is kept from changing a rounding in three places:

- every multiply is `mul.rn.f32` and the final add `add.rn.f32`, as inline PTX that keeps subnormals (`mul_rn` from
  `halo/kernels/lowp/fake_quant_triton.py`, which the fused dequant already uses);
- both kernels launch with `enable_fp_fusion=False`, so neither LLVM nor ptxas contracts a multiply and an add;
- the remaining plain additions (`1 + exp(-g)` and `1 - s`) give the same result with or without a subnormal operand,
  since 1 absorbs it.

Every element is computed by itself, with no reduction, so the result does not depend on the row count, the tile or
the launch order.

### Hardware

Bit identity is proven where the GPU test passes: so far an RTX PRO 6000 Blackwell Server Edition (compute capability
12.0) with torch 2.11.0+cu130, Triton 3.6.0 and transformers 5.24.1. H100, H200, B200 and B300 have not run it. The
argument does not depend on the architecture. In the libdevice that Triton 3.6.0 ships, `__nv_tanhf` and `__nv_expf`
branch on the flush-to-zero setting only, never on the architecture, and both sides run the same hardware
approximations (`ex2.approx`, `rcp.approx`) on the same GPU. torch's kernels are compiled per architecture from one
source; we have not compared their instruction sequences on Hopper and Blackwell.

## Memory

The eager graph saves six fp32 tensors of `[rows, W]` for the backward: both `tanh` results, the sigmoid, the capped
gate, the capped up half and their product. That is 24 bytes per output element. The kernel's Function saves the bf16
input alone, 4 bytes per output element. These figures come from autograd's saved tensors. Measured above the
operands, one forward and backward peaks at 2,736 MiB eager against 432 MiB fused at 1,152 × 65,536 rows
([Op level](#op-level)).
Under reentrant gradient checkpointing they exist only while one layer recomputes in the backward. So they lower the
peak inside a layer's backward and do not add up across layers.

## Blast radius

- Families: Inkling 2 and Inkling-2-Mini, through `EPInkling2MoELayer` and its subclass, and only when the activation
  latches as described above. No other family's code path changes, and neither `compute.py` nor `fused_glu.py` changes.
- Layouts: every layout that reaches `_glu_combine_packed`. That covers EP1 and EP ≥ 2 on grouped GEMM, the per-expert
  loop and the frozen quantized banks. Under expert TP the halves are stored apart and the module's forward runs, as
  before.
- Autograd: first order. A double backward raises (`once_differentiable`), and nothing under `halo/` asks autograd for
  one. Gradient checkpointing, reentrant as the row runs it or not, recomputes the Function by calling it again.
- Hardware: NVIDIA CUDA, Hopper and Blackwell, through Triton's NVIDIA backend.
- Off switch: `HALO_FUSED_GLU=0` already turns every fused GLU combine off. It turns this one off too, and the
  construction line then reads `glu_combine=eager`.

## Sensitive paths

`halo/distributed/expert_parallel/families/inkling2.py` is under `halo/distributed/**` in `.github/sensitive-paths`.
The change there latches the combine and adds the one `_glu_combine_packed` override above. `halo/kernels/softcapped_swiglu.py`
is new and not listed. Nothing needs a lock change or an image rebuild.

## Tests

`tests/gpu/kernels/test_softcapped_swiglu.py`, one GPU, compares bf16 bits (`view(torch.int16)`), never a tolerance:

- the output, the gate gradient and the up gradient against transformers' `Inkling2SoftcappedSwiGLU` and
  `Inkling2LoopSoftcappedSwiGLU` under bf16 autocast, at every triple of `EXACT_SHAPES`, on 1 row, 17 rows with a
  transposed upstream gradient, 7 near-zero rows with a broadcast gradient, subnormal arguments and products, 129
  saturated rows (both softcaps, sigmoid near and past its fp32 underflow), 65,536 rows and 524,288 rows;
- a case past 2**31 elements, on a GPU with at least 40 GiB;
- that the Function ran once per call, so a fallback to the module cannot pass as exact;
- that a strided, fp32, 3-D or other-width operand and `HALO_FUSED_GLU=0` run the module and never the kernels;
- that one compiled binary serves row counts 1, 16, 17, 33, 48, 1,025 and 70,001;
- that Inkling-2-Mini's EP layer at EP1 on grouped GEMM, at the real expert width, runs the kernels, warm-up included.
  Its output and input gradient equal the same layer's under `HALO_FUSED_GLU=0`.

`tests/cpu/kernels/test_softcapped_swiglu.py` checks the latch and the dispatch on CPU, where the path is eager: which
activations and caps latch, integer caps reaching the kernels as floats, which operands reach the Function and which run
the module, the switch, expert TP's separate halves and the unspecialized row count.

## Results

All on one NVIDIA RTX PRO 6000 Blackwell Server Edition (97,887 MiB, compute capability 12.0, driver 580.82.07), in the
Halo 1.3.0 image with torch 2.11.0+cu130, Triton 3.6.0 and transformers 5.24.1, at the commit that adds the kernels.

| What | Result |
|---|---|
| GPU test, `tests/gpu/kernels/test_softcapped_swiglu.py` | 13 of 13 checks pass in 17 s. All 28 cases (2 module classes, 2 widths, 7 row counts) are bit-identical in the output, the gate gradient and the up gradient. The past-2**31 case passes at both widths, and so does the Inkling-2-Mini layer check. |
| CPU tests that reach the changed files | 285 passed |
| `tests/cpu/conventions` | 766 passed, 4 skipped (tokenizers missing from the local Hub cache) |
| `ruff check .`, `ruff format --check .` | clean |
| Op level, `competition/bench/softcapped_swiglu_op.py` | All 8 cases bit-identical. Forward and backward run 6.98× to 15.57× faster, geometric mean 12.93× ([Op level](#op-level)) |
| Step time, `inkling2-mini-sft-lora-1gpu`, 3 repeats a side | Verdict pass. Gain 1.1645 (+16.45%), the geometric mean over the 7 of 9 points that fit, all 7 outside noise. Every check passes on every repeat, and peak memory is equal at every point. 16k and 32k do not fit on base or head ([Step time](#step-time)) |

### Op level

`competition/bench/softcapped_swiglu_op.py` on the same GPU and software, kernel source sha256
`ad4af5284e62ef6627ee36050da0e77d99abef1ff5c26e9a577cdda085607b9b`. Each case times one forward and backward over a
random bf16 `[rows, 2W]` operand, the median of 20 timed calls a side, and records each side's peak allocation above the
operands. The same run checks the output and the input gradient bit for bit, and all 8 cases match.

| Width | Rows | Eager ms | Fused ms | Speedup | Eager peak MiB | Fused peak MiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1,152 | 8,192 | 0.939 | 0.134 | 6.98× | 342 | 54 |
| 1,152 | 32,768 | 6.423 | 0.464 | 13.84× | 1,368 | 216 |
| 1,152 | 65,536 | 12.922 | 0.879 | 14.70× | 2,736 | 432 |
| 1,152 | 524,288 | 103.345 | 6.669 | 15.50× | 21,888 | 3,456 |
| 2,304 | 8,192 | 2.602 | 0.253 | 10.27× | 684 | 108 |
| 2,304 | 32,768 | 12.922 | 0.881 | 14.67× | 2,736 | 432 |
| 2,304 | 65,536 | 25.837 | 1.713 | 15.08× | 5,472 | 864 |
| 2,304 | 524,288 | 207.297 | 13.312 | 15.57× | 43,776 | 6,912 |

The no-grad forward alone, the first pass of a reentrant checkpoint, runs 5.30× to 16.24× faster.

These numbers are the activation alone, on synthetic operands. They are not the step-time gain: the expert GEMMs,
attention, routing and the rest of the step do not change, so the gain on the reference row is the judged number
([Step time](#step-time)). Nor does the op's lower peak lower the step's peak by itself. The kit reports the run's
highest `torch.cuda.max_memory_allocated()`, and under the row's reentrant checkpointing the activation's saved tensors
are alive only from an expert layer's recompute to that layer's expert backward. In the judged run the row's peak is
the same on both sides at every point, so it falls outside that window. Which allocation sets it has not been traced.

### Step time

`python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 70cd62be9e925056afac9b8fa005bb72573079f8`
at the commit that adds the kernels, on the GPU and software above. Each launch is a model load and 25 steps at seed 42.
Each side has one discarded warm-up launch, then 3 interleaved repeats per point. The run made 76 launches in 7,190.7
s of wall time. `compare.py report` passed every check and printed the table below. The figures are medians over 3
repeats. GiB is the peak allocated memory. The run's `result.json` and log are in
[`competition/results/inkling2-mini-sft-lora-1gpu/`](../results/inkling2-mini-sft-lora-1gpu/). The launch `dir` fields
in `result.json` are paths on the machine that ran it.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Base GiB | Head GiB |
|---|---:|---:|---:|---:|---:|
| seq 1k, batch 1 | 1,184.8 | 1,258.2 | 1.062 | 53.6 | 53.6 |
| seq 1k, largest batch that fits (8) | 1,582.8 | 1,875.1 | 1.185 | 84.2 | 84.2 |
| seq 2k, batch 1 | 1,606.2 | 1,827.5 | 1.138 | 58.0 | 58.0 |
| seq 2k, largest batch that fits (5) | 1,597.2 | 1,896.2 | 1.187 | 92.9 | 92.9 |
| seq 4k, batch 1 | 1,680.1 | 2,007.6 | 1.195 | 66.7 | 66.7 |
| seq 4k, largest batch that fits (2) | 1,667.0 | 1,994.7 | 1.197 | 84.2 | 84.2 |
| seq 8k, batch 1 (also its largest batch) | 1,653.4 | 1,975.8 | 1.195 | 84.2 | 84.2 |
| seq 16k, batch 1 | does not fit | does not fit | - | - | - |
| seq 32k, batch 1 | does not fit | does not fit | - | - | - |

Gain: 1.1645 (+16.45%), the geometric mean of the 7 points both sides fit, with all 7 outside noise. Over those points
the geometric means are 1,557.9 tokens/s/GPU for the base and 1,814.2 for the head. At 16k and 32k tokens, batch 1, every
launch stops in its first training step with `torch.OutOfMemoryError` (94.97 GiB capacity), on the base and on the head
alike. The change does not lower the step's peak, so it does not make these points fit. The checks are finite loss,
batch digests, order, data, step-1 loss, loss band and loss mean. They passed on every repeat, so both sides trained the same rows to the same losses.

A second run on another G4 of the same type (RTX PRO 6000 Blackwell Server Edition, same driver and software, same base
and head, 3 repeats a side) measured a gain of 1.167 (+16.7%). All 7 points were outside noise and every check passed.
Its speedups run from 1.073 at 1k tokens batch 1 to 1.198 at 4k tokens batch 1. Its log is
[`second-run.log`](../results/inkling2-mini-sft-lora-1gpu/second-run.log), with the table in its last 13 lines. The
manifest's result block is the first run's, the one whose `result.json` is committed.

## Reproduce

Inside the Halo 1.3.0 image, from the root of the checkout:

```bash
# Bit identity of the kernels and of the Mini layer
torchrun --nproc_per_node=1 tests/gpu/kernels/test_softcapped_swiglu.py

# Latch, dispatch and conventions on CPU
pytest -m cpu tests/cpu/kernels/test_softcapped_swiglu.py tests/cpu/conventions -q

# Op-level time and peak memory, eager against fused, with the bit check in the same run
PYTHONPATH=. python competition/bench/softcapped_swiglu_op.py

# Step time, base against this branch, on the reference row
python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base 70cd62be9e925056afac9b8fa005bb72573079f8
python scripts/benchmarks/reference/compare.py report <root>/results/inkling2-mini-sft-lora-1gpu

# One launch at one point, the manifest's run.command; run it in a checkout of the base and of this branch
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

On an RTX PRO 6000, one warm launch of the `measure` command at 4096x1 took 91.6 to 92.3 s on the base and 81.6 to 81.9
s on this branch in the judged run. That does not include the model download or the data build.

## Third-party materials

- Model: [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini), revision
  `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, as the reference row pins it.
- Data: [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k), split
  `train_sft`, revision `8049631c405ae6576f93f445c6b8166f76f5505a`, as the reference row pins it.
- Software: the Halo 1.3.0 image (torch 2.11.0+cu130, Triton 3.6.0, transformers 5.24.1, CUDA 13.0). The kernels use
  Triton and libdevice from that image and `mul_rn` from Halo's own `halo/kernels/lowp/fake_quant_triton.py`.

## Platforms used

No partner platform. Each GPU run on this page used one NVIDIA RTX PRO 6000 Blackwell Server Edition on a Google Colab
G4 runtime: the GPU test, the op-level benchmark and both runs of the reference row.
