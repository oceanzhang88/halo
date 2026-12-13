# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @oceanzhang88
- Branch of the public fork that holds the final code: opt-inkling-final

## What changed and why

Inkling 2's EP layers ran each expert's softcapped SwiGLU through the module's eager forward. That is twelve fp32
elementwise kernels per call, and they save six fp32 tensors of the expert width for the backward.
`halo/kernels/softcapped_swiglu.py` runs it as one Triton kernel for the forward and one for the backward, over the
packed `[gate | up]` projection that the grouped GEMM writes. The backward saves only the bf16 input. Each fp32 step
rounds where torch's CUDA kernels round, so the output and both gradient halves equal the eager path bit for bit, and
`tests/gpu/kernels/test_softcapped_swiglu.py` checks this at both expert widths. `EPInkling2MoELayer`
(`halo/distributed/expert_parallel/families/inkling2.py`, a path under `halo/distributed/**` in
`.github/sensitive-paths`) latches the kernels only at Inkling-2-Mini's or Inkling 2's width and caps. Any other
operand, and `HALO_FUSED_GLU=0`, runs the module. The fused path is the default and needs no config key, no lock change
and no image rebuild. The mechanism, the rounding table and the blast radius are in
[docs/softcapped-swiglu-kernel.md](docs/softcapped-swiglu-kernel.md).

## Result

Training throughput on the reference row rises from 1557.9 to 1814.2 tokens/s/GPU, the geometric mean over the row's
points, a gain of 1.1645. The run used one RTX PRO 6000 Blackwell and Inkling-2-Mini under the row's LoRA recipe,
25 steps, seed 42, and one warm-up launch then 3 interleaved repeats a side, against base
`70cd62be9e925056afac9b8fa005bb72573079f8`. Every check passed on every repeat, so both sides trained the same rows to
the same losses. All 7 points that fit are outside noise, and peak allocated memory is equal on both sides.

| Point | Base tokens/s/GPU | Head tokens/s/GPU | Speedup | Peak GiB, base/head |
|---|---:|---:|---:|---:|
| seq 1k, batch 1 | 1184.8 | 1258.2 | 1.062 | 53.6/53.6 |
| seq 1k, largest batch that fits (8) | 1582.8 | 1875.1 | 1.185 | 84.2/84.2 |
| seq 2k, batch 1 | 1606.2 | 1827.5 | 1.138 | 58.0/58.0 |
| seq 2k, largest batch that fits (5) | 1597.2 | 1896.2 | 1.187 | 92.9/92.9 |
| seq 4k, batch 1 | 1680.1 | 2007.6 | 1.195 | 66.7/66.7 |
| seq 4k, largest batch that fits (2) | 1667.0 | 1994.7 | 1.197 | 84.2/84.2 |
| seq 8k, batch 1 (also its largest batch) | 1653.4 | 1975.8 | 1.195 | 84.2/84.2 |
| seq 16k, batch 1 | does not fit on base and head | | | |
| seq 32k, batch 1 | does not fit on base and head | | | |

The row's 16k and 32k points run out of memory at batch 1 on the base and on the head alike, so they are not measured.
A second run on another G4 of the same type (RTX PRO 6000 Blackwell, same base and head, 3 repeats a side) measured a
gain of 1.167, with all 7 points outside noise. The kit's `result.json` for the judged run and both runs' logs are in
[results/inkling2-mini-sft-lora-1gpu/](results/inkling2-mini-sft-lora-1gpu/).
They name the measured commit `ba5454316231fb47bd47e317719231310cfca623`, whose tree this branch's first commit holds
unchanged.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Run it in the Halo 1.3.0 image, in a checkout of the base and in one of this branch. It needs 1 GPU, and we measured on
an RTX PRO 6000. One warm launch took 1.6 minutes at most, not counting the model download or the data build. The full
comparison is `compare.py run inkling2-mini-sft-lora-1gpu --base 70cd62be9e925056afac9b8fa005bb72573079f8`, then
`compare.py report`.

## What it builds on

Nothing beyond Halo itself. The kernels use Triton, and `mul_rn` from Halo's `halo/kernels/lowp/fake_quant_triton.py`.

## Limits

Only Inkling-2-Mini's row was measured, and only on the RTX PRO 6000. Inkling 2's 4-GPU row was not run, and H100,
H200, B200 and B300 have run neither the GPU test nor the row. Peak memory does not change, so no new point fits. The
kernels engage only at the two shapes of `EXACT_SHAPES`. Under expert TP the module's forward runs, as before, and a
double backward raises.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @oceanzhang88, 2026-12-02
