# GLUT: Guided Lookup-Table Drafters for Speculative Decoding

Bowen Yang, Juliana Li, Adam Zhou, Eric Xu · Harvard CS 2420 final project, Fall 2026

**[Paper (PDF)](report/main.pdf)** · **[Code](glut/)** · [Team repo](https://github.com/bluffish/GLUT)

Can a speculative-decoding drafter work if every one of its projection matrices is replaced by table
lookups? Yes, on a CPU. We converted all 196 projections of a Qwen3-0.6B drafter into product-quantization
lookup tables. A draft step now reads 0.27× the bytes of the 16-bit weights and multiplies by no weights
in its projections. With Qwen3-8B as the target, decoding takes 61.7 ms per token on 16 CPU threads.
That is 1.6× faster than the target alone (99.4 ms) and 1.2× faster than with the released 16-bit drafter
(71.6 ms) in the same run.

<img src="figures/glut_speedup.png" width="520" alt="End-to-end speedup over Qwen3-8B alone: the GLUT drafter reaches 1.61x, the 16-bit drafter 1.39x, and a 2-bit GPTQ drafter an estimated 0.96x">

## Why

Much work on speculative decoding speeds it up by making drafters agree more with the target
([DistillSpec](https://arxiv.org/abs/2310.08461), [EAGLE](https://arxiv.org/abs/2401.15077)). Yet a
drafter's usefulness depends heavily on its latency, and its accuracy as a language model predicts that
usefulness poorly ([Yan et al., 2025](https://arxiv.org/abs/2402.01528)). At batch size 1, and especially
on a CPU, a draft step streams every weight from memory, so its latency is set by the bytes it reads.
Ideally, we would like a drafter that reads a small fraction of its weight bytes and still proposes tokens
the target accepts.

The obvious way to cut those bytes is to quantize the drafter's weights. At 2 bits, however, a Qwen3-0.6B
drafter quantized with GPTQ keeps an acceptance rate of 0.066 against Qwen3-1.7B, compared to 0.650 at
16 bits. Low-bit weights must also be dequantized before every multiply, and in our CPU kernels 4-bit and
2-bit projections were at most 6% faster than 16-bit ones.

We instead turn to lookup-table networks (MADDNESS, LUT-NN), which replace a matrix product with a few
table reads indexed by the input. Their error compounds as more layers are converted, so earlier work
converted only some layers and still lost task accuracy. A drafter is a natural place to absorb this
error: the target verifies every token, so a less accurate drafter only slows decoding and never changes
its output.

## What we did

1. **Lookup projections.** Each projection's input is split into chunks of L values. Each chunk is matched
   to the nearest of K stored prototypes, and that code selects one row of an int8 table, which stores the
   weight matrix applied to that prototype. The selected rows are summed. A token reads 1/(2L) of the
   16-bit bytes plus the prototypes, for any K, so L sets the bytes read and K the precision.
2. **Layer-by-layer, error-cancelling calibration.** An obvious idea is to fit each table to its own layer,
   on the dense model's inputs and outputs. This gives an acceptance rate of only 0.074 (Qwen3-1.7B target,
   L=4, K=16), because at run time every layer receives inputs already distorted by the tables before it.
   We therefore convert the model one layer at a time, running the dense and the partly converted model
   side by side. Each table is fit on the converted model's own inputs to the dense model's outputs, so it
   learns to undo part of the upstream error. This raises acceptance to 0.318 on 60 calibration sequences
   and 0.450 on 572.
3. **Guidance by the target.** Calibration matches the dense model, while the quantity we care about is
   acceptance, which equals 1 − TV(target, drafter). We fine-tune the drafter toward the target with LoRA
   before conversion, then train the tables of the last 14 layers on the total-variation loss with a
   straight-through gradient.
4. **Lookups end to end.** Once the projections are cheap, the rest of the step dominates. A lookup
   output head scores the vocabulary with 4-bit codes and rescores the top 1,024 exactly (4.4 → 1.0 ms
   per step). Table scales are powers of two, so rows are added as integers. Both models run in one fused
   C decoder with batched verification.

## Results

Qwen3-8B target, Sapphire Rapids CPU, 16 threads, 16 prompts × 64 new tokens, mean of three repeats.
Speedup is against the target alone in the same run.

| Drafter | Bytes read (vs 16-bit) | Acceptance α | Draft step (ms) | ms per token | Speedup |
| --- | --- | --- | --- | --- | --- |
| None (Qwen3-8B alone) | | | | 99.4 | 1.00× |
| Released 16-bit Qwen3-0.6B | 1.00 | 0.558 | 10.8 | 71.6 | 1.39× |
| GLUT, L=4, K=16 | 0.14 | 0.403 | 5.2 | 76.4 | 1.34× |
| GLUT, L=2, K=16 | 0.26 | 0.501 | 6.7 | 70.2 | 1.53× |
| GLUT, L=2, K=64 | 0.29 | 0.556 | 7.0 | 63.5 | 1.51× |
| **GLUT, L=2, K=32** | **0.27** | **0.538** | **6.7** | **61.7** | **1.61×** |

- **GLUT is the fastest drafter we measured.** The gain comes from the draft step, which drops from 10.8
  to 6.7 ms. Tokens accepted per draft-and-verify cycle are nearly equal (2.07 against 2.12).
- **At the bytes of 2-bit weights, GLUT keeps 4.8× the acceptance of 2-bit GPTQ.** With the same 60
  calibration sequences, GLUT keeps 0.318 against 0.066 (Qwen3-1.7B target). With more data and trained
  tables it keeps 0.502 (7.6×).
- **More prototypes recover the dense drafter's acceptance.** At L=2, acceptance rises from 0.501 (K=16)
  to 0.538 (K=32) and 0.556 (K=64), level with the 16-bit drafter's 0.558.
- **Fewer bytes only made the drafter faster with lookups.** The drafter's 196 projections take 15.4 ms
  with 16-bit weights and 15.0 ms with 2-bit weights (7× fewer bytes). With the same bytes as 2-bit,
  GLUT's lookups take 6.1 ms (8 threads, our kernels).

## Limits

- **The 1.2× over the 16-bit drafter needs a rerun.** The first configuration timed in each process runs
  10–25% slow, and the 16-bit drafter at γ=3 was always timed first. Its steady-state step times give
  about 64 ms per token. GLUT is also built from a fine-tuned drafter (α 0.628) and was compared with the
  released one; we estimate a fine-tuned 16-bit drafter at 59–65 ms. The rerun plan is in
  [report/RERUN_BEFORE_SUBMITTING.md](report/RERUN_BEFORE_SUBMITTING.md).
- **Storage.** The L=2, K=32 tables take 8× the memory of the 16-bit weights (about 7 GB). GLUT trades
  memory capacity for bandwidth.
- **Scope.** One model family, one dataset (WikiText-103), CPU, batch size 1. 4-bit drafters and optimized
  low-bit kernels such as T-MAC were not timed.

## Early experiments (Llama, GPU)

Before GLUT, this repo tested the idea on a Llama-3.2-1B drafter and a Llama-3.2-3B target on one A10G
GPU, with tables (16 centroids per chunk of 8 inputs) and a row choice informed by the target's features.
These runs shaped the final design:

- **Tables in every projection collapsed the drafter.** Acceptance fell to 0.03 untrained and 0.30 after
  training, against 0.74 for the exact drafter. Layers 0 and 1 were the most damaging to convert.
  GLUT's error-cancelling calibration is what made full conversion work.
- **On a GPU, a 4-bit drafter was nearly as fast as tables.** A fused Triton table kernel was 5.8×
  faster than 16-bit, but a whole table drafter step was only 2% faster than a 4-bit one, because
  attention, launch overhead and the output head dominate. This pointed the final project to CPUs and a
  lookup output head.
- **Choosing table rows with the target's features did not help.** With stable training it tied a row
  choice trained without them, so the final project guides the drafter through fine-tuning and
  acceptance training instead.

Full results are in [experiments/README.md](experiments/README.md); the original proposal is in
[PROPOSAL.md](PROPOSAL.md) ([short version](PROPOSAL_SHORT.md)).

## Layout

```
report/        final report: main.tex, supplement.tex, refs.bib, figures, main.pdf
glut/          GLUT code: conversion, table training, output head, C decoder, cluster jobs, results
               (commands in glut/README.md; run them from inside glut/)
experiments/   early Llama experiments: table layers, acceptance, row choice, Triton kernel
results/       CSVs, logs and plots for the early experiments
figures/       schematic and README figure
PROPOSAL*.md   project proposal
```

To build the paper: `cd report && latexmk -pdf main.tex`.
