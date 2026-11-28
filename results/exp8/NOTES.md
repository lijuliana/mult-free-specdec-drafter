# Experiment 8 run notes

First L40S run (2026-11-22, AWS g6e.2xlarge). The instance self-terminated at its 5-hour limit before
results were copied; numbers below were recorded from the run log as it streamed.

- Learning rate 1x (exp3's rate): training made tables worse than untrained (validation KL to the exact
  drafter rose in the first 500 steps, e.g. layer 8: 0.19 -> 0.38, layers 6-9: 1.0 -> 4.2). Too high for
  tables that start near the exact drafter. Replaced by a per-method learning-rate sweep.
- Untrained tables (lut_nearest), acceptance on WikiText / target text:
  layer 8: 0.676 / 0.685; layers 7-8: 0.613 / 0.632; layers 6-9: 0.461 / 0.487.
- Layers 6-9 trained at --lr-scale 0.1: lut_joint 0.606 / 0.592 (val KL 1.00 -> 0.50);
  int2 0.700 / 0.691 (val KL to 0.149).
- Timing: timing_l40s.json / timing_l40s.log (copied before the loss).

# Final run (2026-11-23, GCP spot A100-40GB, us-central1-a)

Llama-3.2-1B drafter, Llama-3.2-3B target. Every projection of a block of middle layers replaced, the rest
16-bit. Trained arms: 2M WikiText tokens, KL to the exact drafter + block-output error, 8-bit Adam,
learning-rate scale tuned per method on validation KL over {0.004, 0.02, 0.1, 0.3}: both best at 0.1
(interior optimum). Acceptance = teacher-forced alpha against the target on 32K WikiText test tokens
(target-text numbers within 0.03). Speedup uses L40S timings (timing_l40s.json), gamma = 5.

| Block | Layers | Untrained tables | Trained tables | Points lost per layer | Drafter ms | Speedup |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 1 | 0.676 | 0.702 | 3.9 | 4.15 | 1.00x |
| 7-8 | 2 | 0.612 | 0.679 | 3.1 | 4.01 | 0.97x |
| 6-9 | 4 | 0.460 | 0.606 | 3.4 | 3.74 | 0.87x |
| 4-11 | 8 | 0.280 | 0.493 | 3.1 | 3.27 | 0.76x |

Exact drafter 0.741 (1.06x). Allowed cost to beat it: about 1 point per layer at every block size.

Layers 6-9, all arms (WikiText; bits read per weight at batch 1):
exact 0.741 (16) | int4 0.730 (4.25, 1.11x) | int2 untrained 0.446, trained 0.700 (2.5) |
tables untrained 0.460, trained 0.606, trained + target features 0.607 (1.09).

Paired differences on identical eval sequences (95% bootstrap CI), WikiText / target text:
- 2-bit trained - tables trained: +0.094 [0.091, 0.097] / +0.098 [0.094, 0.102]
- tables + features - tables: +0.001 [0.000, 0.002] / -0.000 [-0.002, 0.001]
- seed 1 - seed 0 (tables): +0.000 [-0.001, 0.001] / -0.001 [-0.002, 0.001]
- tables untrained - 2-bit untrained: +0.014 [0.010, 0.018] / +0.013 [0.006, 0.019]
