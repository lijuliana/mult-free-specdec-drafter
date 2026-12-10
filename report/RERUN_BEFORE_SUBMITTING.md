# One timing rerun that decides the headline (for Bowen)

The report's end-to-end numbers come from `results/ext/target8b/e2e/*.jsonl`. Two things in those files weaken the "GLUT is 1.16× faster than the dense drafter" claim. Both can be settled by one more `fe2e_sweep` job.

## 1. The first configuration timed in each process is 10–20% slower

`e2e3.py` warms up with 16 tokens, then times its `--gamma` values in order. In every job, the first γ is slower in both draft time and verify time than the later ones:

| Process | First γ | Draft step, first vs later | Verify, first vs later |
|---|---|---|---|
| dense (`exact`), γ 3 then 4 | 3 | 11.5–12.6 vs 10.4–11.0 ms | 124–134 ms (4 positions) vs 112–119 ms (5 positions) |
| L2 K32, γ 2, 3, 4 | 2 | 7.7 vs 6.7 ms | 129 vs 107 ms |
| L2 K64, γ 2, 3, 4 | 2 | 8.4 vs 7.0 ms | 128 vs 103 ms |

A draft step should not depend on γ, and verifying 4 positions should not cost more than verifying 5. So:

- The dense drafter was never timed at γ=3 in steady state. With steady-state values, (3 × 10.7 + 104) / 2.123 = 64 ms per token, against 61.7 for L2 K32. The same arithmetic gives 70.2 at γ=4, and 70.4 was measured.
- The target alone is a single configuration in a fresh process, so its 95–108 ms may also be high. That would lower every "× over the target alone".

## 2. The dense baseline is the released 0.6B, and GLUT is built from the fine-tuned one

`exact` is the released Qwen3-0.6B (α 0.558). The lookup drafters are converted from `joint/d_j0` (α 0.628). `dense:joint/d_j0/ckpt.pt` was timed only in the old decoder (`e2e3_t16.jsonl`, 2.426 tokens per round at γ=4). With current step times that is about 65 ms at γ=4 and about 59 ms at γ=3.

## What to run

1. In `e2e3.py`, time every configuration twice in the same process and keep the second pass (or warm up with all 16 prompts, untimed, before timing). Do the same for `--drafter none`.
2. Add to `fe2e_sweep.sbatch`:
   - `--drafter exact --gamma 2 3 4 5`
   - `--drafter dense:joint/d_j0/ckpt.pt --gamma 2 3 4 5`, once with `--head bf16` and once with `--head pq:runs/vocab/head_exact_L2.pt`
3. `ROUNDS=6` or more, for `TAG=q8_l2k32` and `TAG=q8_l2k64`.

Then update the macros at the top of `report/main.tex` (`\msGlut`, `\msDense`, `\msTarget`, ...), Table II, the lists in `report/figs/make_figs.py`, and the Limitations paragraph.
