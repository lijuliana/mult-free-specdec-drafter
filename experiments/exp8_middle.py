"""Experiment 8: lookup tables in a block of middle layers, trained to reproduce the exact drafter.

Every projection of a contiguous block of drafter layers (e.g. all@6-9) is replaced, the rest of the
drafter stays exact (16-bit). Arms:

  exact             the unmodified drafter (the ceiling).
  int4              4-bit weights, round-to-nearest, groups of 128, untrained (4.25 bits read per weight).
  int2_rtn          2-bit weights, round-to-nearest, groups of 64, untrained (2.5 bits per weight).
  int2              2-bit weights trained with the same objective and budget as the tables
                    (straight-through rounding; weights, scales and zero points trained). The
                    byte-matched baseline: it still reads about 2x the bytes of a table.
  lut_nearest       tables (16 centroids per 8-number chunk, 8-bit entries), untrained (about 1.1 bits).
  lut_joint         tables, centroids and a learned row-choice term trained together.
  lut_joint_guided  lut_joint plus the target-feature term in the row choice (the proposal's claim),
                    with the fixed random fusion projection and the fan-in-scaled adapter rate.

Objective (--objective drafter, the default): KL from the exact drafter's next-token distribution to
the modified drafter's, plus --mse-weight times the block output error relative to the exact block
output (block reconstruction, as in BRECQ). The ceiling is the exact drafter, so a gain cannot come
from distilling the target into the drafter. --objective target trains against the target instead.

Evaluation: teacher-forced acceptance against the target (alpha = sum min(p, q)), greedy agreement and
KL, with 95% bootstrap intervals over sequences, and draft rounds (gamma tokens from a prefix, leading
run of agreements) with a bootstrap interval over rounds. Every arm sees the same evaluation sequences
and the same rounds, and per-sequence values are saved (perseq.json) for paired comparisons. --data-seed
fixes the data; --seed changes only training order, staleness draws and initialization.

Usage: python experiments/exp8_middle.py --configs all@8-8 all@6-9 --variants lut_nearest lut_joint
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from exp1_single_layer import load_tokens  # noqa: E402
from exp2_acceptance import Swapper, collect_all, fit_layers, log, parse_set, set_mod  # noqa: E402
from exp3_guided import Fusion, GuidedLUT, State, shift  # noqa: E402

GROUP = {4: 128, 2: 64}


class QuantLinear(nn.Module):
    """Weights rounded to `bits` bits per group of input columns, with a per-group scale and zero
    point (min/max initialization). With train=True the rounding uses a straight-through gradient
    and the weights, scales and zero points are trainable."""

    def __init__(self, lin: nn.Linear, bits: int, train: bool):
        super().__init__()
        W = lin.weight.detach().float()
        m, d = W.shape
        g = min(GROUP[bits], d)
        Wg = W.view(m, d // g, g)
        lo, hi = Wg.amin(-1, keepdim=True), Wg.amax(-1, keepdim=True)
        self.qmax = 2 ** bits - 1
        s = (hi - lo).clamp(min=1e-8) / self.qmax
        self.shape, self.bits, self.g = (m, d), bits, g
        if train:
            self.W, self.s, self.z = nn.Parameter(Wg.clone()), nn.Parameter(s), nn.Parameter(lo)
        else:
            q = ((Wg - lo) / s).round().clamp(0, self.qmax)
            self.register_buffer("Wq", (q * s + lo).view(m, d).to(lin.weight.dtype))
            self.W = None
        self.bias = lin.bias

    def weight(self):
        q = ((self.W - self.z) / self.s).clamp(0, self.qmax)
        q = q + (q.round() - q).detach()
        return (q * self.s + self.z).view(*self.shape)

    def forward(self, x):
        if self.W is None:
            return F.linear(x, self.Wq, self.bias)
        return F.linear(x.float(), self.weight(), self.bias).to(x.dtype)


def bits_read(variant, d, m):
    """Bits read per weight at batch 1, per projection of shape [m, d]."""
    if variant == "int4":
        return 4 + 32 / GROUP[4]
    if variant.startswith("int2"):
        return 2 + 32 / GROUP[2]
    if variant.startswith("lut"):
        return (d / 8) * m * 8 / (m * d) + d * 16 * 16 / (m * d)  # one 8-bit row per chunk + fp16 centroids
    return 16.0


def bootstrap(x, n=2000, seed=0):
    x = np.asarray(x, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


@torch.no_grad()
def teacher_forced(target, drafter, fusion, state, tokens, batch, device, s):
    per = dict(alpha=[], greedy=[], kl=[])
    for i in range(0, tokens.shape[0], batch):
        ids = tokens[i : i + batch].to(device)
        out = target(ids, output_hidden_states=fusion is not None)
        if fusion is not None:
            state.f_pos = shift(fusion(out.hidden_states), s)
        lp_t = F.log_softmax(out.logits[:, :-1].float(), -1)
        lp_d = F.log_softmax(drafter(ids).logits[:, :-1].float(), -1)
        p_t = lp_t.exp()
        per["alpha"] += torch.minimum(p_t, lp_d.exp()).sum(-1).mean(-1).tolist()
        per["greedy"] += (lp_t.argmax(-1) == lp_d.argmax(-1)).float().mean(-1).tolist()
        per["kl"] += (p_t * (lp_t - lp_d)).sum(-1).mean(-1).tolist()
        del lp_t, lp_d, p_t
    return per


@torch.no_grad()
def draft_rounds(target, drafter, fusion, state, tokens, gamma, n_rounds, batch, device, seed, pad_id):
    g = torch.Generator().manual_seed(seed)
    accs = []
    for r in range(0, n_rounds, batch):
        b = min(batch, n_rounds - r)
        seq_idx = torch.randint(0, tokens.shape[0], (b,), generator=g)
        plen = int(torch.randint(32, tokens.shape[1] - gamma, (1,), generator=g))
        prefix = tokens[seq_idx, :plen].to(device)
        if fusion is not None:
            f = fusion(target(prefix, output_hidden_states=True).hidden_states)
            held = f[:, plen - 2 : plen - 1].expand(-1, gamma + 1, -1)
            state.f_pos = torch.cat([shift(f, 1)[:, :plen], held], 1)
        out = drafter.generate(prefix, max_new_tokens=gamma, min_new_tokens=gamma, do_sample=False,
                               pad_token_id=pad_id, attention_mask=torch.ones_like(prefix))
        t_tok = target(out[:, : plen + gamma]).logits[:, plen - 1 : plen + gamma - 1].argmax(-1)
        accs += (t_tok == out[:, plen : plen + gamma]).long().cumprod(-1).sum(-1).tolist()
    return accs


class Capture:
    """Records the output of one decoder layer."""

    def __init__(self, model, layer):
        self.h = None
        model.model.layers[layer].register_forward_hook(self._hook)

    def _hook(self, _m, _a, out):
        self.h = out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def val_kl(drafter, exact, val, device):
    """KL from the exact drafter to the modified one on held-out validation text."""
    tot = 0.0
    for i in range(val.shape[0]):
        ids = val[i : i + 1].to(device)
        lp_e = F.log_softmax(exact(ids).logits.float(), -1)
        lp_d = F.log_softmax(drafter(ids).logits.float(), -1)
        tot += (lp_e.exp() * (lp_e - lp_d)).sum(-1).mean().item()
    return tot / val.shape[0]


def param_groups(mods, args):
    """Every rate below is multiplied by --lr-scale, tuned per method on validation KL."""
    groups = []
    for m in mods:
        for name, p in m.named_parameters():
            if name.startswith("adapter"):
                # Adam moves each weight by about lr, so a unit summing fan_in inputs moves by about
                # lr * fan_in: scale the adapter down to U's fan-in
                groups.append({"params": [p], "lr": args.ctx_lr * m.U.shape[1] / m.adapter.in_features})
            elif name == "U":
                groups.append({"params": [p], "lr": args.ctx_lr})
            elif name in ("Wx", "bx"):
                groups.append({"params": [p], "lr": args.lr})
            else:  # tables, centroids, quantized weights, scales, zero points: relative to their spread
                groups.append({"params": [p], "lr": args.table_lr * p.detach().std().item()})
    for g in groups:
        g["lr"] *= args.lr_scale
    return groups


def train(drafter, exact, target, fusion, state, mods, cap_d, cap_e, tokens, val, args, device, use_ctx):
    groups = param_groups(mods, args)
    params = [p for g in groups for p in g["params"]]
    if args.adam8bit:
        import bitsandbytes as bnb
        opt = bnb.optim.Adam8bit(groups, betas=(0.9, 0.99))
    else:
        opt = torch.optim.Adam(groups, betas=(0.9, 0.99), foreach=False)
    base_lrs = [g["lr"] for g in opt.param_groups]
    torch.backends.cuda.matmul.allow_tf32 = True  # training only; evaluation stays exact
    gen = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(tokens.shape[0], generator=gen)
    n_steps = math.ceil(tokens.shape[0] / args.train_batch)
    t0, curve = time.time(), []
    for step in range(n_steps):
        ids = tokens[order[step * args.train_batch : (step + 1) * args.train_batch]].to(device)
        for gr, blr in zip(opt.param_groups, base_lrs):
            gr["lr"] = blr * min(1.0, (step + 1) / 50) * 0.5 * (1 + math.cos(math.pi * step / max(1, n_steps - 1)))
        s = int(torch.randint(1, 6, (1,), generator=gen))
        with torch.no_grad():
            lp_ref = F.log_softmax(exact(ids).logits[:, :-1].float(), -1)
            h_e = cap_e.h.float()
            if args.objective == "target" or use_ctx:
                out = target(ids, output_hidden_states=use_ctx)
                if args.objective == "target":
                    lp_ref = F.log_softmax(out.logits[:, :-1].float(), -1)
                if use_ctx:
                    state.f_pos = shift(fusion(out.hidden_states), s)
        lp_d = F.log_softmax(drafter(ids).logits[:, :-1].float(), -1)
        kl = (lp_ref.exp() * (lp_ref - lp_d)).sum(-1).mean()
        mse = (cap_d.h.float() - h_e).pow(2).sum() / h_e.pow(2).sum()
        loss = kl + args.mse_weight * mse
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % args.log_every == 0 or step == n_steps - 1:
            v = val_kl(drafter, exact, val, device) if not use_ctx else float("nan")
            curve.append((step, kl.item(), mse.item(), v))
            log(f"  step {step}/{n_steps} KL {kl.item():.4f} block err {mse.item():.4f} "
                f"val KL to exact drafter {v:.4f} ({time.time() - t0:.0f}s)")
    torch.backends.cuda.matmul.allow_tf32 = False
    return curve, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--target", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--configs", nargs="+", default=["all@6-9"], help="projection set @ layer range")
    ap.add_argument("--variants", nargs="+", default=["exact", "int4", "int2_rtn", "int2", "lut_nearest", "lut_joint"])
    ap.add_argument("--objective", choices=["drafter", "target"], default="drafter")
    ap.add_argument("--mse-weight", type=float, default=1.0)
    ap.add_argument("--cal-tokens", type=int, default=200_000)
    ap.add_argument("--cal-rows", type=int, default=16_384)
    ap.add_argument("--train-tokens", type=int, default=2_000_000)
    ap.add_argument("--train-batch", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3, help="learned row-choice term")
    ap.add_argument("--table-lr", type=float, default=0.02, help="tables, centroids, quantized weights: x their std")
    ap.add_argument("--ctx-lr", type=float, default=1e-4)
    ap.add_argument("--lr-scale", type=float, default=1.0, help="multiplies every learning rate")
    ap.add_argument("--val-seqs", type=int, default=16, help="validation sequences for tuning (never the eval sets)")
    ap.add_argument("--d-feat", type=int, default=1024)
    ap.add_argument("--adam8bit", action="store_true")
    ap.add_argument("--eval-file", action="append", default=[], help="extra eval set, name=path")
    ap.add_argument("--eval-tokens", type=int, default=32_768)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--gamma", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=512)
    ap.add_argument("--round-batch", type=int, default=16)
    ap.add_argument("--lam", type=float, default=3.0)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--out", default="results/exp8")
    ap.add_argument("--seed", type=int, default=0, help="training order, staleness draws, initialization")
    ap.add_argument("--data-seed", type=int, default=0, help="calibration, training and evaluation data")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.drafter)
    drafter = AutoModelForCausalLM.from_pretrained(args.drafter, dtype=torch.bfloat16).to(device).eval()
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16).to(device).eval()
    for p in list(drafter.parameters()) + list(target.parameters()):
        p.requires_grad_(False)
    exact = copy.deepcopy(drafter)
    pad_id = tok.eos_token_id
    n_layers = len(drafter.model.layers)
    n_t = target.config.num_hidden_layers
    feat_layers = [round(1 + j * (n_t - 3 - 1) / 4) + 1 for j in range(5)]

    state = State()

    def pre_hook(_mod, a, kw):
        pos = kw.get("position_ids")
        if pos is not None:
            state.pos = pos[0]
        else:
            ids = kw.get("input_ids", a[0] if a else None)
            S = ids.shape[1] if ids is not None else kw["inputs_embeds"].shape[1]
            pkv = kw.get("past_key_values")
            past = pkv.get_seq_length() if pkv is not None else 0
            state.pos = torch.arange(past, past + S, device=device)
    drafter.model.register_forward_pre_hook(pre_hook, with_kwargs=True)

    ds = args.data_seed
    trn = load_tokens(tok, "train", args.train_tokens, args.seq_len, ds + 2)
    evs = {"wikitext": load_tokens(tok, "test", args.eval_tokens, args.seq_len, ds + 1)}
    for spec in args.eval_file:
        name, path = spec.split("=", 1)
        evs[name] = torch.load(path).long()[: args.eval_tokens // args.seq_len, : args.seq_len]
    val = load_tokens(tok, "validation", args.val_seqs * args.seq_len, args.seq_len, ds + 3)
    swapper = Swapper(drafter)
    need_tables = any(v.startswith("lut") for v in args.variants)
    cal_rows = None
    if need_tables:
        cal = load_tokens(tok, "train", args.cal_tokens, args.seq_len, ds)
        cal_rows = collect_all(drafter, cal, args.batch, device, args.cal_rows, ds)
        del cal
    log(f"train {trn.numel()} tokens; eval " + ", ".join(f"{k} {v.numel()}" for k, v in evs.items()))

    fields = ["config", "variant", "seed", "lr_scale", "objective", "eval_set", "staleness", "alpha", "alpha_lo", "alpha_hi",
              "greedy", "kl", "accepted_per_round", "acc_lo", "acc_hi", "alpha_hat", "bits_read", "train_seconds",
              "n_params"]
    csv_path = out_dir / "results.csv"
    if not csv_path.exists():
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fields).writeheader()
    perseq_path = out_dir / "perseq.json"
    perseq = json.loads(perseq_path.read_text()) if perseq_path.exists() else {}
    meta = dict(vars(args), feat_layers=feat_layers, curves={})
    cache = {}

    for cfg_s in args.configs:
        names, layer_ids = parse_set(cfg_s, n_layers)
        keys = [(l, n) for l in layer_ids for n in names]
        if need_tables:
            fit_layers(swapper, cal_rows, "nearest", 8, names, layer_ids, args.lam, device, cache)
        cap_d, cap_e = Capture(drafter, max(layer_ids)), Capture(exact, max(layer_ids))
        log(f"== {cfg_s}: {len(keys)} projections")

        def evaluate(variant, fusion, use_ctx, secs, n_params):
            shapes = [swapper.originals[k].weight.shape for k in keys]
            nw = sum(m * d for m, d in shapes)
            bits = sum(bits_read(variant, d, m) * m * d for m, d in shapes) / nw if variant != "exact" else 16.0
            for set_name, ev_t in evs.items():
                for s in ([1, 3] if use_ctx else [1]):
                    tf = teacher_forced(target, drafter, fusion, state, ev_t, args.batch, device, s)
                    a, a_lo, a_hi = bootstrap(tf["alpha"])
                    row = dict(config=cfg_s, variant=variant, seed=args.seed, lr_scale=args.lr_scale, objective=args.objective,
                               eval_set=set_name, staleness=s if use_ctx else "", alpha=a, alpha_lo=a_lo, alpha_hi=a_hi,
                               greedy=float(np.mean(tf["greedy"])), kl=float(np.mean(tf["kl"])), bits_read=bits,
                               train_seconds=round(secs), n_params=n_params)
                    key = f"{cfg_s}/{variant}/seed{args.seed}/lr{args.lr_scale:g}/{args.objective}/{set_name}/s{s}"
                    perseq[key] = {"alpha": tf["alpha"]}
                    if s == 1:
                        accs = draft_rounds(target, drafter, fusion, state, ev_t, args.gamma, args.rounds,
                                            args.round_batch, device, ds, pad_id)
                        m_, lo_, hi_ = bootstrap(accs)
                        n_rej = sum(1 for x in accs if x < args.gamma)
                        row.update(accepted_per_round=m_, acc_lo=lo_, acc_hi=hi_,
                                   alpha_hat=sum(accs) / max(1, sum(accs) + n_rej))
                        perseq[key]["rounds"] = accs
                    with open(csv_path, "a", newline="") as f:
                        csv.DictWriter(f, fields).writerow(row)
                    perseq_path.write_text(json.dumps(perseq))
                    tail = (f" tok/round {row['accepted_per_round']:.2f} [{row['acc_lo']:.2f}, {row['acc_hi']:.2f}]"
                            if s == 1 else "")
                    log(f"  {variant:16s} {set_name:9s} s={s}: alpha {a:.3f} [{a_lo:.3f}, {a_hi:.3f}] "
                        f"greedy {row['greedy']:.3f} KL {row['kl']:.3f}{tail} ({bits:.2f} bits/weight)")

        for variant in args.variants:
            if variant == "exact":
                evaluate("exact", None, False, 0.0, 0)
                continue
            fusion, use_ctx, trainable = None, False, False
            mods = []
            for (l, n) in keys:
                lin = swapper.originals[(l, n)]
                if variant in ("int4", "int2_rtn", "int2"):
                    trainable = variant == "int2"
                    m = QuantLinear(lin, 4 if variant == "int4" else 2, train=trainable).to(device)
                elif variant == "lut_nearest":
                    m = GuidedLUT(cache[(l, n)].to(device), lin, state, "nearest", False, False, args.d_feat).to(device)
                elif variant in ("lut_joint", "lut_joint_guided"):
                    trainable, use_ctx = True, variant == "lut_joint_guided"
                    m = GuidedLUT(cache[(l, n)].to(device), lin, state, "nearest", True, use_ctx, args.d_feat,
                                  train_tables=True).to(device)
                else:
                    raise ValueError(variant)
                set_mod(drafter, l, n, m)
                mods.append(m)
            swapper.active = list(keys)
            if use_ctx:
                fusion = Fusion(feat_layers, target.config.hidden_size, args.d_feat).to(device)
                for p in fusion.parameters():
                    p.requires_grad_(False)  # fixed random projection
            n_params = sum(p.numel() for m in mods for p in m.parameters() if p.requires_grad)
            with torch.no_grad():  # sets each table layer's score scale
                if fusion is not None:
                    state.f_pos = shift(fusion(target(val[:1].to(device), output_hidden_states=True).hidden_states), 1)
                drafter(val[:1].to(device))
            secs = 0.0
            if trainable:
                log(f"  {variant}: training {n_params / 1e6:.1f}M parameters ({args.objective} objective)")
                curve, secs = train(drafter, exact, target, fusion, state, mods, cap_d, cap_e, trn, val, args,
                                    device, use_ctx)
                meta["curves"][f"{cfg_s}/{variant}/seed{args.seed}/lr{args.lr_scale:g}"] = curve
            evaluate(variant, fusion, use_ctx, secs, n_params)
            swapper.restore()
            del mods, fusion
            state.f_pos = None
            torch.cuda.empty_cache()
            (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log("done")


if __name__ == "__main__":
    main()
