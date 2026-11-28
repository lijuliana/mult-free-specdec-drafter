"""Can a per-token lookup fix the table drafter's error? (The per-token table idea, and the value
embeddings of modded-nanogpt, in their simplest form.)

After each decoder layer l of the table drafter we add a correction vector c_l[token], looked up by the
current token id: a multiplication-free add. c_l[t] is the mean, over training positions holding
token t, of the gap between the exact drafter's and the table drafter's residual stream after layer l,
with corrections already in place for layers before l (fitted layer by layer). Tokens seen fewer than
--min-count times get no correction; counts are shrunk toward zero as n / (n + --shrink).

Reported per layer, on held-out text: the relative residual error ||h_exact - h_table||^2 / ||h_exact||^2
before and after that layer's correction, and at the end the acceptance against the target for the
uncorrected and the corrected drafter.

Usage: python experiments/diag_token_corr.py --sets all 2-15 --fit-tokens 524288 --out results/diag_token_corr
"""

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from exp1_single_layer import load_tokens  # noqa: E402
from exp2_acceptance import PROJ, Swapper, collect_all, fit_layers, log, teacher_forced  # noqa: E402


class Stop(Exception):
    pass


class Corrector:
    """Holds the token ids of the current forward pass and adds c_l[token] after each decoder layer."""

    def __init__(self, model, vocab_map, n_layers, d, device):
        self.ids = None
        self.vocab_map = vocab_map  # [vocab] -> row in the correction tables (0 = no correction)
        self.corr = {}  # layer -> [U + 1, d] float32
        self.capture = None  # layer whose output to record, or None
        self.captured = None
        model.model.embed_tokens.register_forward_pre_hook(self._ids_hook)
        for l, layer in enumerate(model.model.layers):
            layer.register_forward_hook(self._make_hook(l))

    def _ids_hook(self, _m, args):
        self.ids = args[0]

    def _make_hook(self, l):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            if l in self.corr:
                h = h + self.corr[l][self.vocab_map[self.ids]].to(h.dtype)
            if self.capture == l:
                self.captured = h.detach()
                raise Stop  # later layers are not needed
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return hook


def capture_layer(model, l, ids, corrector):
    """Residual stream after decoder layer l (corrections included); the forward pass stops there."""
    corrector.capture = l
    try:
        model(ids)
    except Stop:
        pass
    finally:
        corrector.capture = None
    return corrector.captured


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafter", default="meta-llama/Llama-3.2-1B")
    ap.add_argument("--target", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--sets", nargs="+", default=["all", "2-15"], help="layers with tables: all, or a-b")
    ap.add_argument("--cal-tokens", type=int, default=200_000)
    ap.add_argument("--cal-rows", type=int, default=16_384)
    ap.add_argument("--fit-tokens", type=int, default=524_288)
    ap.add_argument("--eval-tokens", type=int, default=16_384)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--shrink", type=float, default=2.0)
    ap.add_argument("--lam", type=float, default=3.0)
    ap.add_argument("--out", default="results/diag_token_corr")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.drafter)
    exact = AutoModelForCausalLM.from_pretrained(args.drafter, dtype=torch.bfloat16).to(device).eval()
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16).to(device).eval()
    n_layers, d, vocab = len(exact.model.layers), exact.config.hidden_size, exact.config.vocab_size

    cal = load_tokens(tok, "train", args.cal_tokens, args.seq_len, args.seed)
    fit = load_tokens(tok, "train", args.fit_tokens, args.seq_len, args.seed + 3)
    ev = load_tokens(tok, "test", args.eval_tokens, args.seq_len, args.seed + 1)
    log(f"cal {cal.numel()}, fit {fit.numel()}, eval {ev.numel()} tokens")

    # correction rows only for tokens seen at least min_count times in the fit set
    counts = torch.bincount(fit.reshape(-1), minlength=vocab)
    keep = (counts >= args.min_count).nonzero().squeeze(1)
    vocab_map = torch.zeros(vocab, dtype=torch.long)
    vocab_map[keep] = torch.arange(1, len(keep) + 1)
    vocab_map = vocab_map.to(device)
    U = len(keep) + 1
    weight = torch.zeros(U, device=device)
    weight[1:] = (counts[keep] / (counts[keep] + args.shrink)).float().to(device)
    cover = counts[keep].sum().item() / fit.numel()
    ev_cover = (vocab_map[ev.reshape(-1).to(device)] > 0).float().mean().item()
    log(f"{U - 1} tokens get corrections ({U * d * 2 * n_layers / 1e9:.2f} GB at 16 bits for {n_layers} layers); "
        f"they cover {cover:.1%} of fit positions and {ev_cover:.1%} of eval positions")

    # one set of tables for every layer, fitted once from the exact drafter's inputs
    drafter = copy.deepcopy(exact)
    swapper = Swapper(drafter)
    rows = collect_all(exact, cal, args.batch, device, args.cal_rows, args.seed)
    cache = {}
    fit_layers(swapper, rows, "nearest", 8, PROJ, list(range(n_layers)), args.lam, device, cache)
    del rows

    ex_corr = Corrector(exact, vocab_map, n_layers, d, device)
    dr_corr = Corrector(drafter, vocab_map, n_layers, d, device)

    fields = ["set", "layer", "rel_err_before", "rel_err_after", "alpha_sample", "alpha_greedy", "kl", "stage"]
    res = []

    def write():
        with open(out / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fields)
            w.writeheader()
            w.writerows(res)

    @torch.no_grad()
    def rel_err(l):
        num = den = 0.0
        for s in range(0, ev.shape[0], args.batch):
            ids = ev[s : s + args.batch].to(device)
            he = capture_layer(exact, l, ids, ex_corr).float()
            hd = capture_layer(drafter, l, ids, dr_corr).float()
            num += (he - hd).pow(2).sum().item()
            den += he.pow(2).sum().item()
        return num / den

    for spec in args.sets:
        layer_ids = list(range(n_layers)) if spec == "all" else list(range(int(spec.split("-")[0]),
                                                                          int(spec.split("-")[1]) + 1))
        dr_corr.corr = {}
        swapper.apply_lut(cache, PROJ, layer_ids, device)
        t0 = time.time()
        tf = teacher_forced(target, drafter, ev, args.batch, device)
        res.append(dict(set=spec, layer="", stage="tables, no correction", **{k: tf[k] for k in ("alpha_sample", "alpha_greedy", "kl")}))
        log(f"[{spec}] no correction: alpha={tf['alpha_sample']:.3f} greedy={tf['alpha_greedy']:.3f}")
        write()
        with torch.no_grad():
            for l in range(layer_ids[0], n_layers):
                before = rel_err(l)
                s_ = torch.zeros(U, d, device=device)
                n_ = torch.zeros(U, device=device)
                for s in range(0, fit.shape[0], args.batch):
                    ids = fit[s : s + args.batch].to(device)
                    he = capture_layer(exact, l, ids, ex_corr).float()
                    hd = capture_layer(drafter, l, ids, dr_corr).float()
                    rows_ = vocab_map[ids].reshape(-1)
                    s_.index_add_(0, rows_, (he - hd).reshape(-1, d))
                    n_.index_add_(0, rows_, torch.ones_like(rows_, dtype=torch.float))
                c = s_ / n_.clamp(min=1)[:, None] * weight[:, None]
                c[0] = 0
                dr_corr.corr[l] = c
                after = rel_err(l)
                res.append(dict(set=spec, layer=l, rel_err_before=before, rel_err_after=after, stage="layer fit"))
                log(f"[{spec}] layer {l}: relative error {before:.4f} -> {after:.4f} ({time.time() - t0:.0f}s)")
                write()
        tf = teacher_forced(target, drafter, ev, args.batch, device)
        res.append(dict(set=spec, layer="", stage="tables + per-token correction", **{k: tf[k] for k in ("alpha_sample", "alpha_greedy", "kl")}))
        log(f"[{spec}] with per-token correction: alpha={tf['alpha_sample']:.3f} greedy={tf['alpha_greedy']:.3f}")
        write()
        swapper.restore(cache)
        dr_corr.corr = {}
    tf = teacher_forced(target, exact, ev, args.batch, device)
    res.append(dict(set="none", layer="", stage="exact drafter", **{k: tf[k] for k in ("alpha_sample", "alpha_greedy", "kl")}))
    log(f"exact drafter: alpha={tf['alpha_sample']:.3f}")
    write()
    (out / "meta.json").write_text(json.dumps(vars(args), indent=2))


if __name__ == "__main__":
    main()
