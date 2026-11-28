"""An n-gram drafter: lookup tables indexed by the last 1 to 3 tokens, with no neural network.

For each context length k in {3, 2, 1}, a table maps a hash of the last k tokens to the token that most
often followed that context in a corpus. A draft uses the longest context found, falling back to the
most frequent token overall. With --online the drafter first looks for the same context earlier in the
current document (as in prompt-lookup decoding) and uses the token that followed it there, which lets
acceptance improve as the session grows. Drafting costs a few hash lookups per token, so its cost
relative to the target is close to zero.

Measured against the target exactly as in experiment 2:
  * teacher-forced: the drafter proposes one token at each position of the evaluation text;
    alpha_sample = p_target(proposal) (the acceptance probability of a one-hot draft) and alpha_greedy =
    P(proposal == target argmax).
  * draft rounds: from a prefix the drafter proposes gamma tokens, appending its own proposals, and the
    target accepts the leading run that matches its greedy choices.

Usage: python experiments/ngram_drafter.py --corpus-tokens 100000000 --gen-train data/gen3b/train.pt \\
           --eval-file gen=data/gen3b/eval.pt --out results/ngram
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from exp1_single_layer import load_tokens  # noqa: E402

MULT = np.uint64(0x9E3779B97F4A7C15)


def ctx_hash(cols, k):
    """cols: list of k uint64 arrays (oldest first) -> uint64 hash with the order folded in."""
    h = np.full_like(cols[0], np.uint64(k))
    for c in cols:
        h = (h * MULT) ^ (c + np.uint64(0x632BE59BD9B4E019))
    return h


def corpus_tokens(tok, n_tokens):
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
    ids, n, batch = [], 0, []
    for row in ds:
        if row["text"].strip():
            batch.append(row["text"])
        if len(batch) == 2000:
            for t in tok(batch, add_special_tokens=False)["input_ids"]:
                ids.append(np.asarray(t + [tok.eos_token_id], dtype=np.uint32))
                n += len(t) + 1
            batch = []
            if n >= n_tokens:
                break
    return np.concatenate(ids)[:n_tokens]


class NGram:
    def __init__(self, corpus: np.ndarray, max_k=3):
        self.max_k = max_k
        c = corpus.astype(np.uint64)
        self.tables = {}
        for k in range(1, max_k + 1):
            keys = ctx_hash([c[j : len(c) - k + j] for j in range(k)], k)
            nxt = c[k:]
            order = np.lexsort((nxt, keys))
            keys, nxt = keys[order], nxt[order]
            # count each (context, next) pair, then keep the most frequent next token per context
            new_pair = np.ones(len(keys), bool)
            new_pair[1:] = (keys[1:] != keys[:-1]) | (nxt[1:] != nxt[:-1])
            starts = np.flatnonzero(new_pair)
            counts = np.diff(np.append(starts, len(keys)))
            pk, pn = keys[starts], nxt[starts]
            order = np.lexsort((-counts, pk))  # per context, the largest count first
            pk, pn, pc = pk[order], pn[order], counts[order]
            first = np.ones(len(pk), bool)
            first[1:] = pk[1:] != pk[:-1]
            self.tables[k] = (pk[first], pn[first].astype(np.int64), pc[first])
            print(f"  {k}-token contexts: {first.sum()} distinct", flush=True)
        vals, cnt = np.unique(corpus, return_counts=True)
        self.unigram = int(vals[cnt.argmax()])

    def lookup(self, ctx):
        for k in range(min(self.max_k, len(ctx)), 0, -1):
            h = ctx_hash([np.array([t], dtype=np.uint64) for t in ctx[-k:]], k)[0]
            keys, nxt, _ = self.tables[k]
            i = np.searchsorted(keys, h)
            if i < len(keys) and keys[i] == h:
                return int(nxt[i])
        return self.unigram


class Local:
    """Document-local continuation index: last k tokens -> the token that followed them most recently."""

    def __init__(self, max_k=3):
        self.max_k, self.d = max_k, {}

    def add(self, seq, upto):
        """Index the continuation seq[upto] of every context ending at upto - 1."""
        for k in range(1, self.max_k + 1):
            if upto - k >= 0:
                self.d[(k, tuple(seq[upto - k : upto]))] = seq[upto]

    def lookup(self, ctx):
        for k in range(min(self.max_k, len(ctx)), 0, -1):
            v = self.d.get((k, tuple(ctx[-k:])))
            if v is not None:
                return v
        return None


def propose(ng, local, ctx):
    if local is not None:
        v = local.lookup(ctx)
        if v is not None:
            return v
    return ng.lookup(ctx)


@torch.no_grad()
def teacher_forced(target, ng, tokens, online, device, batch=4):
    tot = dict(alpha=0.0, greedy=0.0, n=0)
    t_draft = 0.0
    for i in range(0, tokens.shape[0], batch):
        ids = tokens[i : i + batch]
        p = F.softmax(target(ids.to(device)).logits[:, :-1].float(), -1)
        for b in range(ids.shape[0]):
            seq = ids[b].tolist()
            local = Local() if online else None
            props = []
            t0 = time.perf_counter()
            for t in range(1, len(seq)):
                props.append(propose(ng, local, seq[:t]))
                if local is not None:
                    local.add(seq, t)
            t_draft += time.perf_counter() - t0
            pr = torch.tensor(props, device=device)
            pb = p[b]
            tot["alpha"] += pb.gather(1, pr[:, None]).sum().item()
            tot["greedy"] += (pb.argmax(-1) == pr).sum().item()
            tot["n"] += len(props)
    n = tot["n"]
    return dict(alpha_sample=tot["alpha"] / n, alpha_greedy=tot["greedy"] / n, draft_us_per_token=1e6 * t_draft / n)


@torch.no_grad()
def draft_rounds(target, ng, tokens, gamma, n_rounds, batch, device, seed, online):
    g = torch.Generator().manual_seed(seed)
    accepted = rejected = rounds = 0
    for r in range(0, n_rounds, batch):
        b = min(batch, n_rounds - r)
        seq_idx = torch.randint(0, tokens.shape[0], (b,), generator=g)
        plen = int(torch.randint(32, tokens.shape[1] - gamma, (1,), generator=g))
        drafts = []
        for s in seq_idx.tolist():
            prefix = tokens[s, :plen].tolist()
            local = None
            if online:
                local = Local()
                for t in range(1, plen):
                    local.add(prefix, t)
            ctx = list(prefix)
            for _ in range(gamma):
                ctx.append(propose(ng, local, ctx))
            drafts.append(ctx)
        out = torch.tensor(drafts, device=device)
        t_tok = target(out).logits[:, plen - 1 : plen + gamma - 1].argmax(-1)
        acc = (t_tok == out[:, plen:]).long().cumprod(-1).sum(-1)
        accepted += acc.sum().item()
        rejected += (acc < gamma).sum().item()
        rounds += b
    return dict(accepted_per_round=accepted / rounds, alpha_hat=accepted / max(1, accepted + rejected))


def speedup(a, c, gamma=5):
    return (1 - a ** (gamma + 1)) / ((1 - a) * (gamma * c + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--corpus-tokens", type=int, default=100_000_000, help="WikiText-103 train tokens for the tables")
    ap.add_argument("--gen-train", default="", help="target-generated token tensor (.pt) added to the corpus")
    ap.add_argument("--eval-file", action="append", default=[], help="extra eval set, name=path")
    ap.add_argument("--eval-tokens", type=int, default=16_384)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--gamma", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=512)
    ap.add_argument("--round-batch", type=int, default=16)
    ap.add_argument("--target-ms", type=float, default=16.15, help="target ms per token, for the cost ratio c")
    ap.add_argument("--out", default="results/ngram")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.target)

    t0 = time.time()
    parts = {"wikitext": corpus_tokens(tok, args.corpus_tokens)}
    if args.gen_train:
        parts["gen"] = torch.load(args.gen_train).numpy().astype(np.uint32).reshape(-1)
    print(f"corpus: " + ", ".join(f"{k} {len(v)}" for k, v in parts.items()) + f" tokens ({time.time() - t0:.0f}s)",
          flush=True)
    corpora = {"wikitext": parts["wikitext"]}
    if "gen" in parts:
        corpora["wikitext+gen"] = np.concatenate([parts["wikitext"], parts["gen"]])

    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=getattr(torch, args.dtype)).to(device).eval()
    evs = {"wikitext": load_tokens(tok, "test", args.eval_tokens, args.seq_len, args.seed + 1)}
    for spec in args.eval_file:
        name, path = spec.split("=", 1)
        evs[name] = torch.load(path).long()[: args.eval_tokens // args.seq_len, : args.seq_len]

    fields = ["corpus", "online", "eval_set", "alpha_sample", "alpha_greedy", "accepted_per_round", "alpha_hat",
              "draft_us_per_token", "c", "speedup_from_alpha_hat", "tokens_per_round"]
    rows = []
    for cname, corpus in corpora.items():
        t0 = time.time()
        print(f"== tables from {cname} ({len(corpus)} tokens)", flush=True)
        ng = NGram(corpus)
        print(f"  built in {time.time() - t0:.0f}s", flush=True)
        for online in (False, True):
            for ename, ev in evs.items():
                tf = teacher_forced(target, ng, ev, online, device)
                dr = draft_rounds(target, ng, ev, args.gamma, args.rounds, args.round_batch, device, args.seed, online)
                c = tf["draft_us_per_token"] / 1000 / args.target_ms
                row = dict(corpus=cname, online=online, eval_set=ename, **tf, **dr, c=c,
                           speedup_from_alpha_hat=speedup(dr["alpha_hat"], c),
                           tokens_per_round=dr["accepted_per_round"] + 1)
                rows.append(row)
                print(f"  online={online!s:5s} {ename:9s} alpha={tf['alpha_sample']:.3f} greedy={tf['alpha_greedy']:.3f} "
                      f"tok/round={dr['accepted_per_round']:.2f} alpha_hat={dr['alpha_hat']:.3f} "
                      f"draft {tf['draft_us_per_token']:.0f} us/token speedup {row['speedup_from_alpha_hat']:.2f}x",
                      flush=True)
                with open(out / "results.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, fields)
                    w.writeheader()
                    w.writerows(rows)
        del ng
    (out / "meta.json").write_text(json.dumps(vars(args), indent=2))


if __name__ == "__main__":
    main()
