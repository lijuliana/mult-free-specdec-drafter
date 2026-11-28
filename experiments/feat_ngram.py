"""Feature-keyed lookup drafter: an n-gram table whose key also holds a coarse code of the target's
hidden state, with Matryoshka-nested backoff and multi-candidate (tree) verification.

When the target has verified up to token x_t it has computed a hidden state h_t and sampled x_{t+1}.
The drafter must propose x_{t+2} from (h_t, x_{t+1}); the hidden state is always at least one token
behind the last known token (staleness d = 1), and d grows by one for every further drafted token.

Key: a 16-number projection of h_t trained with the Matryoshka loss (every prefix of the 16 numbers is
itself trained to predict the next token), cut into blocks of 2, 2, 4, 8 numbers, each snapped to one of
16 centroids. Level L of the code is the first L nibbles, so level 1 is the coarsest key and level 4 the
finest. Table rows are (level, code, last 1 or 2 tokens) -> the three most frequent next tokens. A
proposal tries the most specific key first and backs off through coarser codes to the plain n-gram
(3, 2, 1 tokens), then to the most frequent token overall.

Measured exactly as the other drafters: teacher-forced alpha = p_target(proposal) and greedy agreement
for several staleness values, plus draft rounds (gamma tokens from a prefix, the leading run of
agreements counted). With --topk 3 the drafter branches three ways at the first token and the three
chains are verified together (a batch of 3, equivalent to a tree mask); the best chain counts.

Usage: python experiments/feat_ngram.py --corpus-tokens 50000000 --eval-file gen=data/gen3b/eval.pt \\
           --out results/feat_ngram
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
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
import lut  # noqa: E402
from exp1_single_layer import load_tokens  # noqa: E402
from ngram_drafter import corpus_tokens, ctx_hash  # noqa: E402

BLOCKS = [(0, 2), (2, 4), (4, 8), (8, 16)]  # nibble b comes from projected dims BLOCKS[b]
PREFIXES = [2, 4, 8, 16]  # Matryoshka prefix lengths, one per block boundary


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- target features


@torch.no_grad()
def last_hidden(target, ids):
    """Hidden state at every position (the one that predicts the next token), bf16 [B, T, d]."""
    return target(ids, output_hidden_states=True).hidden_states[-1]


class Coder:
    """Projection h -> 16 numbers, then one of 16 centroids per block; packs nibbles into a code."""

    def __init__(self, P, cents):
        self.P = P  # [d, 16]
        self.cents = cents  # list of [16, block width]

    def to(self, device):
        self.P = self.P.to(device)
        self.cents = [c.to(device) for c in self.cents]
        return self

    @torch.no_grad()
    def nibbles(self, h):
        """h [..., d] -> int64 [..., 4] nibbles."""
        z = h.float() @ self.P
        out = []
        for (a, b), c in zip(BLOCKS, self.cents):
            out.append(torch.cdist(z[..., a:b].reshape(-1, b - a), c).argmin(-1).reshape(z.shape[:-1]))
        return torch.stack(out, -1)

    def save(self, path):
        torch.save({"P": self.P.cpu(), "cents": [c.cpu() for c in self.cents]}, path)


def train_coder(H, Y, vocab, device, steps=3000, batch=4096, lr=1e-3, seed=0):
    """Matryoshka projection: for each prefix length m, a head predicts the next token from the first m
    projected numbers; the summed losses push the most useful information into the first dims."""
    torch.manual_seed(seed)
    d = H.shape[1]
    P = torch.nn.Parameter(torch.randn(d, 16, device=device) / d ** 0.5)
    heads = torch.nn.ModuleList([torch.nn.Linear(m, vocab) for m in PREFIXES]).to(device)
    opt = torch.optim.Adam([P] + list(heads.parameters()), lr=lr)
    n = H.shape[0]
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, n, (batch,), generator=g)
        h = H[idx].to(device).float()
        y = Y[idx].to(device)
        z = h @ P
        loss = sum(F.cross_entropy(head(z[:, :m]), y) for m, head in zip(PREFIXES, heads))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            with torch.no_grad():
                parts = " ".join(f"{m}:{F.cross_entropy(head(z[:, :m]), y).item():.2f}"
                                 for m, head in zip(PREFIXES, heads))
            log(f"  coder step {step}: loss by prefix {parts} ({time.time() - t0:.0f}s)")
    P = P.detach()
    with torch.no_grad():
        Z = torch.cat([(H[i : i + 65536].to(device).float() @ P) for i in range(0, n, 65536)])
        cents = [lut._kmeans(Z[:, a:b].contiguous(), 16, iters=30) for a, b in BLOCKS]
    return Coder(P, cents)


# ----------------------------------------------------------------------------- tables

# key types: (ctx tokens, code level). Level 0 means no feature (plain n-gram).
KEY_TYPES = [(1, 0), (2, 0), (3, 0)] + [(c, L) for c in (1, 2) for L in (1, 2, 3, 4)]


def level_code(nib, L):
    """nib: uint64 array [..., 4] -> packed code of the first L nibbles (L = 0 -> 0)."""
    code = np.zeros(nib.shape[:-1], dtype=np.uint64)
    for i in range(L):
        code |= nib[..., i].astype(np.uint64) << np.uint64(4 * i)
    return code


def make_key(ctx, L, code, toks):
    """code: uint64 [...]; toks: list of uint64 arrays, oldest first (len ctx)."""
    return ctx_hash([code] + toks, 10 * ctx + L)


class Tables:
    """For every key type, sorted hashed keys -> up to 3 most frequent next tokens."""

    def __init__(self, tokens, nibbles, stale, topk=3, min_count=1):
        """tokens: uint32 [n, T]; nibbles: uint8 [n, T, 4] codes of the hidden state at each position.
        Row for predicting x_j uses the code at position j - 1 - stale and the tokens before j."""
        c = tokens.astype(np.uint64)
        nib = nibbles.astype(np.uint64)
        self.topk, self.min_count = topk, min_count
        self.tables = {}
        T = tokens.shape[1]
        for ctx, L in KEY_TYPES:
            start = max(ctx, 1 + stale)  # first j with enough history
            nxt = c[:, start:].reshape(-1)
            toks = [c[:, start - ctx + i : T - ctx + i].reshape(-1) for i in range(ctx)]
            code = level_code(nib[:, start - 1 - stale : T - 1 - stale], L).reshape(-1) if L else np.zeros_like(nxt)
            keys = make_key(ctx, L, code, toks)
            self.tables[(ctx, L)] = self._reduce(keys, nxt)
            print(f"  key ({ctx} tok, level {L}): {len(self.tables[(ctx, L)][0])} distinct", flush=True)
        vals, cnt = np.unique(tokens, return_counts=True)
        self.unigram = int(vals[cnt.argmax()])

    def _reduce(self, keys, nxt):
        order = np.lexsort((nxt, keys))
        keys, nxt = keys[order], nxt[order]
        new_pair = np.ones(len(keys), bool)
        new_pair[1:] = (keys[1:] != keys[:-1]) | (nxt[1:] != nxt[:-1])
        starts = np.flatnonzero(new_pair)
        counts = np.diff(np.append(starts, len(keys)))
        pk, pn = keys[starts], nxt[starts]
        keep = counts >= self.min_count
        pk, pn, counts = pk[keep], pn[keep], counts[keep]
        order = np.lexsort((-counts, pk))
        pk, pn, counts = pk[order], pn[order], counts[order]
        first = np.ones(len(pk), bool)
        first[1:] = pk[1:] != pk[:-1]
        run_start = np.maximum.accumulate(np.where(first, np.arange(len(pk)), 0))
        rank = np.arange(len(pk)) - run_start
        sel = rank < self.topk
        uk = pk[first]
        top = np.full((len(uk), self.topk), -1, dtype=np.int64)
        row = np.cumsum(first) - 1
        top[row[sel], rank[sel]] = pn[sel]
        return uk, top

    def lookup(self, ctx, L, code, toks):
        keys, top = self.tables[(ctx, L)]
        h = make_key(ctx, L, np.array([code], dtype=np.uint64), [np.array([t], dtype=np.uint64) for t in toks])[0]
        i = np.searchsorted(keys, h)
        if i < len(keys) and keys[i] == h:
            return [int(t) for t in top[i] if t >= 0]
        return []

    def propose(self, chain, nib, toks, k=1):
        """chain: list of (ctx, L) in backoff order; nib: 4 nibbles of the stale code; toks: token
        history (oldest first). Returns up to k distinct candidates, most specific key first."""
        out = []
        for ctx, L in chain:
            if ctx > len(toks):
                continue
            code = int(level_code(np.asarray(nib, dtype=np.uint64), L)) if L else 0
            for t in self.lookup(ctx, L, code, toks[-ctx:]):
                if t not in out:
                    out.append(t)
                    if len(out) == k:
                        return out
        if not out:
            out.append(self.unigram)
        return out


CHAINS = {
    "ngram": [(3, 0), (2, 0), (1, 0)],
    "feat1": [(1, 4), (1, 3), (1, 2), (1, 1), (3, 0), (2, 0), (1, 0)],
    "feat2": [(2, 2), (2, 1), (1, 4), (1, 3), (1, 2), (1, 1), (3, 0), (2, 0), (1, 0)],
    "feat2_coarse": [(2, 1), (1, 2), (1, 1), (3, 0), (2, 0), (1, 0)],
}


# ----------------------------------------------------------------------------- evaluation


@torch.no_grad()
def teacher_forced(target, coder, tables, chain, tokens, stale, k, device, batch=4):
    """alpha = p_target(top proposal); greedy = top proposal is the target argmax; any_k = the argmax is
    among the k proposals; mass_k = target probability covered by the k proposals."""
    tot = dict(alpha=0.0, greedy=0.0, any_k=0.0, mass_k=0.0, n=0)
    t_draft = 0.0
    for i in range(0, tokens.shape[0], batch):
        ids = tokens[i : i + batch].to(device)
        out = target(ids, output_hidden_states=True)
        p = F.softmax(out.logits.float(), -1)  # p[:, j-1] predicts x_j
        nib = coder.nibbles(out.hidden_states[-1]).cpu().numpy()
        for b in range(ids.shape[0]):
            seq = ids[b].tolist()
            props, pos = [], []
            t0 = time.perf_counter()
            for j in range(1 + stale + 1, len(seq)):  # need code at j-1-stale >= 1 (skip the BOS-less start)
                cand = tables.propose(chain, nib[b, j - 1 - stale], seq[:j], k)
                props.append(cand + [cand[0]] * (k - len(cand)))
                pos.append(j)
            t_draft += time.perf_counter() - t0
            pr = torch.tensor(props, device=device)  # [m, k]
            pb = p[b, torch.tensor(pos, device=device) - 1]  # [m, vocab]
            am = pb.argmax(-1)
            tot["alpha"] += pb.gather(1, pr[:, :1]).sum().item()
            tot["greedy"] += (am == pr[:, 0]).sum().item()
            tot["any_k"] += (am[:, None] == pr).any(-1).sum().item()
            uniq_mass = torch.zeros(len(pos), device=device)
            for kk in range(k):
                dup = (pr[:, kk : kk + 1] == pr[:, :kk]).any(-1) if kk else torch.zeros(len(pos), dtype=torch.bool, device=device)
                uniq_mass += pb.gather(1, pr[:, kk : kk + 1]).squeeze(1) * (~dup)
            tot["mass_k"] += uniq_mass.sum().item()
            tot["n"] += len(pos)
    n = tot["n"]
    return dict(alpha_sample=tot["alpha"] / n, alpha_greedy=tot["greedy"] / n, any_k=tot["any_k"] / n,
                mass_k=tot["mass_k"] / n, draft_us_per_token=1e6 * t_draft / n)


@torch.no_grad()
def draft_rounds(target, coder, tables, chain, tokens, gamma, n_rounds, batch, device, seed, k):
    """Branch k ways at the first drafted token, continue each chain with the top proposal, verify the
    k chains in one batched target pass, count the best chain's leading run of agreements."""
    g = torch.Generator().manual_seed(seed)
    accepted = rejected = rounds = 0
    for r in range(0, n_rounds, batch):
        b = min(batch, n_rounds - r)
        seq_idx = torch.randint(0, tokens.shape[0], (b,), generator=g)
        plen = int(torch.randint(32, tokens.shape[1] - gamma, (1,), generator=g))
        prefix = tokens[seq_idx, :plen].to(device)
        # the target has processed the prefix up to x_{plen-2}; x_{plen-1} is the sampled last token
        nib = coder.nibbles(last_hidden(target, prefix)[:, plen - 2]).cpu().numpy()
        chains = []
        for s in range(b):
            hist = prefix[s].tolist()
            firsts = tables.propose(chain, nib[s], hist, k)
            firsts += [firsts[0]] * (k - len(firsts))
            for f0 in firsts:
                ctx = hist + [f0]
                for _ in range(gamma - 1):
                    ctx.append(tables.propose(chain, nib[s], ctx, 1)[0])
                chains.append(ctx)
        out = torch.tensor(chains, device=device)  # [b*k, plen+gamma]
        t_tok = target(out).logits[:, plen - 1 : plen + gamma - 1].argmax(-1)
        acc = (t_tok == out[:, plen:]).long().cumprod(-1).sum(-1).view(b, k).max(-1).values
        accepted += acc.sum().item()
        rejected += (acc < gamma).sum().item()
        rounds += b
    return dict(accepted_per_round=accepted / rounds, alpha_hat=accepted / max(1, accepted + rejected))


def speedup(a, c, gamma=5):
    return (1 - a ** (gamma + 1)) / ((1 - a) * (gamma * c + 1))


# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--corpus-tokens", type=int, default=50_000_000)
    ap.add_argument("--coder-tokens", type=int, default=1_000_000, help="tokens whose hidden states train the coder")
    ap.add_argument("--coder-steps", type=int, default=3000)
    ap.add_argument("--eval-file", action="append", default=[], help="extra eval set, name=path")
    ap.add_argument("--eval-tokens", type=int, default=16_384)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16, help="sequences per target pass when coding the corpus")
    ap.add_argument("--stale", type=int, nargs="+", default=[1, 2, 3, 5])
    ap.add_argument("--chains", nargs="+", default=list(CHAINS))
    ap.add_argument("--topk", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--min-count", type=int, default=1)
    ap.add_argument("--gamma", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=512)
    ap.add_argument("--round-batch", type=int, default=16)
    ap.add_argument("--target-ms", type=float, default=16.15)
    ap.add_argument("--out", default="results/feat_ngram")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=getattr(torch, args.dtype)).to(device).eval()
    vocab = target.config.vocab_size

    t0 = time.time()
    corpus = corpus_tokens(tok, args.corpus_tokens)
    n_seq = len(corpus) // args.seq_len
    corpus = corpus[: n_seq * args.seq_len].reshape(n_seq, args.seq_len)
    log(f"corpus {corpus.size} tokens in {n_seq} sequences ({time.time() - t0:.0f}s)")

    # 1. hidden states of the first coder-tokens -> Matryoshka projection + centroids (staleness-1 alignment)
    t0 = time.time()
    n_coder = max(1, args.coder_tokens // args.seq_len)
    H, Y = [], []
    for i in range(0, n_coder, args.batch):
        ids = torch.from_numpy(corpus[i : i + args.batch].astype(np.int64)).to(device)
        h = last_hidden(target, ids)
        H.append(h[:, :-2].reshape(-1, h.shape[-1]).cpu())
        Y.append(ids[:, 2:].reshape(-1).cpu())
    H, Y = torch.cat(H), torch.cat(Y)
    log(f"collected {H.shape[0]} hidden states ({time.time() - t0:.0f}s); training coder")
    coder = train_coder(H, Y, vocab, device, steps=args.coder_steps, seed=args.seed)
    coder.save(out / "coder.pt")
    del H, Y

    # 2. code every corpus position
    t0 = time.time()
    nibbles = np.empty((n_seq, args.seq_len, 4), dtype=np.uint8)
    for i in range(0, n_seq, args.batch):
        ids = torch.from_numpy(corpus[i : i + args.batch].astype(np.int64)).to(device)
        nibbles[i : i + args.batch] = coder.nibbles(last_hidden(target, ids)).cpu().numpy()
        if (i // args.batch) % 200 == 0:
            log(f"  coded {min(i + args.batch, n_seq) * args.seq_len} tokens ({time.time() - t0:.0f}s)")
    for b in range(4):
        cnt = np.bincount(nibbles[..., b].reshape(-1), minlength=16) / nibbles[..., b].size
        log(f"  nibble {b} usage: max {cnt.max():.2f}, entropy {-(cnt[cnt > 0] * np.log2(cnt[cnt > 0])).sum():.2f} of 4 bits")

    # 3. tables (built at staleness 1, used at every staleness)
    t0 = time.time()
    tables = Tables(corpus, nibbles, stale=1, topk=max(args.topk), min_count=args.min_count)
    log(f"tables built ({time.time() - t0:.0f}s)")
    del nibbles

    # 4. evaluation
    evs = {"wikitext": load_tokens(tok, "test", args.eval_tokens, args.seq_len, args.seed + 1)}
    for spec in args.eval_file:
        name, path = spec.split("=", 1)
        evs[name] = torch.load(path).long()[: args.eval_tokens // args.seq_len, : args.seq_len]

    fields = ["chain", "k", "stale", "eval_set", "alpha_sample", "alpha_greedy", "any_k", "mass_k",
              "draft_us_per_token", "accepted_per_round", "alpha_hat", "c", "speedup", "tokens_per_round"]
    rows = []
    for cname in args.chains:
        chain = CHAINS[cname]
        for k in args.topk:
            for ename, ev in evs.items():
                for stale in args.stale:
                    tf = teacher_forced(target, coder, tables, chain, ev, stale, k, device)
                    row = dict(chain=cname, k=k, stale=stale, eval_set=ename, **tf)
                    if stale == args.stale[0]:
                        dr = draft_rounds(target, coder, tables, chain, ev, args.gamma, args.rounds,
                                          args.round_batch, device, args.seed, k)
                        c = tf["draft_us_per_token"] / 1000 / args.target_ms
                        row.update(**dr, c=c, speedup=speedup(dr["alpha_hat"], c),
                                   tokens_per_round=dr["accepted_per_round"] + 1)
                    rows.append(row)
                    extra = (f" | rounds: {row['accepted_per_round']:.2f} tok, alpha_hat {row['alpha_hat']:.3f}, "
                             f"{row['speedup']:.2f}x") if "speedup" in row else ""
                    log(f"{cname:12s} k={k} stale={stale} {ename:9s} alpha={tf['alpha_sample']:.3f} "
                        f"greedy={tf['alpha_greedy']:.3f} any{k}={tf['any_k']:.3f} mass{k}={tf['mass_k']:.3f} "
                        f"draft {tf['draft_us_per_token']:.0f}us{extra}")
                    with open(out / "results.csv", "w", newline="") as f:
                        w = csv.DictWriter(f, fields)
                        w.writeheader()
                        w.writerows(rows)
    (out / "meta.json").write_text(json.dumps(vars(args), indent=2))
    log("done")


if __name__ == "__main__":
    main()
