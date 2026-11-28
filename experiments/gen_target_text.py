"""Generate training and evaluation text from the target model, so drafters can be trained and tested on
the distribution they will actually draft for.

Prompts are the first --prompt-len tokens of WikiText-103 sequences (train split for the training set,
validation split for the evaluation set, so the two never share a prompt). The target continues each
prompt by sampling at temperature 1 for seq_len - prompt_len tokens. Each saved row is prompt plus
continuation, seq_len tokens, as an int32 tensor.

Uses vLLM when it is installed, otherwise Hugging Face generate.

Usage: python experiments/gen_target_text.py --train-tokens 4000000 --eval-tokens 32768 --out data/gen3b
"""

import argparse
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from exp1_single_layer import load_tokens  # noqa: E402


def generate_vllm(model, prompts, n_new, temperature, seed):
    from vllm import LLM, SamplingParams

    llm = LLM(model=model, dtype="bfloat16", gpu_memory_utilization=0.85, max_model_len=1024, seed=seed)
    params = SamplingParams(temperature=temperature, max_tokens=n_new, min_tokens=n_new, ignore_eos=True, seed=seed)
    outs = llm.generate([{"prompt_token_ids": p.tolist()} for p in prompts], params)
    return [list(o.outputs[0].token_ids) for o in outs]


def generate_hf(model, prompts, n_new, temperature, seed, batch=32):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).cuda().eval()
    res = []
    for i in range(0, len(prompts), batch):
        p = prompts[i : i + batch].cuda()
        with torch.no_grad():
            o = m.generate(p, attention_mask=torch.ones_like(p), do_sample=True, temperature=temperature, top_p=1.0,
                           top_k=0, max_new_tokens=n_new, min_new_tokens=n_new, pad_token_id=0)
        res += o[:, p.shape[1]:].tolist()
        print(f"  {i + len(p)}/{len(prompts)}", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.2-3B")
    ap.add_argument("--train-tokens", type=int, default=4_000_000)
    ap.add_argument("--eval-tokens", type=int, default=32_768)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", default="data/gen3b")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hf-batch", type=int, default=128, help="sequences per Hugging Face generate call")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    n_new = args.seq_len - args.prompt_len
    try:
        import vllm  # noqa: F401
        gen = generate_vllm
        print("using vLLM", flush=True)
    except ImportError:
        gen = lambda *a: generate_hf(*a, batch=args.hf_batch)  # noqa: E731
        print("vLLM not installed, using Hugging Face generate", flush=True)

    # one generation call for both sets, so the model is loaded once
    sets = []
    for name, split, n_tok, seed in (("eval", "validation", args.eval_tokens, args.seed + 11),
                                     ("train", "train", args.train_tokens, args.seed + 7)):
        n_seq = n_tok // args.seq_len
        sets.append((name, load_tokens(tok, split, n_seq * args.seq_len, args.seq_len, seed)[:, : args.prompt_len]))
    prompts = torch.cat([p for _, p in sets])
    t0 = time.time()
    conts = torch.tensor(gen(args.model, prompts, n_new, args.temperature, args.seed))
    print(f"generated {conts.numel()} tokens in {time.time() - t0:.0f}s", flush=True)
    i = 0
    for name, p in sets:
        rows = torch.cat([p, conts[i : i + len(p)]], 1).to(torch.int32)
        i += len(p)
        torch.save(rows, out / f"{name}.pt")
        print(f"{name}: {rows.shape[0]} sequences, {rows.numel()} tokens", flush=True)
        print("  sample:", tok.decode(rows[0, args.prompt_len : args.prompt_len + 60].tolist()).replace("\n", " "))

if __name__ == "__main__":
    main()
