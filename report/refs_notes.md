# Notes for `refs.bib`

Written 2026-12-07. Every fact below was read from the paper's abstract (arXiv API or OpenAlex) or from the
paper's PDF text. Nothing is from memory. "Not confirmed" marks what I could not read. Section and table
numbers refer to the arXiv PDF unless stated.

## How the entries were verified

Each entry was compared, field by field, with at least one primary record:

- **arXiv API** (`export.arxiv.org/api/query?id_list=...`): title, full author list, year. Used for every
  entry with an `eprint` field.
- **CrossRef** (`api.crossref.org/works/<doi>`): title, authors, venue, pages, year. Used for every entry
  with a `doi` field.
- **PMLR pages** (`proceedings.mlr.press`): title, authors, pages and proceedings name for the four ICML
  papers, which have no DOI.
- **ICLR venue** for the four ICLR papers (no DOI, OpenReview blocks automated reads): OpenAlex lists an
  "International Conference on Learning Representations" location for each, with the OpenReview ID.
  GPTQ's arXiv comment says "ICLR 2023". LoRA and Pointer Sentinel were also confirmed by a web search
  (iclr.cc poster page for LoRA; "Published as a conference paper at ICLR 2017" in the paper header).

A scripted audit of all 31 entries (title similarity, every author surname, author count, year, pages)
against the arXiv and CrossRef records passes for every entry. The one mismatch it prints is the surname
of one LUT-DLA author: "Sabry" on arXiv, "Sabry Aly" in the IEEE record. The bib uses the IEEE form.

### Status of `citation_checker.py`

The checker could not complete on 2026-12-07 because two of its three sources refused requests from this
network. It needs a hit in two sources to print "verified".

- OpenAlex returned HTTP 429 for every title search after the first few: "Insufficient budget ... the free
  daily budget shared by everyone on your network's IP address ... is used up ($0 remaining; resets at
  midnight UTC)".
- Semantic Scholar returned HTTP 429 on most requests (60 "rate limited" lines in the verbose run).
- CrossRef worked, but it only holds DOI-registered works, so arXiv-only, ICML (PMLR) and ICLR papers
  cannot be found there.

| Run | Verified | Suspicious (1 source) | Not found | Exit code |
|---|---|---|---|---|
| 1 (plain) | 2 | 21 | 8 | 1 |
| 2 (`--verbose`) | 0 | 20 | 11 | 1 |

`leviathan2023` and `chen2023` were "verified" in run 1, before the OpenAlex budget ran out, and dropped
to "suspicious" and "not found" in run 2 with the bib unchanged. So the statuses track API availability,
not the entries.

What the two runs do show:

- All 16 entries with a DOI were found in CrossRef by DOI in both runs, with a matching title.
- The 15 entries without a DOI (arXiv-only, ICML, ICLR) depend entirely on OpenAlex and Semantic Scholar.
  In run 2 only `zhang2025specmquant` got a Semantic Scholar answer.
- Three "suspicious" lines are false title matches from CrossRef's fuzzy search, not confirmations:
  `leviathan2023` (matched "Fast collaborative inference via distributed speculative decoding"),
  `hu2022lora` (matched "Efficient sparse low-rank adaptation for large language models") and
  `yang2025qwen3` (matched "Technical Report"). These three have no DOI.
- The only red flag is "Single-word author name: 'others'" on `yang2025qwen3`, which is the deliberate
  `Yang, An and others` (the paper has 60 authors).

To rerun after 00:00 UTC: on this laptop `python3` resolves to a virtualenv without `requests`, so the
command as written exits with "Error: pip install requests". Use an interpreter that has it, for example
`python3 -m venv /tmp/cc && /tmp/cc/bin/pip install requests && /tmp/cc/bin/python
~/.claude/skills/citation-checker/scripts/citation_checker.py refs.bib`.

Two checker behaviours to know when editing the bib: it reads the first `title =` it finds, so `title`
must come before `booktitle`; and it stops a field at the first closing brace, so titles and author names
must not contain inner braces (hence `{{...}}` titles and UTF-8 accents).

## Notes that affect the report text

- **T-MAC is not "exact".** Its tables are indexed by groups of weight bits, but the paper claims
  "negligible" error, not exactness. See `wei2025`.
- **Who was first with byte-shuffle PQ lookups.** PQ Fast Scan (`andre2015`) is the original. Bolt
  (`blalock2017bolt`) and Quick ADC (`andre2017quickadc`) both moved to 16-centroid codebooks in 2017.
  See those three entries.
- **Horowitz's figure cuts both ways.** It gives a 32-bit multiply at 3.1 to 3.7 pJ and an 8-bit add at
  0.03 pJ, but also a read from an 8 KB cache at 10 pJ. See `horowitz2014`.
- **Table lookup as a drafter is not new in the n-gram sense.** Leviathan et al. already name n-gram
  models as drafters "where the evaluation amounts to a table lookup". See `leviathan2023`, `he2024rest`.

---

## Speculative decoding

### `leviathan2023`
Verified: PMLR v202 page (title, authors, pp. 19274-19286, "Proceedings of the 40th International
Conference on Machine Learning"); arXiv API 2211.17192 (comment "ICML 2023 Oral").

- Introduces speculative decoding: a cheaper approximation model drafts several tokens, the target model
  scores them in one parallel pass, and a modified rejection-sampling rule keeps the output distribution
  identical to the target's. No retraining or architecture change.
- Acceptance rate: Corollary 3.6 gives α = 1 − E[D_LK(p, q)] = E[min(p, q)], where Lemma 3.3 gives
  D_LK(p, q) = 1 − Σ_x min(p(x), q(x)). DistillSpec restates this as β = 1 − D_TVD(p, q).
- Experiments: T5-XXL (11B) as target on WMT EnDe translation and CNN/DM summarisation, with T5-small
  (77M), T5-base (250M) and T5-large (800M) as drafters, batch size 1 on one TPU-v4. Abstract: 2X-3X
  speedup over the T5X implementation with identical outputs. Table 2: T5-small is the best drafter,
  3.4X on EnDe at temperature 0 (α = 0.75) and 2.6X at temperature 1 (α = 0.62).
- Section 3.6 names n-gram models as "negligible-cost approximation models ... where the evaluation
  amounts to a table lookup". A bigram drafter for T5-XXL on EnDe gets α ≈ 0.2, a 1.25X speedup at γ = 3.

### `chen2023`
Verified: arXiv API 2302.01318 (title, six authors, 2023). arXiv only; no venue version found.

- Presents speculative sampling: a faster draft model generates a short continuation, the target scores
  it in parallel, and a modified rejection sampling scheme preserves the target distribution "within
  hardware numerics".
- Benchmarked with Chinchilla (70B) as target and a 4B-parameter draft model (8 layers, 1.8 ms/token
  against 14.1 ms/token for Chinchilla) on 16 TPU v4s. Abstract: 2-2.5x decoding speedup in a distributed
  setup. Table 1: 1.92× on XSum and 2.46× on HumanEval (K = 4, batch size 1).
- Lists, as a possible way to build a draft model, feeding "a portion of the activations of the target
  model as an input to the draft model", but does not do it.

### `zhou2024` (DistillSpec)
Verified: arXiv API 2310.08461 (title, eight authors); OpenAlex lists the ICLR location
`proceedings.iclr.cc/paper_files/paper/2024/...` (OpenReview ID rsY6J3ZaTF).

- Uses knowledge distillation to align the draft model with the target before speculative decoding. Two
  design choices: on-policy data generated by the draft model, and a divergence chosen per task and
  decoding strategy.
- Divergences studied (Section 5.2): forward KL, reverse KL, Jensen-Shannon, and total variation distance
  (TVD). So yes, TVD is among them. The paper argues TVD is the principled objective because acceptance
  = 1 − TVD, then reports that "its direct optimization does not yield the best performance in most of the
  settings explored" and that the divergence is a hyperparameter to tune per task and decoding strategy.
- Models and tasks: T5-XL (3B) target with T5-Small (77M) drafter on XSum, CNN/DM, WMT EnDe and GSM8K;
  a GPT-like decoder-only pair on LM1B (234M target, 33M drafter).
- Headline: 10-45% speedup over standard speculative decoding (abstract). Combined with lossy speculative
  decoding and a distilled target, 6-10x lower decoding latency with minimal performance drop.

### `li2024eagle` (EAGLE)
Verified: PMLR v235 page (title, four authors, pp. 28935-28948, 41st ICML); arXiv API 2401.15077.

- The draft model reuses the target's embedding layer and LM head (frozen) and trains only an
  "Autoregression Head": one FC layer plus one decoder layer. Its input is the target's second-to-top-layer
  feature sequence concatenated with the token sequence advanced by one step; it predicts the next feature,
  and the target's LM head turns that into a token distribution. So the head consumes target features.
- Trained with a Smooth L1 regression loss on features plus a classification loss; drafts are trees.
- Evaluated on Vicuna and LLaMA2-Chat models and Mixtral 8x7B Instruct, on MT-bench, HumanEval, GSM8K
  and Alpaca. LLaMA2-Chat 70B: 2.7x-3.5x latency speedup, doubled throughput, distribution preserved.
  The paper also reports 1.7x-2.1x over Lookahead and 1.5x-1.6x over Medusa.
- Training cost for the 70B target: a head under 1B parameters, at most 70k ShareGPT dialogues, 1-2 days
  on 4 A100 (40G) GPUs.

---

## Lookup-table and PQ inference

### `blalock2021` (MADDNESS)
Verified: PMLR v139 page (title, two authors, pp. 992-1004, 38th ICML); arXiv API 2106.10860
(journal ref "PMLR 139:992-1004, 2021").

- Approximates a matrix product A·B when a training set for A exists and B is fixed. It is product
  quantization with the encoding step replaced: instead of k-means nearest-centroid search, each subvector
  is hashed by a learned balanced binary regression tree (Section 4.1; each level compares one coordinate
  with a threshold, each leaf is a bucket). Prototypes are the bucket means, then refined by ridge
  regression. It uses K = 16 prototypes per subspace and 8-bit lookup tables.
- Evaluated on (i) the final softmax classifier of VGG-like networks on CIFAR-10 and CIFAR-100, with
  512-dimensional features and A of size 10000 × 512; (ii) kernel classifiers on the UCR Time Series
  Archive; (iii) Sobel and Gaussian image filters on Caltech-101. Not on a whole network.
- Headline (abstract): "often runs 100× faster than exact matrix products and 10× faster than current
  approximate methods", with zero multiply-adds when one matrix is known ahead of time. Measured on a CPU.
- Appendix E.8 ("Why Not Speed Up Whole Neural Nets?") says the authors "deliberately make no claim about
  accelerating entire neural networks", and that using the method on multiple layers is an open problem,
  partly because the hash function is not differentiable.

### `tang2023` (LUT-NN)
Verified: CrossRef DOI 10.1145/3570361.3613285 (title, eight authors, MobiCom '23, pp. 1-15); arXiv API
2302.03213.

- Replaces a layer's matrix multiply with nearest-centroid search plus table lookup, and trains the
  centroids end to end by backpropagation ("soft-PQ": argmin in the forward pass, softmax in the backward
  pass, with a learned temperature per layer). Tables are quantised to INT8 with quantisation-aware
  training; centroids start from k-means. K = 16 so tables are read with pshufb / tbl.
- Models and tasks: ResNet18, SENet18 and VGG11 on CIFAR-10, GTSRB, Google Speech Commands, SVHN, UTKFace
  and ImageNet; BERT-base on GLUE (SST-2, QQP, QNLI, RTE).
- Not every layer is converted. CNNs: all convolutions except the first. BERT: the fully connected
  operators of the last 6 layers only. The paper states that replacing BERT's first two layers "results
  in 80% accuracy loss" (it points to its Fig. 13).
- Accuracy: ResNet18 on CIFAR-10 94.40 against 95.26 (MADDNESS applied directly: 10.01); ResNet18 on
  ImageNet 67.38 against 69.76; BERT GLUE average 78.5 against 80.4. Abstract: 66% to 92% better than
  related work; gap to the original models from +1.98% (Speech Commands) to −2.42% (ImageNet).
- Cost (abstract): FLOPs ≤ 16x, model size ≤ 7x, latency ≤ 6.8x, memory ≤ 6.5x, power ≤ 41.7%. BERT
  speedup 5.6× on ARM and 6.8× on x86. Run on Pixel 4, Pixel 6 and an x86 CPU.

### `mccarter2022`
Verified: arXiv API 2207.05808 (title, two authors, 2022). arXiv only; no venue version found.

- Extends MADDNESS for inference with known weights (method name ITLUMM): better subspace partitioning,
  direct optimisation of the lookup tables that accounts for the following nonlinearity, and incremental
  layer-by-layer replacement with fine-tuning of the remaining exact layers.
- Final-classifier experiment (repeating MADDNESS): VGG-like features on CIFAR-10 and CIFAR-100. The
  paper reports that all ITLUMM settings "are superior to MADDNESS".
- Whole-network experiment: a 4-layer MLP with 30 neurons per layer on MNIST, 96.8% with exact
  multiplication. Replacing every layer gives 36.1%, 36.3%, 52.0%, 70.5% and 84.9% at 1, 2, 4, 8 and 16
  codebooks (Table 1). The speed break-even is about 2 codebooks, so "accelerating the entire network ...
  requires a loss of more than 60% accuracy". Layers nearer the output tolerate replacement better.
- No transformer or language model. The paper calls this a negative result and points to the hash
  function as the bottleneck, suggesting a differentiable one.

### `wei2025` (T-MAC)
Verified: CrossRef DOI 10.1145/3689031.3696099 (title, seven authors, EuroSys '25, pp. 278-292); arXiv API
2407.00088 (comment "EuroSys 2025").

- Target setting: weight-quantised LLMs on CPU, where low-bit weights multiply high-precision activations.
- What the tables index (Section 3.1): an n-bit weight matrix is split into n one-bit matrices. Weight
  bits are grouped g at a time (g = 4). For each group of g activations, the 2^g possible signed sums are
  computed at run time and stored in a table; the g-bit weight pattern is the index. So the index comes
  from the weights and the table contents come from the current activations. Activations are not
  quantised to centroids. The paper contrasts this with MADDNESS and LUT-NN, "where activations are
  vector quantized".
- Exactness: not claimed. Tables are quantised to int8 and the paper says the effect on accuracy is
  "negligible"; only its mirror table compression is described as lossless. On Llama-2-7B-4bit (Table 4)
  T-MAC gives the same WikiText-2 perplexity (5.96), lambada perplexity (12.95) and WinoGrande accuracy
  (70.8) as llama.cpp. An optional "fast aggregation" mode is faster but worse (perplexity 6.38).
- Bit widths: 4-, 3-, 2- and 1-bit Llama-2 (7B, 13B) and BitNet (1-bit, b1.58).
- Speed against llama.cpp: up to 4x throughput and 70% less energy (abstract); kernels up to 6.6×, 3.6×
  on average; 2.8× end to end for Llama-2-7B-2bit; 1.3× for Llama-2-7B-4bit single-thread on M2 Ultra.
  BitNet-b1.58-3B runs at 30 tokens/s on one core and 71 on eight cores of an M2 Ultra, 11 on a
  Raspberry Pi 5.

---

## Product quantization and fast scanning

### `jegou2011`
Verified: CrossRef DOI 10.1109/TPAMI.2010.57 (title, three authors, TPAMI 33(1), pp. 117-128, January
2011); abstract from OpenAlex.

- Introduces product quantization for approximate nearest neighbour search: split the space into a
  Cartesian product of low-dimensional subspaces, quantise each separately, and represent a vector by its
  subspace indices. Distances are estimated from the codes; the asymmetric version compares an
  uncompressed query with codes.
- Evaluated on SIFT and GIST descriptors, combined with an inverted file; scalability shown on two billion
  vectors.

### `ge2013opq` and `ge2014opq` (OPQ)
Verified: CrossRef DOI 10.1109/CVPR.2013.379 (CVPR 2013, pp. 2946-2953, title "Optimized Product
Quantization for Approximate Nearest Neighbor Search") and DOI 10.1109/TPAMI.2013.240 (TPAMI 36(4),
pp. 744-755, April 2014, title "Optimized Product Quantization"). Same four authors. Abstracts from
OpenAlex. Cite one; the journal version is the longer one.

- Optimises PQ by minimising quantisation distortion over both the space decomposition and the codebooks.
- Two solutions: a non-parametric one that alternates between two sub-problems, and a parametric one that
  is optimal under a Gaussian assumption.
- The journal version evaluates compact encoding for exhaustive ranking, inverted multi-indexing, and
  compact image representations for retrieval.

### `andre2015` (PQ Fast Scan)
Verified: CrossRef DOI 10.14778/2856318.2856324 (PVLDB 9(4), pp. 288-299, December 2015, three authors);
title and abstract read from the PDF on vldb.org.

- This is the original source for pshufb-based PQ lookups. It shrinks the PQ distance tables until they
  fit in SIMD registers and replaces cache accesses with in-register shuffles (pshufb).
- It keeps the standard 8-bit sub-quantisers and gets small tables by grouping database codes and using
  minimum tables, so it returns exactly the same results as plain PQ scan.
- Headline: 4 to 6 times lower response time (25 million vectors: 74 ms down to 13 ms).

### `andre2017quickadc` (Quick ADC)
Verified: CrossRef DOI 10.1145/3078971.3078992 (ICMR '17, pp. 159-166, three authors); arXiv API
1704.07355.

- Same authors as PQ Fast Scan. Gets register-sized tables a different way: 4-bit sub-quantisers
  (16 centroids) and quantised distances. This is the 16-centroid design.
- 3 to 6 times faster than standard ADC; unlike PQ Fast Scan it works with inverted indexes. Recall@100
  of 0.94 in 3.4 ms on 1 billion SIFT descriptors with 128-bit codes.
- Timing against Bolt: arXiv April 2017 and ICMR June 2017; Bolt is arXiv June 2017 and KDD August 2017.
  Neither paper cites the other (searched both PDFs).

### `blalock2017bolt` (Bolt)
Verified: CrossRef DOI 10.1145/3097983.3098195 (KDD '17, pp. 727-735, two authors; CrossRef stores the
title as "Bolt"); arXiv API 1706.10283 has the full title.

- PQ variant with K = 16 centroids per codebook instead of 256, and learned 8-bit quantisation of the
  lookup tables, so that scans use byte-shuffle instructions (the paper lists vpshufb, vtbl, vperm).
- Headline (abstract): encodes vectors over 12x faster than existing techniques (over 2 GB/s), approximate
  distances and dot products up to 10x faster; nearest-neighbour and maximum inner product search over
  100x faster than floating point operations and up to 10x faster than other vector quantisation methods.
- Cites André et al. 2015 as "the most similar vector quantization-related algorithm to our own ... which
  also vectorizes PQ distance computations". So for the report: `andre2015` is the origin of shuffle-based
  PQ lookups; Bolt (and, independently, Quick ADC) is the source for 16-centroid codebooks with 8-bit
  tables.

---

## Quantisation, training tools, models, data

### `frantar2023` (GPTQ)
Verified: arXiv API 2210.17323 (title, four authors, comment "ICLR 2023"); OpenAlex lists the ICLR
location (OpenReview ID tcbBPnfwxS).

- One-shot post-training weight quantisation using approximate second-order information, layer by layer.
- Quantises 175-billion-parameter models (OPT-175B, BLOOM-176B) in about four GPU hours to 3 or 4 bits
  per weight with negligible accuracy loss; reasonable accuracy at 2 bits or ternary. Calibration uses 128
  random 2048-token segments of C4. Evaluated by perplexity across the OPT and BLOOM families.
- End-to-end speedup over FP16: about 3.25x on an A100 and 4.5x on an A6000.

### `hu2022lora` (LoRA)
Verified: arXiv API 2106.09685 (title, eight authors); OpenAlex lists the ICLR location (OpenReview ID
nZeVKeeFYf9); ICLR 2022 poster page found by web search.

- Freezes the pretrained weights and adds trainable low-rank matrices to each layer.
- Against full fine-tuning of GPT-3 175B: 10,000 times fewer trainable parameters and 3 times less GPU
  memory. On par or better than fine-tuning on RoBERTa, DeBERTa, GPT-2 and GPT-3, with no added inference
  latency.

### `bengio2013ste`
Verified: arXiv API 1308.3432 (title, three authors, 2013). arXiv only (the arXiv record notes text
overlap with arXiv:1305.2982).

- Compares four families of gradient estimators for stochastic or hard-threshold neurons.
- The fourth "heuristically copies the gradient with respect to the stochastic output directly as an
  estimator of the gradient with respect to the sigmoid argument (we call this the straight-through
  estimator)".

### `yang2025qwen3`
Verified: arXiv API 2505.09388 (title, 60 authors, first author An Yang, 2025). arXiv only. The bib lists
"Yang, An and others".

- Qwen3 has dense and mixture-of-experts models from 0.6 to 235 billion parameters. Six dense models:
  0.6B, 1.7B, 4B, 8B, 14B, 32B.
- Table 1: Qwen3-0.6B and Qwen3-1.7B both have 28 layers, 16 query heads and 8 key-value heads, tied
  embeddings, and a 32K context. (28 layers × 7 projections = 196, which matches the report's count of
  weight matrices.) Hidden size: not confirmed.
- Small models are trained with strong-to-weak distillation from larger ones. Released under Apache 2.0.

### `merity2017` (WikiText-103)
Verified: arXiv API 1609.07843 (title, four authors); OpenAlex lists the ICLR location (OpenReview ID
Byj72udxe); paper header "Published as a conference paper at ICLR 2017" found by web search.

- Proposes the pointer sentinel mixture model (70.9 perplexity on Penn Treebank) and introduces the
  WikiText corpora.
- WikiText-103 (Table 1): 28,475 training articles, 103,227,021 training tokens, vocabulary 267,735, drawn
  from Wikipedia Good and Featured articles.

### `horowitz2014`
Verified: CrossRef DOI 10.1109/ISSCC.2014.6757323 (ISSCC 2014, pp. 10-14, single author; CrossRef title is
prefixed with the session number "1.1"); abstract from OpenAlex. Body text read from a copy hosted on
gwern.net, not from IEEE Xplore.

- Argument (abstract): power, not transistor count, now limits computing performance; further scaling
  needs specialised compute engines.
- Figure 1.1.9, "Rough energy costs for various operations in 45nm 0.9V": integer add 0.03 pJ (8-bit) and
  0.1 pJ (32-bit); integer multiply 0.2 pJ (8-bit) and 3.1 pJ (32-bit); FP add 0.4 pJ (16-bit) and 0.9 pJ
  (32-bit); FP multiply 1.1 pJ (16-bit) and 3.7 pJ (32-bit); cache access 10 pJ (8 KB), 20 pJ (32 KB),
  100 pJ (1 MB); DRAM 1.3-2.6 nJ.
- Caution on those numbers: the figure's text is stored in a shifted font in that PDF and I decoded it by
  script, so check the values against the figure before quoting them.
- My reading, not the paper's: the figure supports "an 8-bit add is about 100 times cheaper than a 32-bit
  multiply". It does not support "a table lookup is cheaper than a multiply", since the smallest cache
  read it lists (10 pJ) costs more than a 32-bit FP multiply (3.7 pJ).

---

## Closest prior work found by search

Search coverage and conclusions are in the last section.

### (a) and (b): table-based, quantised or compressed drafters

### `georganas2025mlspecqd` (ML-SpecQD)
Verified: arXiv API 2503.13565 (title, four authors, 2025). arXiv only; no venue version found.

- Uses a 4-bit (MXFP4) weight-only-quantised copy of the target itself as the drafter, with no training,
  and optionally a second, smaller drafter under it (multi-level). Runs on client CPUs with a custom
  MXFP4 GEMM kernel.
- Llama2 7B question answering: 1.86× with the MXFP4 drafter (71.2% acceptance) against 1.81× with a
  custom 68M drafter (41.7% acceptance). Qwen2.5-Coder 7B on MBPP: 2.03× with the MXFP4 drafter (about
  91% acceptance), 2.64× with the 0.5B drafter. Multi-level: up to 2.72× over the BF16 baseline.
- The drafter here is the quantised target, not a separately compressed small model.

### `zhao2025qspec` (QSpec)
Verified: CrossRef DOI 10.18653/v1/2025.emnlp-main.240 (EMNLP 2025, pp. 4779-4795, five authors); arXiv
API 2410.11305.

- One set of 4-bit weights, two activation precisions: drafts with 4-bit activations (W4A4), verifies with
  16-bit activations (W4A16). Weights and KV cache are shared, so no separate draft model.
- Up to 1.64x speedup over the high-precision baseline without quality loss; up to 1.55x over other
  speculative decoding methods in batched settings. Hardware: not confirmed.

### `zhang2025specmquant`
Verified: arXiv API 2505.22179 (title, seven authors, 2025). arXiv only; no venue version found.

- Studies speculative decoding (EAGLE-2) on 4-bit weight-quantised targets. Finds that verifying a
  tree-style draft costs much more than a single-token pass on such models, which cancels much of the
  memory benefit of quantisation.
- Proposes a hierarchy with a small intermediate model: 2.78× on 4-bit Llama-3-70B on an A100, 1.31×
  better than EAGLE-2.

### `yan2025decoding`
Verified: CrossRef DOI 10.18653/v1/2025.naacl-long.328 (NAACL 2025 long papers, pp. 6460-6473, three
authors); arXiv API 2402.01528.

- Over 350 experiments with LLaMA-65B and OPT-66B as targets. Finding: speculative decoding throughput
  depends heavily on drafter latency, and the drafter's language-modelling accuracy does not correlate
  strongly with its usefulness as a drafter. Drafter latency is bottlenecked by depth.
- Designs wider, shallower drafters and uses pruning (Sheared-LLaMA) to build them; reports 111% higher
  throughput than existing draft models.

### `he2024rest` (REST)
Verified: CrossRef DOI 10.18653/v1/2024.naacl-long.88 (NAACL 2024 long papers, pp. 1582-1595, five
authors); arXiv API 2311.08252.

- Replaces the draft model with retrieval from a datastore (exact suffix matches, candidates organised in
  a trie). No training.
- 1.62X to 2.36X on 7B and 13B models for code or text generation, single batch.
- Relevant as the standard example of a "table" drafter that is not a neural network.

### `mun2026spectra` (Spectra)
Verified: CrossRef DOI 10.1109/VLSITechnologyandCir65830.2026.11577608 (2026 IEEE/JSAP Symposium on VLSI
Technology and Circuits, pp. 1-3, eight authors); abstract from OpenAlex. Full text not read (paywalled).

- A 28 nm LLM accelerator chip that supports speculative decoding through reconfigurable flip-flop
  buffers. Abstract: about 4.1×/3.8×/3.7× lower external memory access, energy and latency than an MX INT8
  baseline and about 7.7×/7.9×/7.3× lower than FP16, "with no accuracy loss".
- The title says "asymmetric-precision" and "product quantization". What the product quantization is
  applied to (weights, activations, the draft model or the target): not confirmed. Whether the drafter is
  a lookup-table network: not confirmed. This is the one hit that pairs speculative decoding with product
  quantization, so read it before claiming priority.

### `kim2026bsspec` (BS-Spec)
Verified: arXiv API 2610.22877 (title, six authors, October 2026). arXiv only.

- Self-speculative decoding where the drafter is the target with only the most significant bits of its
  block-floating-point weights and KV cache loaded. A hardware accelerator runs both with a "lookup table
  (LUT)-based variable-precision datapath".
- Up to 1.9× over autoregressive decoding. The lookup tables are part of a mixed-precision arithmetic
  datapath; the drafter is a truncated-precision copy of the target, not a PQ network.

### (c): language models and transformers computed with lookup tables

### `he2026lutllm` (LUT-LLM)
Verified: CrossRef DOI 10.1109/FCCM68464.2026.00027 (FCCM 2026, pp. 109-118, five authors); arXiv API
2511.06174. The published title drops the word "Large" from the arXiv title; the bib uses the published
one.

- Closest work to GLUT on the conversion side. Converts Qwen3 1.7B so that its linear layers are computed
  by table lookup on an AMD V80 FPGA, using "activation-weight vector co-quantization": activations are
  vector-quantised (64 centroids per codebook, vectors of 2 dimensions), weights are vector-quantised too
  (16 centroids, GPTVQ), and a 2-D table holds centroid-by-centroid dot products in INT8. Attention and
  nonlinear operations stay in floating point.
- Trained with a two-stage recipe adapted from LUT-DLA with a straight-through estimator; about 10 A100
  GPU hours.
- Accuracy is reported on GLUE, SQuAD v2 and MMLU-Pro (Table III), FP16 baseline against full LUT-LLM:
  MNLI 87.6 to 86.9, SST-2 93.7 to 90.6, SQuAD v2 72.8 to 69.7, MMLU-Pro 33.1 to 30.8. Perplexity or
  next-token agreement: not reported in what I read.
- Speed (abstract): 1.10 to 3.29× faster generation and 3.05 to 6.60× higher energy efficiency than GPUs
  (AMD MI210, NVIDIA A100). FPGA only; no CPU result and no speculative decoding.

### `li2025lutdla` (LUT-DLA)
Verified: CrossRef DOI 10.1109/HPCA61900.2025.00057 (HPCA 2025, pp. 671-684, nine authors); arXiv API
2501.10658.

- Hardware accelerator framework plus a multistage training method (LUTBoost) that converts models to
  vector-quantised lookup-table form.
- Models: ResNet and VGG CNNs on CIFAR, Tiny-ImageNet and ImageNet; BERT, DistilBERT and OPT-125M on GLUE
  (Table VI). No language model above OPT-125M is evaluated.
- Abstract: 1.4 to 7.0× power efficiency and 1.5 to 146.1× area efficiency gains; accuracy drop 0.1% to
  3.8% for CNNs and 1.4% to 3.0% for transformer models. The text says LUT-NN "results in a drastic
  accuracy drop" on GLUE while LUTBoost keeps the average "consistently above 84%".
- Which layers of the transformer models are converted: not confirmed. Results are for a custom hardware
  accelerator, not a CPU.

### `zeng2023lookupffn` (LookupFFN)
Verified: PMLR v202 page (title, five authors, pp. 40707-40718, 40th ICML); arXiv API 2403.07221 (comment
"ICML 2023").

- Replaces only the feed-forward block of a transformer with differentiable hash-table lookups, aimed at
  CPU inference. Attention is left alone.
- RoBERTa pretraining: mostly a 4-layer, 512-dimension model, plus one RoBERTa-base run with 6.8× fewer
  FLOPs and log perplexity 0.04 higher. MNLI after fine-tuning shows "a small gap".
- Measured latency of the FFN: 2.51× faster than a vanilla FFN on CPU in the optimised version (Table 5).

### `schonleber2025stellanera` (Stella Nera)
Verified: CrossRef DOI 10.1109/ISVLSI65124.2025.11130225 (ISVLSI 2025, pp. 1-6, five authors); arXiv API
2311.10207.

- A MADDNESS hardware accelerator (14 nm, 161 TOp/s/W at 0.55 V, 25x better than conventional matrix
  multiplication accelerators per the abstract) plus a differentiable version of MADDNESS trained with a
  straight-through estimator.
- End-to-end accuracy: ResNet-9 on CIFAR-10 at 92.6%, which the paper calls a 1.2% drop from the
  full-precision baseline (the abstract says 92.5%). The first and last layers stay in FP16; the rest are
  replaced. CNN only; no language model.

### Found but left out of the bib

Verified to exist through the arXiv API, not added because they are further from GLUT:

- LUT-GEMM (Park et al., ICLR 2024, arXiv 2206.09557) and LUT Tensor Core (Mo et al., ISCA 2025,
  arXiv 2408.06003, DOI 10.1145/3695053.3731057): lookup tables indexed by low-bit weights, the T-MAC
  family, not PQ on activations.
- PQA (AbouElhamayed et al., ACM TRETS, arXiv 2305.18334), PECAN (Ran et al., arXiv 2208.13571) and
  TabConv (Gupta et al., CF '24, arXiv 2404.05872): PQ lookup networks for CNNs only (ResNet20, ResNet-18
  and similar).
- SPEQ (Zhao et al., arXiv 2510.18525): the drafter is formed from part of the target's weight bits;
  hardware co-design.
- SSSD (Marzollo et al., ACL 2026, arXiv 2411.05894) and DIAA (Tian et al., AAAI 2026,
  DOI 10.1609/aaai.v40i31.39789): n-gram and cached-token lookup tables as drafters, no neural drafter.

---

## Search coverage for the "first" claim

Question: has anyone used a lookup-table, product-quantised or multiplication-free network as the draft
model in speculative decoding?

Searched on 2026-12-07:

- arXiv API, title/abstract/comment fields, 11 boolean queries: "speculative decoding" or "speculative
  sampling" or "draft model", each combined with "lookup table", "look-up table", "table lookup", "product
  quantization", "vector quantization", "multiplication-free", "multiplier-free", "multiplierless",
  "codebook", "hashing", "quantized draft", "low-bit", "1-bit", "ternary", "binarized", "pruning",
  "n-gram".
- OpenAlex title-and-abstract search, 4 queries over the same term pairs.
- Web search, 5 queries.

Result: no paper found that uses a PQ or lookup-table network as the drafter. The nearest items are
Spectra (speculative decoding plus product quantization in one chip, role of PQ not confirmed), BS-Spec
(LUT datapath, truncated-bit drafter), quantised drafters (ML-SpecQD, QSpec, SPEQ), table-lookup drafters
that are not networks (n-gram in Leviathan et al., REST, SSSD, DIAA), and LUT-LLM (same model family as
GLUT, on FPGA, not used as a drafter). The web search also returns the public GLUT repository itself.

Limits of this search: arXiv and OpenAlex queries match metadata, not full text, so a paper that mentions
such a drafter only in its body would be missed. Google Scholar and Semantic Scholar were not searched
(Semantic Scholar was rate-limited). Spectra's full text was not read. "To our knowledge, the first"
is supportable; an unqualified "first" is not.
