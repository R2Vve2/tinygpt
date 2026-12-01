# tinygpt

[![CI](https://github.com/R2Vve2/tinygpt/actions/workflows/ci.yml/badge.svg)](https://github.com/R2Vve2/tinygpt/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![License](https://img.shields.io/badge/license-MIT-green)

**A Llama-style GPT and a byte-level BPE tokenizer, written from scratch in about 500 lines of readable PyTorch.**
Train it on any text file and it learns to write in that style. Every component that modern LLMs use is here, explained in code comments and checked by tests.

```text
$ python -m tinygpt generate --run runs/shakespeare --prompt "ROMEO:" --seed 42
ROMEO:
O, my love, she hath not look'd to complain!

MERCUTIO:
Not another of our strength and making me
Will return to my servant.
```
*Real output from a 1.97M-parameter model trained for 23 minutes on a laptop CPU.*

## What is inside

| Component | File | What it does |
|---|---|---|
| Byte-level BPE tokenizer | `tinygpt/tokenizer.py` | Learns merges from your text (GPT-2/4 style regex pre-split, byte fallback so any language or emoji works), encode/decode, save/load |
| RoPE | `model.py` | Rotary position embeddings: attention scores depend on relative distance |
| RMSNorm + pre-norm | `model.py` | The normalisation used by Llama, Mistral and Qwen |
| SwiGLU feed-forward | `model.py` | Gated MLP with ~8/3·d hidden units |
| Causal multi-head attention | `model.py` | `scaled_dot_product_attention` (FlashAttention kernel when available) |
| KV cache | `model.py` | Generation reuses past keys/values: O(T) work per token instead of O(T²) |
| Sampling | `model.py` | Greedy, temperature, top-k and nucleus (top-p) |
| Weight tying, GPT-2 init | `model.py` | Shared embedding/output matrix; residual projections scaled by 1/√(2·layers) |
| Training loop | `train.py` | AdamW (decay on matrices only), linear warmup + cosine decay, gradient clipping, bf16/fp16 autocast on GPU, best-checkpoint saving |

```mermaid
flowchart LR
  T[text] --> BPE[BPE tokenizer] --> E[token embedding]
  E --> B1[Block x N]
  subgraph B1[Transformer block]
    direction TB
    N1[RMSNorm] --> A[Causal self-attention + RoPE + KV cache] --> R1((+))
    R1 --> N2[RMSNorm] --> F[SwiGLU MLP] --> R2((+))
  end
  B1 --> N[RMSNorm] --> H[LM head, tied to embedding] --> S[sampling: temperature / top-k / top-p]
```

## Quickstart

The trained checkpoint from the run below is included, so you can sample immediately:

```bash
pip install -e ".[dev]"            # needs PyTorch (CPU or CUDA)
python -m tinygpt generate --run runs/shakespeare --prompt "JULIET:" --tokens 200
```

Train your own:

```bash
python scripts/download_shakespeare.py
python -m tinygpt train --data data/shakespeare.txt --out runs/shakespeare --steps 1500
python -m tinygpt generate --run runs/shakespeare --prompt "ROMEO:" --temperature 0.8 --top-p 0.95
python -m tinygpt tokenize --run runs/shakespeare "To be, or not to be: that is the question."
```

Use your own data: any UTF-8 text file works (your notes, a book, song lyrics you own, Arabic text, code).
On a GPU, increase `--n-embd`, `--n-layer` and `--block-size` and it trains with mixed precision automatically.

## Results (Tiny Shakespeare, 1.1 MB)

| Setting | Value |
|---|---|
| Tokenizer | 1,024 tokens, trained in 28 s, 2.43 characters per token |
| Model | 4 layers, 4 heads, d=192, context 128, 1.97M parameters |
| Training | 1,500 steps, batch 32, CPU only, 23 minutes |
| Validation loss | 6.93 → **3.39** (perplexity 1,027 → **29.7**) |

How the tokenizer splits a sentence it never saw as a whole:
`'To' | ' be' | ',' | ' or' | ' not' | ' to' | ' be' | ':' | ' that' | ' is' | ' the' | ' qu' | 'est' | 'ion' | '.'`

Full curve: [`assets/metrics.json`](assets/metrics.json) and [`assets/train_log.txt`](assets/train_log.txt). The gap between train (2.52) and validation (3.40) loss at the end shows the model starting to memorise, which is expected for 2M parameters on 1 MB of text; dropout is 0.1.

## Tests (they check the maths, not just shapes)

```bash
pytest -q     # 12 tests, ~10 s on CPU
```

- the tokenizer round-trips English, Arabic and emoji exactly, and its merges compress text more than 2x
- **causality**: changing token 10 cannot change the predictions for tokens 0-9
- **RoPE** keeps vector norms and makes `q·k` depend only on the distance between positions
- **KV cache**: generation with the cache gives exactly the same tokens as recomputing everything
- generation past the context length slides the window instead of crashing
- top-k and top-p never sample outside the allowed set; a fresh model's loss is close to ln(vocab)
- training reduces the loss by more than 1 nat on a small corpus

## Concepts this project demonstrates

Tokenization (BPE), self-attention and masking, positional encoding (RoPE), normalisation, residual streams, autoregressive decoding, inference optimisation (KV cache), decoding strategies, optimisation (AdamW, schedules, clipping), mixed precision, evaluation with perplexity, and testing ML code for correctness.

## Project layout

```
tinygpt/
  tokenizer.py   byte-level BPE (train / encode / decode / save / load)
  model.py       RMSNorm, RoPE, attention with KV cache, SwiGLU, GPT, sampling
  train.py       data batching, AdamW groups, LR schedule, AMP, checkpoints
  cli.py         train | generate | tokenize
tests/           12 correctness tests
scripts/         dataset download
assets/          sample output and training metrics from the run above
```

## License

MIT
