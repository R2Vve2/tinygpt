"""Command line: `python -m tinygpt train|generate|tokenize`."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .model import GPTConfig
from .tokenizer import BPETokenizer
from .train import TrainConfig, load_checkpoint, train


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="tinygpt", description="Train and sample a GPT built from scratch.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="train tokenizer + model on a text file")
    t.add_argument("--data", required=True, help="path to a UTF-8 text file")
    t.add_argument("--out", default="runs/default")
    t.add_argument("--vocab-size", type=int, default=1024)
    t.add_argument("--steps", type=int, default=2000)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--block-size", type=int, default=128)
    t.add_argument("--n-layer", type=int, default=4)
    t.add_argument("--n-head", type=int, default=4)
    t.add_argument("--n-embd", type=int, default=192)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--eval-every", type=int, default=200)
    t.add_argument("--device", default=None)

    g = sub.add_parser("generate", help="sample text from a trained run")
    g.add_argument("--run", required=True)
    g.add_argument("--prompt", default="\n")
    g.add_argument("--tokens", type=int, default=300)
    g.add_argument("--temperature", type=float, default=0.8)
    g.add_argument("--top-k", type=int, default=None)
    g.add_argument("--top-p", type=float, default=0.95)
    g.add_argument("--seed", type=int, default=None)

    k = sub.add_parser("tokenize", help="show how a trained tokenizer splits text")
    k.add_argument("--run", required=True)
    k.add_argument("text")

    a = p.parse_args(argv)
    if a.cmd == "train":
        text = Path(a.data).read_text(encoding="utf-8")
        mc = GPTConfig(block_size=a.block_size, n_layer=a.n_layer, n_head=a.n_head,
                       n_embd=a.n_embd, dropout=a.dropout)
        tc = TrainConfig(steps=a.steps, batch_size=a.batch_size, lr=a.lr, eval_every=a.eval_every,
                         warmup_steps=min(100, a.steps // 10))
        res = train(text, a.out, mc, tc, vocab_size=a.vocab_size, device=a.device)
        print(f"best val loss {res['best_val_loss']:.4f} (ppl {res['best_val_ppl']:.1f}) -> {a.out}")
    elif a.cmd == "generate":
        model, tok = load_checkpoint(a.run)
        gen = torch.Generator().manual_seed(a.seed) if a.seed is not None else None
        idx = torch.tensor([tok.encode(a.prompt)], dtype=torch.long)
        out = model.generate(idx, a.tokens, temperature=a.temperature, top_k=a.top_k,
                             top_p=a.top_p, generator=gen)
        print(tok.decode(out[0].tolist()))
    elif a.cmd == "tokenize":
        tok = BPETokenizer.load(Path(a.run) / "tokenizer.json")
        ids = tok.encode(a.text)
        print(f"{len(a.text)} chars -> {len(ids)} tokens")
        print(" | ".join(repr(s) for s in tok.token_strings(ids)))


if __name__ == "__main__":
    main()
