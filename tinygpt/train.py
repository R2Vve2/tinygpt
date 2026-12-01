"""Training loop: AdamW + warmup/cosine schedule + gradient clipping + mixed precision."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


@dataclass
class TrainConfig:
    steps: int = 2000
    batch_size: int = 32
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 20
    seed: int = 1337


def lr_at(step: int, tc: TrainConfig) -> float:
    """Linear warmup, then cosine decay from lr to min_lr."""
    if step < tc.warmup_steps:
        return tc.lr * (step + 1) / tc.warmup_steps
    progress = min(1.0, (step - tc.warmup_steps) / max(1, tc.steps - tc.warmup_steps))
    return tc.min_lr + 0.5 * (tc.lr - tc.min_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model: GPT, tc: TrainConfig) -> torch.optim.AdamW:
    # Decay only matrices; norms and biases are excluded (decaying them hurts and buys nothing).
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": tc.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=tc.lr, betas=(0.9, 0.95),
    )


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str, gen: torch.Generator):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])  # targets = inputs shifted by one
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits, block_size, tc, device, gen) -> dict[str, float]:
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [model(*get_batch(data, block_size, tc.batch_size, device, gen))[1].item()
                  for _ in range(tc.eval_batches)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def train(text: str, out_dir: str | Path, model_cfg: GPTConfig, tc: TrainConfig,
          vocab_size: int = 1024, device: str | None = None, log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(tc.seed)
    gen = torch.Generator().manual_seed(tc.seed)

    tok_path = out / "tokenizer.json"
    if tok_path.exists():
        tok = BPETokenizer.load(tok_path)
    else:
        t0 = time.time()
        tok = BPETokenizer.train(text[:2_000_000], vocab_size)
        tok.save(tok_path)
        log(f"tokenizer: {tok.vocab_size} tokens learned in {time.time() - t0:.1f}s")

    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    log(f"dataset: {len(text):,} chars -> {len(ids):,} tokens ({len(text) / len(ids):.2f} chars/token)")
    split = int(0.9 * len(ids))
    splits = {"train": ids[:split], "val": ids[split:]}

    model_cfg.vocab_size = tok.vocab_size
    model = GPT(model_cfg).to(device)
    log(f"model: {model.num_params() / 1e6:.2f}M parameters on {device}")
    opt = make_optimizer(model, tc)
    use_amp = device == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    history, best_val = [], float("inf")
    t0 = time.time()
    for step in range(tc.steps + 1):
        if step % tc.eval_every == 0 or step == tc.steps:
            losses = estimate_loss(model, splits, model_cfg.block_size, tc, device, gen)
            history.append({"step": step, **losses})
            log(f"step {step:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} "
                f"| ppl {math.exp(losses['val']):.1f} | {time.time() - t0:.0f}s")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save({"model": model.state_dict(), "config": model_cfg.to_dict()}, out / "model.pt")
        if step == tc.steps:
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, tc)
        x, y = get_batch(splits["train"], model_cfg.block_size, tc.batch_size, device, gen)
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        scaler.step(opt)
        scaler.update()

    summary = {"best_val_loss": best_val, "best_val_ppl": math.exp(best_val), "history": history,
               "params": model.num_params(), "seconds": round(time.time() - t0, 1)}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def load_checkpoint(run_dir: str | Path, device: str = "cpu") -> tuple[GPT, BPETokenizer]:
    run = Path(run_dir)
    ckpt = torch.load(run / "model.pt", map_location=device, weights_only=True)
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), BPETokenizer.load(run / "tokenizer.json")
