import math

import pytest
import torch

from tinygpt import GPT, BPETokenizer, GPTConfig
from tinygpt.model import apply_rope, rope_tables, sample_next
from tinygpt.train import TrainConfig, lr_at, train

TEXT = ("the quick brown fox jumps over the lazy dog. " * 40) + "مرحبا بالعالم! 123 456 " * 10


def tiny_model(vocab=300, block=32):
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=vocab, block_size=block, n_layer=2, n_head=2, n_embd=32))


# ---------------------------------------------------------------- tokenizer
def test_bpe_roundtrip_any_language():
    tok = BPETokenizer.train(TEXT, vocab_size=300)
    for s in [TEXT, "unseen words ✓ emoji 🚀 and عربي", ""]:
        assert tok.decode(tok.encode(s)) == s


def test_bpe_compresses_and_merges_are_ordered():
    tok = BPETokenizer.train(TEXT, vocab_size=320)
    assert tok.vocab_size > 256
    assert len(tok.encode(TEXT)) < len(TEXT.encode("utf-8")) / 2
    assert sorted(tok.merges.values()) == list(range(256, tok.vocab_size))


def test_bpe_save_load(tmp_path):
    tok = BPETokenizer.train(TEXT, vocab_size=300)
    tok.save(tmp_path / "t.json")
    tok2 = BPETokenizer.load(tmp_path / "t.json")
    assert tok2.encode(TEXT) == tok.encode(TEXT)


def test_bpe_rejects_small_vocab():
    with pytest.raises(ValueError):
        BPETokenizer.train(TEXT, vocab_size=100)


# ---------------------------------------------------------------- model
def test_forward_shapes_and_initial_loss():
    m = tiny_model()
    x = torch.randint(0, 300, (3, 16))
    logits, loss = m(x, torch.randint(0, 300, (3, 16)))
    assert logits.shape == (3, 16, 300)
    # A fresh model should be close to uniform: loss ~ ln(vocab).
    assert abs(loss.item() - math.log(300)) < 0.5


def test_causality_future_tokens_do_not_leak():
    m = tiny_model().eval()
    x = torch.randint(0, 300, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 300
    with torch.no_grad():
        a, _ = m(x)
        b, _ = m(y)
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-5)
    assert not torch.allclose(a[0, 10:], b[0, 10:], atol=1e-5)


def test_rope_preserves_norm_and_encodes_relative_position():
    cos, sin = rope_tables(8, 64, 10000.0)
    q = torch.randn(1, 1, 1, 8).expand(1, 1, 64, 8)
    k = torch.randn(1, 1, 1, 8).expand(1, 1, 64, 8)
    rq, rk = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    assert torch.allclose(rq.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    # <q at pos i, k at pos j> depends only on i - j
    d1 = (rq[0, 0, 5] * rk[0, 0, 2]).sum()
    d2 = (rq[0, 0, 40] * rk[0, 0, 37]).sum()
    assert torch.allclose(d1, d2, atol=1e-4)


def test_kv_cache_matches_full_recompute():
    m = tiny_model(block=64)
    prompt = torch.randint(0, 300, (2, 5))
    a = m.generate(prompt, 20, temperature=0, use_cache=True)
    b = m.generate(prompt, 20, temperature=0, use_cache=False)
    assert torch.equal(a, b)


def test_generation_past_block_size_slides_window():
    m = tiny_model(block=16)
    out = m.generate(torch.zeros(1, 4, dtype=torch.long), 40, temperature=1.0)
    assert out.shape == (1, 44)


def test_sampling_filters():
    logits = torch.tensor([[5.0, 4.0, 1.0, 0.0]])
    assert sample_next(logits, temperature=0).item() == 0
    g = torch.Generator().manual_seed(0)
    picks = {sample_next(logits, top_k=2, generator=g).item() for _ in range(200)}
    assert picks <= {0, 1}
    picks = {sample_next(logits, top_p=0.5, generator=g).item() for _ in range(200)}
    assert picks == {0}


def test_lr_schedule():
    tc = TrainConfig(steps=1000, warmup_steps=100, lr=1e-3, min_lr=1e-4)
    assert lr_at(0, tc) < lr_at(99, tc) <= 1e-3
    assert lr_at(1000, tc) == pytest.approx(1e-4)


def test_training_reduces_loss(tmp_path):
    tc = TrainConfig(steps=60, batch_size=8, lr=3e-3, warmup_steps=5, eval_every=30, eval_batches=3)
    res = train(TEXT * 3, tmp_path, GPTConfig(block_size=32, n_layer=2, n_head=2, n_embd=48),
                tc, vocab_size=300, device="cpu", log=lambda *_: None)
    first, last = res["history"][0]["train"], res["history"][-1]["train"]
    assert last < first - 1.0
    assert (tmp_path / "model.pt").exists() and (tmp_path / "tokenizer.json").exists()
