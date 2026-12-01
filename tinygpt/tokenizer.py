"""Byte-level BPE tokenizer written from scratch.

The algorithm is the one used by GPT-2/GPT-4 style tokenizers:

1. Text is split into "chunks" with a regex (words, numbers, punctuation, spaces),
   so merges never cross word boundaries.
2. Every chunk starts as a sequence of raw UTF-8 bytes (ids 0..255), so any text
   in any language can be encoded and nothing is ever "unknown".
3. Training repeatedly finds the most frequent adjacent pair of ids and replaces it
   with a new id. Each merge is remembered with its rank (the order it was learned).
4. Encoding replays merges in rank order; decoding concatenates the bytes back.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# A simplified GPT-2 split pattern that only needs the standard `re` module.
# Letters of any script fall into the "other" branch, which keeps Arabic words whole.
SPLIT_PATTERN = re.compile(
    r"""'(?:s|t|re|ve|m|ll|d)| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _pair_counts(chunks: dict[tuple[int, ...], int]) -> Counter:
    counts: Counter = Counter()
    for ids, freq in chunks.items():
        for pair in zip(ids, ids[1:], strict=False):
            counts[pair] += freq
    return counts


def _merge(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, merges: dict[tuple[int, int], int] | None = None):
        self.merges: dict[tuple[int, int], int] = dict(merges or {})
        self._build_vocab()
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, text: str, vocab_size: int, verbose: bool = False) -> BPETokenizer:
        if vocab_size < 256:
            raise ValueError("vocab_size must be >= 256 (the byte alphabet)")
        # Count identical chunks once: "the" may appear 10k times but is merged once.
        chunk_freq = Counter(SPLIT_PATTERN.findall(text))
        chunks = {tuple(c.encode("utf-8")): f for c, f in chunk_freq.items()}
        merges: dict[tuple[int, int], int] = {}
        for new_id in range(256, vocab_size):
            counts = _pair_counts(chunks)
            if not counts:
                break
            pair, freq = max(counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            if freq < 2:
                break  # nothing left worth merging
            merges[pair] = new_id
            chunks = {_merge(ids, pair, new_id): f for ids, f in chunks.items()}
            if verbose and (new_id - 255) % 100 == 0:
                print(f"merge {new_id - 255}/{vocab_size - 256}: {pair} -> {new_id} (x{freq})")
        return cls(merges)

    # ------------------------------------------------------------------ encode / decode
    def _build_vocab(self) -> None:
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), idx in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self.vocab[idx] = self.vocab[a] + self.vocab[b]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = tuple(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the earliest-learned merge available in this chunk.
            pair = min(zip(ids, ids[1:], strict=False), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        result = list(ids)
        if len(self._cache) < 100_000:
            self._cache[chunk] = result
        return result

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in SPLIT_PATTERN.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def token_strings(self, ids: list[int]) -> list[str]:
        """Human-readable view of how a text was split (useful for debugging)."""
        return [self.vocab[i].decode("utf-8", errors="replace") for i in ids]

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        data = {"type": "byte-bpe", "merges": [[a, b, idx] for (a, b), idx in self.merges.items()]}
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({(a, b): idx for a, b, idx in data["merges"]})
