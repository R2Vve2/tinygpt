"""Download the Tiny Shakespeare corpus (~1 MB, public domain) to data/shakespeare.txt."""

import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "shakespeare.txt"
    out.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(URL, out)
    print(f"saved {out.stat().st_size:,} bytes to {out}")
