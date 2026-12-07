"""Dataset helpers: download with caching, simple tokenisation, vocabulary, padding."""
from __future__ import annotations

import os
import re
import urllib.request
import zipfile
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

PAD, UNK = "<pad>", "<unk>"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_TAG_RE = re.compile(r"<[^>]+>")


def clean_text(text: str) -> str:
    """Lower-case, strip HTML tags and backslash escapes, collapse whitespace."""
    text = _TAG_RE.sub(" ", text)
    text = text.replace("\\", " ").lower()
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> List[str]:
    """Simple word tokenizer: alphanumeric words (keeps contractions like don't)."""
    return _TOKEN_RE.findall(clean_text(text))


def build_vocab(token_lists: Iterable[List[str]], max_size: int, min_freq: int = 2) -> Dict[str, int]:
    """Build a word->index vocabulary from TRAINING tokens only (index 0=pad, 1=unk)."""
    counter = Counter()
    for toks in token_lists:
        counter.update(toks)
    vocab = {PAD: 0, UNK: 1}
    for word, freq in counter.most_common():
        if freq < min_freq or len(vocab) >= max_size:
            break
        vocab[word] = len(vocab)
    return vocab


def encode(tokens: Sequence[str], vocab: Dict[str, int]) -> List[int]:
    unk = vocab[UNK]
    return [vocab.get(t, unk) for t in tokens]


def pad_sequences(seqs: Sequence[Sequence[int]], max_len: int, pad_value: int = 0,
                  min_len: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Post-pad / truncate integer sequences. Returns (padded array, true lengths).

    Lengths are clipped to at least `min_len` so empty texts still have one
    (padding) position; the length array lets models ignore padded positions.
    """
    out = np.full((len(seqs), max_len), pad_value, dtype=np.int64)
    lengths = np.zeros(len(seqs), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = list(s)[:max_len]
        out[i, :len(s)] = s
        lengths[i] = max(len(s), min_len)
    return out, lengths


def download_file(url: str, dest: str) -> str:
    """Download `url` to `dest` once (cached)."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"[cache] {os.path.basename(dest)} already downloaded")
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"[download] {url}")
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)
    print(f"[download] saved {os.path.getsize(dest)/1e6:.1f} MB to {os.path.basename(dest)}")
    return dest


def extract_zip(zip_path: str, out_dir: str) -> str:
    """Extract a zip archive safely (refuses paths that escape `out_dir`)."""
    out_dir = os.path.abspath(out_dir)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            target = os.path.abspath(os.path.join(out_dir, member))
            if not target.startswith(out_dir + os.sep) and target != out_dir:
                raise ValueError(f"Unsafe path in archive: {member}")
        zf.extractall(out_dir)
    return out_dir


def stratified_split(labels: np.ndarray, frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (keep_idx, split_idx) with `frac` of each class moved to the split."""
    rng = np.random.default_rng(seed)
    keep, split = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n = int(round(len(idx) * frac))
        split.extend(idx[:n])
        keep.extend(idx[n:])
    return np.sort(np.array(keep)), np.sort(np.array(split))
