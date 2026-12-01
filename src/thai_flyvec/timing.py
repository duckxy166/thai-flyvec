"""Speed at use time: bit operations on packed codes against float arithmetic (issue #71, D13).

A binary code is stored one bit per Kenyon cell (`pack_codes`), 50 bytes for
400 cells, padded to whole 64-bit words. The similarity of two codes is the
number of cells active in both, `popcount(a & b)`; with k active cells in every
code the cosine is that count divided by k, so the ranking is the same (D4).
A dense vector is 300 float32 values and its cosine a dot product of unit vectors.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

_POPCOUNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def pack_codes(codes: np.ndarray) -> np.ndarray:
    """0/1 codes `(n, n_bits)` as uint64 words `(n, ceil(n_bits / 64))`, zero padded."""
    codes = np.atleast_2d(np.asarray(codes, dtype=np.uint8))
    packed = np.packbits(codes, axis=1)
    pad = -packed.shape[1] % 8
    if pad:
        packed = np.pad(packed, ((0, 0), (0, pad)))
    return np.ascontiguousarray(packed).view(np.uint64)


def popcount(words: np.ndarray) -> np.ndarray:
    """Number of 1 bits in every unsigned integer."""
    if hasattr(np, "bitwise_count"):  # NumPy 2
        return np.bitwise_count(words)
    as_bytes = np.ascontiguousarray(words).view(np.uint8).reshape(*words.shape, words.dtype.itemsize)
    return _POPCOUNT8[as_bytes].sum(axis=-1, dtype=np.uint8)


def overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cells active in both packed codes, along the last axis (broadcasts like `a & b`)."""
    both = a & b
    # A code is only a few words long: adding word by word is much faster than summing that short axis.
    total = popcount(both[..., 0]).astype(np.int32)
    for j in range(1, both.shape[-1]):
        total += popcount(both[..., j])
    return total


def unit_rows(vectors: np.ndarray) -> np.ndarray:
    """float32 rows scaled to length 1 (a zero row stays zero)."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


def pair_similarity_binary(packed: np.ndarray, left, right, batch: int = 8192) -> np.ndarray:
    """Overlap of the codes of every (left[i], right[i]) pair of word ids."""
    out = np.empty(len(left), dtype=np.int32)
    for start in range(0, len(left), batch):
        stop = start + batch
        out[start:stop] = overlap(packed[left[start:stop]], packed[right[start:stop]])
    return out


def pair_similarity_dense(unit: np.ndarray, left, right, batch: int = 8192) -> np.ndarray:
    """Cosine of the unit vectors of every (left[i], right[i]) pair of word ids."""
    out = np.empty(len(left), dtype=np.float32)
    for start in range(0, len(left), batch):
        stop = start + batch
        out[start:stop] = np.einsum("ij,ij->i", unit[left[start:stop]], unit[right[start:stop]])
    return out


def neighbours_binary(packed: np.ndarray, query: int, topn: int = 10) -> np.ndarray:
    """Ids of the `topn` words whose codes overlap most with the query word's (the query included)."""
    scores = overlap(packed, packed[query])
    return np.argpartition(-scores, topn)[:topn]


def neighbours_dense(unit: np.ndarray, query: int, topn: int = 10) -> np.ndarray:
    """Ids of the `topn` words with the largest cosine to the query word (the query included)."""
    scores = unit @ unit[query]
    return np.argpartition(-scores, topn)[:topn]


def time_call(fn: Callable[[], object], repeats: int = 7) -> dict:
    """Seconds of `fn()` over `repeats` runs after one warm-up run: median, min and max."""
    fn()
    seconds = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        seconds.append(time.perf_counter() - start)
    return {"median": float(np.median(seconds)), "min": float(min(seconds)), "max": float(max(seconds)),
            "repeats": repeats}  # fmt: skip
