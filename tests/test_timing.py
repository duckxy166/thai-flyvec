import numpy as np
import pytest

from thai_flyvec import timing
from thai_flyvec.baselines import binarize
from thai_flyvec.evaluate import cosine


@pytest.fixture
def codes():
    rng = np.random.default_rng(0)
    return binarize(rng.standard_normal((30, 400)), 16)


def test_pack_codes_pads_to_64_bit_words(codes):
    packed = timing.pack_codes(codes)
    assert packed.dtype == np.uint64
    assert packed.shape == (30, 7)  # 400 bits -> 50 bytes -> 7 words
    assert timing.pack_codes(codes[:, :300]).shape == (30, 5)
    assert timing.pack_codes(codes[0]).shape == (1, 7)
    assert np.array_equal(timing.popcount(packed).sum(axis=1), codes.sum(axis=1))


def test_popcount_table_fallback_matches(monkeypatch):
    words = np.array([[0, 1, 2**64 - 1], [255, 2**63, 12345]], dtype=np.uint64)
    expected = [[0, 1, 64], [8, 1, 6]]
    assert timing.popcount(words).tolist() == expected
    monkeypatch.delattr(np, "bitwise_count", raising=False)
    assert timing.popcount(words).tolist() == expected


def test_overlap_is_cosine_times_k(codes):
    packed = timing.pack_codes(codes)
    left, right = np.array([0, 1, 2, 5]), np.array([3, 1, 4, 29])
    shared = timing.pair_similarity_binary(packed, left, right, batch=3)
    for i, j, n in zip(left, right, shared):
        assert n == (codes[i] & codes[j]).sum()
        assert n / 16 == pytest.approx(cosine(codes[i], codes[j]))


def test_pair_similarity_dense_is_cosine():
    rng = np.random.default_rng(1)
    vectors = rng.standard_normal((20, 8)).astype(np.float32)
    left, right = np.array([0, 3, 7]), np.array([1, 3, 19])
    sims = timing.pair_similarity_dense(timing.unit_rows(vectors), left, right, batch=2)
    for i, j, s in zip(left, right, sims):
        assert s == pytest.approx(cosine(vectors[i], vectors[j]), abs=1e-5)
    assert np.all(timing.unit_rows(np.zeros((2, 4))) == 0)


def test_neighbours_agree_between_packed_codes_and_cosine(codes):
    packed = timing.pack_codes(codes)
    unit = timing.unit_rows(codes)
    for query in (0, 11):
        found = timing.neighbours_binary(packed, query, topn=5)
        assert query in found
        # ties make the sets differ, the overlap reached does not
        by_bits = sorted((codes[found] & codes[query]).sum(axis=1))
        by_cosine = sorted((codes[timing.neighbours_dense(unit, query, topn=5)] & codes[query]).sum(axis=1))
        assert by_bits == by_cosine


def test_time_call_runs_a_warm_up_and_the_repeats():
    calls = []
    result = timing.time_call(lambda: calls.append(1), repeats=3)
    assert len(calls) == 4
    assert result["repeats"] == 3
    assert 0 <= result["min"] <= result["median"] <= result["max"]
