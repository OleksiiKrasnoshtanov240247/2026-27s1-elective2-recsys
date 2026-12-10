import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from recsys import ranking, reorder, retrieval


def test_als_recovers_block_structure():
    # Users 0-3 watch items 0-4, users 4-7 watch items 5-9; each user misses one item of their block.
    R = np.zeros((8, 10))
    for u in range(8):
        block = range(5) if u < 4 else range(5, 10)
        for i in block:
            if i != (u % 4) + (0 if u < 4 else 5):
                R[u, i] = 1.0
    X, Y = retrieval.als(csr_matrix(R), factors=2, reg=0.1, alpha=10.0, iters=20, seed=0)
    S = X @ Y.T
    for u in range(8):
        missing = (u % 4) + (0 if u < 4 else 5)
        other_block = range(5, 10) if u < 4 else range(5)
        assert S[u, missing] > max(S[u, j] for j in other_block)


def test_cap_per_category():
    cat = {"a1": "A", "a2": "A", "a3": "A", "a4": "A", "b1": "B", "c1": "C"}
    assert reorder.cap_per_category(["a1", "a2", "a3", "a4", "b1", "c1"], cat, k=5, cap=3) == ["a1", "a2", "a3", "b1", "c1"]
    # Not enough other categories: skipped videos fill the feed in ranked order.
    assert reorder.cap_per_category(["a1", "a2", "a3", "a4", "b1"], cat, k=5, cap=2) == ["a1", "a2", "b1", "a3", "a4"]


def test_labels_take_best_gain_and_zero_for_unwatched():
    cands = pd.DataFrame({"user_id": ["u1", "u1", "u2"], "video_id": ["v1", "v2", "v1"]})
    window = pd.DataFrame({"user_id": ["u1", "u1"], "video_id": ["v1", "v1"], "liked": [0, 1], "shared": [0, 0],
                           "completion_rate": [0.9, 0.1]})
    assert ranking.labels(cands, window).tolist() == [2, 0, 0]


def test_ncf_trains_and_scores_the_catalogue():
    pytest.importorskip("torch")
    from recsys import ncf

    users = pd.DataFrame({"user_id": ["u1", "u2"]})
    videos = pd.DataFrame({"video_id": ["v1", "v2", "v3"], "upload_date": pd.to_datetime(["2025-01-01"] * 3)})
    hist = pd.DataFrame({"user_id": ["u1", "u2"], "video_id": ["v1", "v2"], "liked": [1, 1], "shared": [0, 0],
                         "completion_rate": [1.0, 1.0]})
    _, _, scores, seen = ncf.fit(hist, users, videos, pd.Timestamp("2025-06-01"), epochs=2, seed=0)
    assert scores.shape == (2, 3) and seen.sum() == 2 and np.isfinite(scores).all()
