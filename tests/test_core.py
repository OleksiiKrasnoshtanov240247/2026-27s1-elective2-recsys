import math

import pandas as pd
import pytest

from recsys import baselines, data, metrics


def test_ndcg_hand_computed():
    # dcg = 2/log2(3); idcg = 2/log2(2) + 1/log2(3)
    expected = (2 / math.log2(3)) / (2 + 1 / math.log2(3))
    assert metrics.ndcg_at_k(["a", "b", "c"], {"b": 2, "d": 1}, k=3) == pytest.approx(expected)
    assert metrics.ndcg_at_k(["b", "d"], {"b": 2, "d": 1}) == pytest.approx(1.0)


def test_recall_and_diversity():
    assert metrics.recall_at_k(["a", "b", "c"], {"b": 2, "d": 1}, k=3) == 0.5
    assert metrics.diversity(["a", "b", "c"], {"a": "x", "b": "x", "c": "y"}) == pytest.approx(2 / 3)


def _inter(rows):
    df = pd.DataFrame(rows, columns=["user_id", "video_id", "interaction_timestamp", "liked", "shared",
                                     "completion_rate"])
    df["interaction_timestamp"] = pd.to_datetime(df["interaction_timestamp"])
    return df


def test_split_and_targets():
    inter = _inter([
        ("u1", "v1", "2025-03-01", 0, 0, 0.5),  # retrieval-train
        ("u1", "v2", "2025-09-01", 0, 0, 0.5),  # ranker-train
        ("u1", "v1", "2025-11-01", 1, 0, 0.9),  # test, rewatch -> excluded
        ("u1", "v3", "2025-11-02", 0, 0, 0.85),  # test, completed -> gain 1
        ("u1", "v3", "2025-11-03", 1, 0, 0.3),  # same pair again, liked -> best gain 2
        ("u2", "v4", "2025-11-01", 0, 0, 0.1),  # test user with nothing relevant -> dropped
    ])
    retr, rank, test = data.temporal_split(inter)
    assert (len(retr), len(rank), len(test)) == (1, 1, 4)
    targets, dropped = data.test_targets(test, pd.concat([retr, rank]))
    assert targets == {"u1": {"v3": 2}}
    assert dropped == 1


def test_popular_excludes_seen_and_breaks_ties_by_id():
    hist = _inter([("u1", "v2", "2025-01-01", 0, 0, 1), ("u2", "v2", "2025-01-01", 0, 0, 1),
                   ("u2", "v3", "2025-01-01", 0, 0, 1)])
    recs = baselines.recommend_popular(hist, ["u1", "new"], ["v1", "v2", "v3", "v4"], k=3)
    assert recs == {"u1": ["v3", "v1", "v4"], "new": ["v2", "v3", "v1"]}
