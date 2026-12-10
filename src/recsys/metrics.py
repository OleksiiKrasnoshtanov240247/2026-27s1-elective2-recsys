"""Ranking metrics (NDCG, Recall) and beyond-accuracy properties (coverage, novelty, diversity)."""

import numpy as np
import pandas as pd


def dcg(gains) -> float:
    return float(sum(g / np.log2(j + 2) for j, g in enumerate(gains)))


def ndcg_at_k(ranked: list, target: dict, k: int = 10) -> float:
    ideal = dcg(sorted(target.values(), reverse=True)[:k])
    return dcg([target.get(v, 0) for v in ranked[:k]]) / ideal


def recall_at_k(ranked: list, target: dict, k: int = 10) -> float:
    return len(set(ranked[:k]) & target.keys()) / len(target)


def diversity(ranked: list, category: dict, k: int = 10) -> float:
    """1 - intra-list similarity, with similarity 1 for two videos of the same category, else 0."""
    cats = [category[v] for v in ranked[:k]]
    n = len(cats)
    if n < 2:
        return float("nan")  # undefined for fewer than two videos; evaluate() skips it
    same = sum(cats[a] == cats[b] for a in range(n) for b in range(a + 1, n))
    return 1 - same / (n * (n - 1) / 2)


def user_share(history: pd.DataFrame, video_ids) -> dict[str, float]:
    """Fraction of training users who interacted with each video, +1 smoothed so unseen videos are finite."""
    n = history.groupby("video_id")["user_id"].nunique().reindex(video_ids, fill_value=0)
    return ((n + 1) / (history["user_id"].nunique() + 1)).to_dict()


def evaluate(recs: dict, targets: dict, category: dict, share: dict, n_catalogue: int, k: int = 10) -> dict:
    """Mean metrics over the users in `targets` (users with at least one relevant test video).

    NDCG uses the graded gains in `targets`; the binary variant treats every relevant video as 1.
    Novelty is the mean -log2 of `share` over recommended videos (Day 5 section 3).
    """
    users = list(targets)
    top = [recs[u][:k] for u in users]
    binary = [dict.fromkeys(targets[u], 1) for u in users]
    return {
        f"NDCG@{k}": np.mean([ndcg_at_k(r, targets[u], k) for r, u in zip(top, users)]),
        f"NDCG@{k} binary": np.mean([ndcg_at_k(r, b, k) for r, b in zip(top, binary)]),
        f"Recall@{k}": np.mean([recall_at_k(r, targets[u], k) for r, u in zip(top, users)]),
        f"coverage@{k}": len({v for r in top for v in r}) / n_catalogue,
        f"novelty@{k}": np.mean([-np.log2(share[v]) for r in top for v in r]),
        f"diversity@{k}": np.nanmean([diversity(r, category, k) for r in top]),
        "users": len(users),
    }
