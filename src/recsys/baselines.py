"""Non-personalised baselines: most popular (required by the brief) and random (sanity floor)."""

import numpy as np
import pandas as pd

from recsys.data import seen_items


def _unseen(order: list, seen: set, k: int) -> list:
    return [v for v in order if v not in seen][:k]


def most_popular(history: pd.DataFrame, catalogue: list) -> list:
    """Catalogue ranked by interaction count in `history`; ties broken by video id."""
    counts = history["video_id"].value_counts().reindex(catalogue, fill_value=0).sort_index()
    return counts.sort_values(ascending=False, kind="stable").index.tolist()


def recommend_popular(history: pd.DataFrame, users, catalogue: list, k: int) -> dict:
    order, seen = most_popular(history, catalogue), seen_items(history)
    return {u: _unseen(order, seen.get(u, set()), k) for u in users}


def recommend_random(history: pd.DataFrame, users, catalogue: list, k: int, seed: int) -> dict:
    rng, seen = np.random.default_rng(seed), seen_items(history)
    return {u: _unseen(rng.permutation(catalogue).tolist(), seen.get(u, set()), k) for u in users}
