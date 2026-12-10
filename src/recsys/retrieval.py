"""Candidate generation: implicit ALS (Hu, Koren & Volinsky 2008), a category profile, popular videos.

Everything is fitted on the interactions before one cutoff. At 500 users x ~900 videos all score
matrices fit in memory as dense arrays, so there is no approximate nearest-neighbour search.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from recsys import data


def als(R: csr_matrix, factors: int, reg: float, alpha: float, iters: int, seed: int):
    """Implicit-feedback ALS. R holds engagement strength r_ui > 0 for observed pairs.

    Preference p_ui = 1 where observed, else 0; confidence c_ui = 1 + alpha * r_ui. Each half-step
    solves x_u = (Y'Y + Y'(C_u - I)Y + reg I)^-1 Y' C_u p_u exactly (Hu et al. eq. 4).
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.01, (R.shape[0], factors))
    Y = rng.normal(0, 0.01, (R.shape[1], factors))
    Rt = R.T.tocsr()
    for _ in range(iters):
        X = _als_step(R, Y, reg, alpha)
        Y = _als_step(Rt, X, reg, alpha)
    return X, Y


def _als_step(R: csr_matrix, Y: np.ndarray, reg: float, alpha: float) -> np.ndarray:
    YtY = Y.T @ Y + reg * np.eye(Y.shape[1])
    out = np.zeros((R.shape[0], Y.shape[1]))
    for u in range(R.shape[0]):
        lo, hi = R.indptr[u], R.indptr[u + 1]
        if lo == hi:
            continue  # no history: zero vector, scores 0
        Yu, c = Y[R.indices[lo:hi]], 1 + alpha * R.data[lo:hi]
        out[u] = np.linalg.solve(YtY + (Yu.T * (c - 1)) @ Yu, Yu.T @ c)
    return out


@dataclass
class Retrieval:
    """Score matrices at one cutoff; rows follow `users`, columns follow `items`."""

    users: pd.Index  # user ids
    items: pd.Index  # catalogue video ids at the cutoff, sorted
    als: np.ndarray  # ALS preference score
    cat: np.ndarray  # user's smoothed share of views in the video's category
    pop: np.ndarray  # per item: number of users who watched it before the cutoff
    seen: np.ndarray  # bool: watched before the cutoff


def strength(inter: pd.DataFrame) -> pd.Series:
    """Engagement strength per (user, video): completion plus like plus share, summed over views."""
    s = inter["completion_rate"] + inter["liked"] + inter["shared"]
    return s.groupby([inter["user_id"], inter["video_id"]]).sum()


def fit(history: pd.DataFrame, users: pd.DataFrame, videos: pd.DataFrame, cutoff: pd.Timestamp,
        factors: int = 12, reg: float = 10.0, alpha: float = 5.0, iters: int = 15, beta: float = 5.0,
        seed: int = 0) -> Retrieval:
    # Defaults picked on validation (fit on retrieval-train, Recall@100 on ranker-train), never on test.
    # Few factors win: the data has roughly one dimension per category.
    uidx = pd.Index(users["user_id"])
    items = pd.Index(data.catalogue(videos, cutoff))
    s = strength(history)
    R = csr_matrix(
        (s.to_numpy(), (uidx.get_indexer(s.index.get_level_values(0)), items.get_indexer(s.index.get_level_values(1)))),
        shape=(len(uidx), len(items)),
    )
    X, Y = als(R, factors, reg, alpha, iters, seed)
    seen = R.toarray() > 0

    # Category profile: share of the user's views per category, pulled towards the categories the user
    # listed as preferred (beta pseudo-views spread over them). Users without history get their list.
    vcat = videos.set_index("video_id")["category"]
    cats = sorted(vcat.unique())
    counts = pd.crosstab(history["user_id"], history["video_id"].map(vcat)).reindex(index=uidx, columns=cats, fill_value=0)
    pref = users.set_index("user_id")["preferred_categories"].reindex(uidx)
    prior = np.array([[c in p for c in cats] for p in pref], dtype=float)
    prior *= beta / prior.sum(axis=1, keepdims=True)
    profile = (counts.to_numpy() + prior) / (counts.to_numpy().sum(axis=1, keepdims=True) + beta)
    cat = profile[:, pd.Index(cats).get_indexer(vcat.reindex(items))]

    return Retrieval(uidx, items, X @ Y.T, cat, seen.sum(axis=0), seen)


def top_unseen(scores: np.ndarray, unseen: np.ndarray, n: int) -> np.ndarray:
    """Indices of the n highest-scoring unseen items; stable sort so ties go to the lower video id."""
    order = np.argsort(-scores, kind="stable")
    return order[unseen[order]][:n]


def source_lists(r: Retrieval, user_ids, n: int) -> dict[str, dict]:
    """Top-n unseen videos per user from each source separately (for Recall@n per source)."""
    pop_tiebreak = r.pop / max(r.pop.max(), 1) * 1e-6
    out = {"als": {}, "category": {}, "popular": {}}
    for u in user_ids:
        i = r.users.get_loc(u)
        unseen = ~r.seen[i]
        # A user without history has an all-zero ALS row, so ALS has nothing to offer them.
        out["als"][u] = list(r.items[top_unseen(r.als[i], unseen, n)]) if r.seen[i].any() else []
        out["category"][u] = list(r.items[top_unseen(r.cat[i] + pop_tiebreak, unseen, n)])
        out["popular"][u] = list(r.items[top_unseen(r.pop.astype(float), unseen, n)])
    return out


def candidates(r: Retrieval, user_ids, n_als: int = 200, n_cat: int = 150, n_pop: int = 30) -> pd.DataFrame:
    """Union of the three sources per user, with the retrieval scores the ranker uses as features."""
    sizes = {"als": n_als, "category": n_cat, "popular": n_pop}
    lists = source_lists(r, user_ids, max(sizes.values()))
    frames = []
    for u in user_ids:
        picked = {src: set(lists[src][u][:n]) for src, n in sizes.items()}
        vids = sorted(set().union(*picked.values()))
        i, j = r.users.get_loc(u), r.items.get_indexer(vids)
        frames.append(pd.DataFrame({
            "user_id": u, "video_id": vids, "als": r.als[i, j], "cat_share": r.cat[i, j], "pop": r.pop[j],
            **{f"src_{src}": [v in picked[src] for v in vids] for src in sizes},
        }))
    return pd.concat(frames, ignore_index=True)
