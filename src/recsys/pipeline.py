"""The cascade, trained and applied with the three-way time split: retrieval -> ranking -> reordering."""

import pandas as pd

from recsys import data, ranking, reorder, retrieval


def ranked(f: pd.DataFrame, col: str) -> dict[str, list]:
    """Per user, video ids by `col` descending; ties go to the lower video id."""
    s = f.sort_values(["user_id", col, "video_id"], ascending=[True, False, True], kind="stable")
    return s.groupby("user_id", sort=False)["video_id"].agg(list).to_dict()


def run(users: pd.DataFrame, videos: pd.DataFrame, inter: pd.DataFrame, seed: int, k: int = 10) -> dict:
    retr, rank, test = data.temporal_split(inter)
    t1, t2 = data.CUTOFFS

    # Ranker training data: candidates from a retrieval model fitted on the retrieval window only,
    # features from that window, labels from the ranker window. Retrieval never saw these labels.
    r1 = retrieval.fit(retr, users, videos, t1, seed=seed)
    c1 = ranking.features(retrieval.candidates(r1, sorted(rank["user_id"].unique())), retr, users, videos, t1)
    y1 = ranking.labels(c1, rank)
    model = ranking.train(c1, y1, seed)

    # Test time: refit retrieval on all history before the test cutoff, score with the trained ranker.
    history = pd.concat([retr, rank])
    r2 = retrieval.fit(history, users, videos, t2, seed=seed)
    c2 = ranking.features(retrieval.candidates(r2, users["user_id"]), history, users, videos, t2)
    c2["score"] = ranking.score(model, c2)

    category = videos.set_index("video_id")["category"].to_dict()
    by_score = ranked(c2, "score")
    return {
        "history": history,
        "test": test,
        "retrieval": r2,
        "candidates": c2,
        "model": model,
        "train_rows": len(c1),
        "train_positive_share": float((y1 > 0).mean()),
        "ranked": by_score,
        "feed": {u: reorder.cap_per_category(lst, category, k) for u, lst in by_score.items()},
    }
