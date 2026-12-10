"""Ranking: gradient-boosted trees over engagement features score the retrieved candidates.

Model choice, made on a validation that mirrors test time (ranker trained at 1 Jun with labels to
1 Aug, applied at 1 Aug with labels to 16 Oct; the test window untouched), NDCG@10:
    category-share heuristic (sort by cat_share, ties by popularity)   0.066
    logistic regression, all features                                   0.056
    boosted trees, 7 features, monotonic in cat_share/als/in_pref       0.068  <- used
The data's signal is mostly "which categories does this user watch"; a linear score lets weaker
signals pull videos from weaker categories up, while trees can keep the category order and use
the other features to sort within it. The monotonic constraints keep that order stable when
histories grow between the training and the test cutoff.
"""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from recsys import data

# (feature, monotonic constraint): +1 = score may only rise with the feature, 0 = free.
FEATURES = {
    "cat_share": 1,
    "pop": 0,
    "als": 1,
    "in_pref": 1,
    "video_age_days": 0,
    "video_completion": 0,
    "user_cat_completion": 0,
}


def features(cands: pd.DataFrame, history: pd.DataFrame, users: pd.DataFrame, videos: pd.DataFrame,
             cutoff: pd.Timestamp) -> pd.DataFrame:
    """Candidates plus ranking features. Every statistic comes from `history`, i.e. before `cutoff`.

    Computes more than the model uses so the demo can show it. Missing values stay NaN (a new video
    has no completion history); the trees route NaN to whichever side fits best.
    """
    v = videos.set_index("video_id")
    h = history.assign(category=history["video_id"].map(v["category"]),
                       creator=history["video_id"].map(v["creator_id"]))
    f = cands.assign(
        category=cands["video_id"].map(v["category"]),
        creator=cands["video_id"].map(v["creator_id"]),
        video_length=cands["video_id"].map(v["video_length"]),
        video_age_days=(cutoff - cands["video_id"].map(v["upload_date"])).dt.days,
    )
    pref = users.set_index("user_id")["preferred_categories"]
    f["in_pref"] = [c in pref[u] for u, c in zip(f["user_id"], f["category"])]
    user = h.groupby("user_id").agg(user_n=("video_id", "size"), user_completion=("completion_rate", "mean"),
                                    user_like_rate=("liked", "mean"))
    ucat = h.groupby(["user_id", "category"]).agg(user_cat_n=("video_id", "size"),
                                                   user_cat_completion=("completion_rate", "mean"))
    vid = h.groupby("video_id").agg(video_completion=("completion_rate", "mean"), video_like_rate=("liked", "mean"))
    creator = h.groupby(["user_id", "creator"]).size().rename("creator_n")
    f = (f.join(user, on="user_id").join(ucat, on=["user_id", "category"]).join(vid, on="video_id")
         .join(creator, on=["user_id", "creator"]))
    counts = ["user_n", "user_cat_n", "creator_n"]
    f[counts] = f[counts].fillna(0)
    return f


def labels(cands: pd.DataFrame, window: pd.DataFrame) -> pd.Series:
    """Best gain (0, 1 or 2) each candidate got in `window`; 0 if the user never watched it there."""
    g = window.assign(gain=data.gain(window)).groupby(["user_id", "video_id"])["gain"].max()
    return cands.join(g, on=["user_id", "video_id"])["gain"].fillna(0)


def train(f: pd.DataFrame, y: pd.Series, seed: int) -> HistGradientBoostingClassifier:
    """Fit P(relevant | features), relevant = gain > 0 in the label window."""
    model = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=300, max_leaf_nodes=15, min_samples_leaf=100,
        monotonic_cst=list(FEATURES.values()), early_stopping=True, random_state=seed,
    )
    return model.fit(f[list(FEATURES)].astype(float), (y > 0).astype(int))


def score(model: HistGradientBoostingClassifier, f: pd.DataFrame):
    return model.predict_proba(f[list(FEATURES)].astype(float))[:, 1]
