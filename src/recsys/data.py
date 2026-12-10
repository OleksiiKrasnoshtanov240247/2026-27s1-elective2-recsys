"""Loading, temporal split and relevance labels."""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"

# Global cutoffs, about 60/20/20 of interactions:
# retrieval-train [Jan 1, Aug 1) | ranker-train [Aug 1, Oct 16) | test [Oct 16, Dec 31].
CUTOFFS = (pd.Timestamp("2025-08-01"), pd.Timestamp("2025-10-16"))
COMPLETE = 0.8  # completion_rate from which a plain view counts as relevant


def load(raw: Path = RAW) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    users = pd.read_csv(raw / "users.csv")
    users["preferred_categories"] = users["preferred_categories"].str.split("|")
    videos = pd.read_csv(raw / "videos.csv", parse_dates=["upload_date"])
    inter = pd.read_csv(raw / "interactions.csv", parse_dates=["interaction_timestamp"])
    # The file is not in time order; a full sort key keeps the order deterministic.
    inter = inter.sort_values(
        ["interaction_timestamp", "user_id", "position_in_session"], kind="stable", ignore_index=True
    )
    return users, videos, inter


def gain(inter: pd.DataFrame) -> np.ndarray:
    """Graded relevance per interaction: 2 = liked or shared, 1 = completed only, 0 = not relevant."""
    strong = (inter["liked"] == 1) | (inter["shared"] == 1)
    return np.where(strong, 2, np.where(inter["completion_rate"] >= COMPLETE, 1, 0))


def temporal_split(inter: pd.DataFrame, cutoffs=CUTOFFS):
    """Retrieval-train, ranker-train and test windows by one global time cutoff each."""
    t = inter["interaction_timestamp"]
    return inter[t < cutoffs[0]], inter[(t >= cutoffs[0]) & (t < cutoffs[1])], inter[t >= cutoffs[1]]


def seen_items(history: pd.DataFrame) -> dict[str, set[str]]:
    return history.groupby("user_id")["video_id"].agg(set).to_dict()


def test_targets(test: pd.DataFrame, history: pd.DataFrame) -> tuple[dict[str, dict[str, int]], int]:
    """Per user {video: best gain in the test window}, without videos the user saw in `history`.

    A feed shows new videos, so rewatches are neither recommended nor counted as hits. Users left
    with no relevant video are dropped from the targets; their number is returned for reporting.
    """
    seen = pd.MultiIndex.from_frame(history[["user_id", "video_id"]])
    t = test.assign(gain=gain(test))
    t = t[~pd.MultiIndex.from_frame(t[["user_id", "video_id"]]).isin(seen)]
    g = t.groupby(["user_id", "video_id"])["gain"].max()
    g = g[g > 0]
    targets = {u: s.droplevel(0).to_dict() for u, s in g.groupby(level=0)}
    return targets, test["user_id"].nunique() - len(targets)


def catalogue(videos: pd.DataFrame, at: pd.Timestamp) -> list[str]:
    """Videos already uploaded at time `at`; later uploads cannot be recommended at that point."""
    return sorted(videos.loc[videos["upload_date"] < at, "video_id"])
