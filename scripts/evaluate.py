"""Evaluate recommenders on the test window. Run: uv run python scripts/evaluate.py"""

import pandas as pd

from recsys import baselines, data, metrics

SEED = 42
K = 10

users, videos, inter = data.load()
retr, rank, test = data.temporal_split(inter)
history = pd.concat([retr, rank])  # everything before the test cutoff
for name, part in [("retrieval-train", retr), ("ranker-train", rank), ("test", test)]:
    print(f"{name:16s} {len(part):6d} rows  {part.user_id.nunique():4d} users  "
          f"{part.interaction_timestamp.min():%Y-%m-%d} -> {part.interaction_timestamp.max():%Y-%m-%d}")

targets, dropped = data.test_targets(test, history)
cat = data.catalogue(videos, data.CUTOFFS[1])
relevant = {v for t in targets.values() for v in t}
print(f"\nevaluated users: {len(targets)} (dropped {dropped} test users with no relevant unseen video; "
      f"{len(set(targets) - set(history.user_id))} evaluated users have no history)")
print(f"catalogue at test cutoff: {len(cat)} videos; relevant test videos not yet uploaded: "
      f"{len(relevant - set(cat))} of {len(relevant)}")

category = videos.set_index("video_id")["category"].to_dict()
share = metrics.user_share(history, videos["video_id"])
recs = {
    "random": baselines.recommend_random(history, targets, cat, K, SEED),
    "popularity": baselines.recommend_popular(history, targets, cat, K),
}
results = pd.DataFrame({name: metrics.evaluate(r, targets, category, share, len(cat), K) for name, r in recs.items()}).T
print(f"\nseed={SEED}\n{results.round(4).to_string()}")
