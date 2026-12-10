"""Train and evaluate every model on the test window, print the tables, save artefacts for the demo.

Run: uv run python scripts/evaluate.py   (about a minute on a laptop CPU)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from recsys import baselines, data, metrics, ncf, pipeline, ranking, retrieval

SEED = 42
K = 10
OUT = Path(__file__).resolve().parents[1] / "models"

users, videos, inter = data.load()
out = pipeline.run(users, videos, inter, seed=SEED, k=K)
history, test, cands = out["history"], out["test"], out["candidates"]
targets, dropped = data.test_targets(test, history)
cat = data.catalogue(videos, data.CUTOFFS[1])
category = videos.set_index("video_id")["category"].to_dict()
share = metrics.user_share(history, videos["video_id"])
all_users = list(users["user_id"])
cold = set(all_users) - set(history["user_id"])

# Models without a profile for users with no history (ALS, NCF) fall back to popularity for them.
popular = baselines.recommend_popular(history, all_users, cat, K)
src = retrieval.source_lists(out["retrieval"], all_users, 100)
uidx, items, S, seen = ncf.fit(history, users, videos, data.CUTOFFS[1], seed=SEED)
ncf_recs = {u: list(items[retrieval.top_unseen(S[i], ~seen[i], K)]) for i, u in enumerate(uidx)}
models = {
    "Random": baselines.recommend_random(history, all_users, cat, K, SEED),
    "Popularity": popular,
    "ALS only": {u: popular[u] if u in cold else src["als"][u][:K] for u in all_users},
    "Category profile only": {u: src["category"][u][:K] for u in all_users},
    "NCF (He et al. 2017)": {u: popular[u] if u in cold else ncf_recs[u] for u in all_users},
    "Cascade, no reordering": {u: lst[:K] for u, lst in out["ranked"].items()},
    "Cascade + category cap": out["feed"],
}

results = pd.DataFrame({n: metrics.evaluate(r, targets, category, share, len(cat), K) for n, r in models.items()}).T
results[f"hit rate@{K}"] = [np.mean([bool(set(r[u][:K]) & targets[u].keys()) for u in targets]) for r in models.values()]
results = results.drop(columns="users").astype(float)

cand_lists = cands.groupby("user_id")["video_id"].agg(list)
recall_at = lambda lists, n: np.mean([metrics.recall_at_k(lists[u], targets[u], n) for u in targets])
retrieval_table = pd.Series({
    "ALS, top 100": recall_at(src["als"], 100),
    "Category profile, top 100": recall_at(src["category"], 100),
    "Popular, top 100": recall_at(src["popular"], 100),
    f"Merged candidates (mean {cand_lists.str.len().mean():.0f} per user)": recall_at(cand_lists, 10**6),
}, name="recall")

# Which features the ranker relies on: drop in ROC AUC when one feature is shuffled, on test candidates.
test_labels = ranking.labels(cands, test) > 0
X = cands[list(ranking.FEATURES)].astype(float)
imp = permutation_importance(out["model"], X, test_labels, scoring="roc_auc", n_repeats=5, random_state=SEED)
importance = pd.Series(imp.importances_mean, index=list(ranking.FEATURES), name="auc_drop").sort_values(ascending=False)

meta = {
    "seed": SEED, "k": K, "cutoffs": [str(c.date()) for c in data.CUTOFFS],
    "evaluated_users": len(targets), "dropped_users": dropped, "evaluated_without_history": len(set(targets) & cold),
    "catalogue_at_test_cutoff": len(cat), "ranker_train_rows": out["train_rows"],
    "ranker_train_positive_share": round(out["train_positive_share"], 4),
    "recall_ceiling_at_10": float(np.mean([min(K, sum(v in set(cat) for v in t)) / len(t) for t in targets.values()])),
}

print(f"seed={SEED}  evaluated users={len(targets)} (dropped {dropped}, {meta['evaluated_without_history']} without history)")
print(f"\nRetrieval: candidate recall on the test window\n{retrieval_table.round(3).to_string()}")
print(f"\nRanker feature importance (ROC AUC drop when shuffled)\n{importance.round(4).to_string()}")
print(f"\nTest window, K={K}\n{results.round(4).to_string()}")

OUT.mkdir(exist_ok=True)
pd.DataFrame([(n, u, i + 1, v) for n, r in models.items() for u, lst in r.items() for i, v in enumerate(lst)],
             columns=["model", "user_id", "rank", "video_id"]).to_parquet(OUT / "recs.parquet", index=False)
cands.drop(columns=["creator"]).to_parquet(OUT / "candidates.parquet", index=False)
pd.DataFrame([(u, v, g) for u, t in targets.items() for v, g in t.items()],
             columns=["user_id", "video_id", "gain"]).to_parquet(OUT / "targets.parquet", index=False)
results.rename_axis("model").to_csv(OUT / "results.csv")
retrieval_table.rename_axis("source").to_csv(OUT / "retrieval.csv")
importance.rename_axis("feature").to_csv(OUT / "importance.csv")
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print(f"\nartefacts written to {OUT}")
