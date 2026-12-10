"""Demo: explore the feed the recommender would have shown each user on 16 October 2025.

Serves the artefacts written by `uv run python scripts/evaluate.py`; it never trains.
Run: uv run streamlit run app/app.py
"""

import json
from pathlib import Path

import altair as alt  # ships with streamlit
import pandas as pd
import streamlit as st

from recsys import data, metrics

MODELS = Path(__file__).resolve().parents[1] / "models"
FINAL, UNCAPPED = "Cascade + category cap", "Cascade, no reordering"
OUTCOME = {2: "liked / shared", 1: "watched 80%+"}


def hbar(s: pd.Series, title: str) -> None:
    """Horizontal bars in data order with full labels (st.bar_chart truncates long ones)."""
    d = s.rename("value").rename_axis("name").reset_index()
    st.altair_chart(alt.Chart(d).mark_bar().encode(
        x=alt.X("value", title=title),
        y=alt.Y("name", sort=None, title=None, axis=alt.Axis(labelLimit=0)),
        tooltip=["name", alt.Tooltip("value", format=".3f")],
    ), width="stretch", alt=f"Bar chart: {title}")

st.set_page_config(page_title="Short-video recommender", layout="wide")

if not (MODELS / "meta.json").exists():
    st.error("No artefacts found. Run `uv run python scripts/evaluate.py` first; it writes them to models/.")
    st.stop()


@st.cache_data
def load():
    users, videos, inter = data.load()
    read = lambda name: pd.read_parquet(MODELS / name)
    csv = lambda name: pd.read_csv(MODELS / name, index_col=0)
    return (users, videos, inter, read("recs.parquet"), read("candidates.parquet"), read("targets.parquet"),
            csv("results.csv"), csv("retrieval.csv"), csv("importance.csv"), json.loads((MODELS / "meta.json").read_text()))


users, videos, inter, recs, cands, targets, results, retrieval_recall, importance, meta = load()
cutoff = data.CUTOFFS[1]
history = inter[inter["interaction_timestamp"] < cutoff]
vinfo = videos.set_index("video_id")
target = {u: dict(zip(g["video_id"], g["gain"])) for u, g in targets.groupby("user_id")}
category = vinfo["category"].to_dict()

# ---- sidebar ---------------------------------------------------------------------------------
st.sidebar.header("Pick a user")
scope = st.sidebar.segmented_control("Show", ["Active after cutoff", "All users"], default="Active after cutoff")
pool = sorted(target) if scope != "All users" else sorted(users["user_id"])
uinfo = users.set_index("user_id")
user = st.sidebar.selectbox(
    f"User ({len(pool)})", pool,
    format_func=lambda u: f"{u} · {uinfo.at[u, 'activity_level']} activity · {', '.join(uinfo.at[u, 'preferred_categories'])}",
)
capped = st.sidebar.toggle("Diversity reordering (max 3 per category)", value=True)
st.sidebar.caption(
    "The models only saw interactions before 16 Oct 2025. The *outcome* column shows what the user "
    "actually did with a video afterwards (16 Oct to 31 Dec)."
)

hits = target.get(user, {})
uhist = history[history["user_id"] == user]
model = FINAL if capped else UNCAPPED


def feed_table(model_name: str) -> pd.DataFrame:
    r = recs[(recs["model"] == model_name) & (recs["user_id"] == user)].sort_values("rank")
    v = vinfo.loc[r["video_id"]]
    return pd.DataFrame({
        "#": r["rank"].to_numpy(), "category": v["category"].to_numpy(), "video": r["video_id"].to_numpy(),
        "length (s)": v["video_length"].to_numpy(), "creator": v["creator_id"].to_numpy(),
        "outcome": [OUTCOME.get(hits.get(x), "") for x in r["video_id"]],
    })


def user_scores(lst: list) -> str:
    if not hits:
        return "no relevant activity after the cutoff, so no score"
    return f"NDCG@10 {metrics.ndcg_at_k(lst, hits):.2f} · {len(set(lst) & hits.keys())} of {len(hits)} relevant videos found"


# ---- header ----------------------------------------------------------------------------------
st.title("What would the feed show on 16 October 2025?")
feed = feed_table(model)
c = st.columns(4)
c[0].metric("Preferred categories", len(uinfo.at[user, "preferred_categories"]),
            help=", ".join(uinfo.at[user, "preferred_categories"]))
c[1].metric("Videos watched before the cutoff", len(uhist))
c[2].metric("Hits in this feed", f"{(feed['outcome'] != '').sum()} / {len(feed)}")
c[3].metric("Relevant videos after the cutoff", len(hits))

tab_feed, tab_built, tab_compare, tab_eval, tab_about = st.tabs(
    ["Feed", "How it was built", "Compare models", "Evaluation", "About"])

# ---- feed ------------------------------------------------------------------------------------
with tab_feed:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader(f"Top 10, {'with' if capped else 'without'} the category cap")
        st.caption(user_scores(feed["video"].tolist()))
        st.dataframe(feed, hide_index=True, width="stretch",
                     column_config={"outcome": st.column_config.TextColumn(width="medium")})
    with right:
        st.subheader("Category mix")
        mix = pd.DataFrame({
            "history": uhist["video_id"].map(category).value_counts(normalize=True),
            "feed": feed["category"].value_counts(normalize=True),
        }).fillna(0).sort_values("history", ascending=False)
        st.bar_chart(mix, horizontal=True, stack=False, sort=False, x_label="", y_label="share of videos")
        st.caption("Without the cap the feed piles into the user's top categories; with it no category "
                   "takes more than 3 of 10 slots. Toggle it in the sidebar.")
    st.subheader("Last 10 videos watched before the cutoff")
    last = uhist.tail(10).iloc[::-1]
    st.dataframe(pd.DataFrame({
        "when": last["interaction_timestamp"].dt.strftime("%d %b %H:%M"), "category": last["video_id"].map(category),
        "completion": last["completion_rate"], "liked": last["liked"].astype(bool),
    }), hide_index=True, width="stretch")

# ---- how it was built ------------------------------------------------------------------------
with tab_built:
    uc = cands[cands["user_id"] == user].sort_values(["score", "video_id"], ascending=[False, True])
    s = st.columns(4)
    s[0].metric("Catalogue at cutoff", meta["catalogue_at_test_cutoff"])
    s[1].metric("Retrieved candidates", len(uc))
    s[2].metric("Scored by the ranker", len(uc))
    s[3].metric("Shown", len(feed))
    st.markdown(
        "**Retrieval** merges three sources: implicit ALS embeddings (Hu et al. 2008), the user's category "
        "profile (share of views per category, pulled towards the listed preferences), and popular videos. "
        "**Ranking** is a gradient-boosted model that predicts the chance of a like, share or 80% watch. "
        "**Reordering** walks down the ranked list and caps each category at 3."
    )
    srcs = uc[["src_als", "src_category", "src_popular"]].rename(columns=lambda x: x[4:].replace("als", "ALS"))
    st.caption("Candidates per source (a video can come from several): "
               + ", ".join(f"{k} {int(v)}" for k, v in srcs.sum().items()))
    top = uc.head(30)
    st.dataframe(pd.DataFrame({
        "video": top["video_id"], "category": top["category"],
        "sources": [" + ".join(k for k, on in row.items() if on) for _, row in srcs.loc[top.index].iterrows()],
        "ALS score": top["als"].round(3), "category share": top["cat_share"].round(3), "preferred": top["in_pref"],
        "ranker score": top["score"].round(4), "outcome": [OUTCOME.get(hits.get(x), "") for x in top["video_id"]],
    }), hide_index=True, width="stretch")
    st.caption("Top 30 of this user's candidates by ranker score, before reordering.")
    a, b = st.columns(2, gap="large")
    with a:
        st.subheader("What the ranker relies on")
        hbar(importance["auc_drop"], "drop in ROC AUC when shuffled")
    with b:
        st.subheader("Retrieval recall (all test users)")
        st.dataframe(retrieval_recall.round(3), width="stretch")
        st.caption("Share of each user's relevant test videos that a source finds. The ranker can only "
                   "reorder what retrieval found, so the merged recall caps everything downstream.")

# ---- compare models --------------------------------------------------------------------------
with tab_compare:
    names = list(results.index)
    chosen = st.multiselect("Models", names, default=[FINAL, UNCAPPED, "NCF (He et al. 2017)", "Popularity"])
    for col, name in zip(st.columns(max(len(chosen), 1)), chosen):
        with col:
            t = feed_table(name)
            st.markdown(f"**{name}**")
            st.caption(user_scores(t["video"].tolist()))
            st.dataframe(t[["#", "category", "outcome"]], hide_index=True, width="stretch",
                         column_config={"#": st.column_config.NumberColumn(width=40),
                                        "outcome": st.column_config.TextColumn(width="medium")})

# ---- evaluation ------------------------------------------------------------------------------
with tab_eval:
    st.subheader("Test window, 16 Oct to 31 Dec 2025")
    st.caption(f"{meta['evaluated_users']} users with at least one relevant new video "
               f"({meta['dropped_users']} without one are excluded; {meta['evaluated_without_history']} have no "
               f"history). No model can exceed Recall@10 {meta['recall_ceiling_at_10']:.2f}: some relevant "
               "videos were uploaded after the cutoff. Seed " + str(meta["seed"]) + ".")
    st.dataframe(results.style.format("{:.3f}"), width="stretch")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("**NDCG@10** (accuracy, position-weighted)")
        hbar(results["NDCG@10"], "NDCG@10")
    with b:
        st.markdown("**Diversity@10** (1 − share of same-category pairs in a list)")
        hbar(results["diversity@10"], "diversity@10")
    st.markdown(
        "- Every personalised model scores about four times popularity, which is weak here because "
        "popularity in this dataset is flat.\n"
        "- The plain category profile is the most accurate single method: the synthetic users mostly pick "
        "videos by category. The learned ranker and NCF do not beat it.\n"
        "- The category cap trades accuracy for diversity: diversity roughly doubles, NDCG@10 drops by about "
        "a quarter. Offline metrics only reward what users did under the old system, so they cannot credit "
        "a good video from a category the user had not explored."
    )

# ---- about -----------------------------------------------------------------------------------
with tab_about:
    st.markdown(f"""
**Data.** A synthetic TikTok-style dataset: 500 users, 1,000 videos, 54,485 interactions in 2025. Behaviour was
generated from rules, so results show the method, not real-world performance.

**Split.** Three windows in time: retrieval-train (to 31 Jul), ranker-train (1 Aug to 15 Oct), test (from 16 Oct).
The ranker learns from labels the retrieval model never saw. Cutoffs: {', '.join(meta['cutoffs'])}.

**Relevance.** A like or share counts 2, watching at least 80% counts 1. Videos a user already watched are never
recommended and never count as hits.

**Comparison model.** NCF / NeuMF (He et al. 2017): matrix factorisation and an MLP over user and video embeddings,
trained on the same history.

**Responsibility.** A feed tuned on engagement narrows what users see (feedback loops), favours what is already
popular (popularity bias), and optimises a proxy (likes and watch time) rather than what users value. The coverage,
novelty and diversity columns measure these effects; the category cap is the counterweight.
""")
