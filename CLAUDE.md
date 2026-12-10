# Recommender Systems elective (BUas, Elective 2): TikTok-style recommender

Individual project. Hand-in target: **Monday 2026-12-14**. Priority order: working, deployed demo
first, then evaluation and report, then extra reading.

The full assignment text, with the formulas the online version lost, is in `docs/brief.md`.
Read it before designing anything.

## What has to exist at hand-in

1. A recommender that returns a **ranked list of videos per user**, built as the three-stage
   cascade from the brief (Day 4, Section 2):
   - **Retrieval**: a few hundred candidates by embedding similarity (implicit MF / BPR /
     two-tower / content embeddings; several sources can be merged).
   - **Ranking**: a model over engagement signals that scores the candidates.
   - **Reordering**: diversity-aware; a cap on videos per category is enough.
2. A comparison with a **different model architecture, taken from a paper** (candidates:
   SASRec, Kang & McAuley 2018, if the data has sequential structure; otherwise NCF, He et al.
   2017, or a two-tower model).
3. Evaluation:
   - **NDCG@10 and Recall@10** are required. Other cut-offs only with a justification
     (e.g. Recall@100 for the retrieval stage).
   - **Temporal split**: train on earlier interactions, evaluate on later ones. Never random.
   - **Popularity baseline**, always reported.
   - **At least one beyond-accuracy metric** (coverage, novelty, or diversity = 1 - ILS) to show
     what the reordering step does.
4. A discussion of design choices that covers **feedback loops, popularity bias, and engagement
   as a proxy objective** (Day 4, Section 6).
5. An interactive demo, hosted on the uni Portainer server (Docker; RTX 6000 Ada, 48 GB) or on
   Alex's personal AWS account.

## Data

Synthetic TikTok-style dataset, implicit feedback only (views, completions, likes, skips, with
timestamps). Alex places the files by hand:

- `data/raw/users.csv`
- `data/raw/videos.csv`
- `data/raw/interactions.csv`

`data/raw/` is read-only input and git-ignored. Derived files go to `data/processed/`
(parquet), trained artefacts to `models/`. Both are git-ignored and must be rebuildable from code.

Before writing any modelling code, profile the three files (schemas, row counts, time range,
interactions per user/video, category distribution) and report what is there. Do not assume
column names.

## Decisions to make explicitly (and record in the report)

- **Definition of relevance** for NDCG/Recall (like? completion? watch-ratio threshold?), and
  whether NDCG uses graded gains. This moves the metrics more than any model choice.
- **Split**: one global time cutoff vs. per-user leave-last-out. A global cutoff is closer to the
  brief but produces users/videos unseen in training; decide how they are handled.
- The split is **three-way in time**: retrieval-train window -> ranker-train window -> test.
  The ranker must not learn from labels that the retrieval model was fitted on.

## Bug sources to guard against

- Leakage: popularity counts, item statistics, user profiles and encoders fitted on the
  training window only. Never on the full data.
- Already-seen items must be excluded from candidates unless rewatches count as relevant.
- Retrieval recall caps everything downstream: always report Recall@N of the candidate set next
  to the final metrics.
- Users with no relevant item in the test window must be excluded from metric averages (and the
  count reported), not scored as zero silently.
- Ties in scores: sort deterministically (stable sort plus item id) so metrics are reproducible.
- Set and log random seeds for every stochastic step.

## Layout

```
data/raw/          input CSVs (hand-placed, git-ignored); ml-latest-small/ is MovieLens for
                   the self-study notebooks only, never used by the project
data/processed/    derived parquet (git-ignored)
models/            trained artefacts (git-ignored)
src/recsys/        library code: data loading, split, retrieval, ranking, reordering, metrics
scripts/           runnable entry points (evaluate.py prints the results table)
tests/             pytest
app/               demo (Streamlit is the default choice unless decided otherwise)
notebooks/         analysis notebooks on the project data, with charts and plain-language notes,
                   numbered in reading order (01_data_exploration, 02_split_and_baselines, ...).
                   They import from src/recsys and must run top to bottom with Run All.
personal/          Alex's own self-study material (course practice notebooks). Do not touch.
docs/brief.md      assignment text and formulas
```

Pipeline logic lives in `src/recsys/`; the demo and any scripts import from it rather than
duplicating it. The demo should serve precomputed artefacts and not retrain on start-up.

## Environment and conventions

- Windows, PowerShell 7, JetBrains IDEs. Shell commands in PowerShell syntax.
- Python 3.12 via **uv**: `uv sync`, `uv add <pkg>`, `uv run <cmd>`. Never pip.
- Before using a library API (implicit, lightgbm, torch, streamlit, ...), check its current
  docs (context7 MCP is available). The `implicit` package has a history of Windows build issues;
  check before depending on it, and fall back to a NumPy/PyTorch BPR or ALS if needed.
- Simple, direct code. No speculative abstraction. Comment the design rationale, not the
  obvious.
- For changes touching more than two files, propose the plan first.
- Do not create README or summary documents unless asked.
- GitHub via `gh`. Do not create or push to a remote without being asked.
