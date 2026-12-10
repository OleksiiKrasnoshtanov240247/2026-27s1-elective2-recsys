# Assignment brief (project part) and formulas

Source: the "Elective 2" brief (BUas Recommender Systems elective). The study-material sections
(Days 1-5) are summarised only where the project refers to them. The equations were missing from
the online copy; the ones below were restored from screenshots of the original page.

## Project

Build a recommendation system inspired by TikTok. The goal is not to replicate TikTok's
production infrastructure but to understand the core ideas behind modern recommenders: user
modelling, item modelling, behavioural signals, recommendation algorithms, ranking, evaluation.

### Data

Synthetic TikTok-style dataset: `users.csv`, `videos.csv`, `interactions.csv`. Contains user
profiles, video metadata, viewing sessions, interaction histories, engagement signals and
timestamps. Suitable for content-based, collaborative, hybrid and sequential recommendation.

The behavioural patterns were generated from predefined assumptions about preference and
engagement, so results demonstrate methodology, not production performance.

The brief itself does not link the data. The CSVs are in the course study-material repo
(private, BredaUniversityADSAI org):
`BredaUniversityADSAI/Yr3ElectivesStudyMaterial`, folder `RecommenderSystems/project_data/`
(interactions.csv about 4.4 MB, users.csv 29 KB, videos.csv 67 KB, as of commit 2026-11-16).
The same repo holds the textbook PDF (`RecommenderSystems/2016_Book_RecommenderSystems.pdf`) and
the practice notebooks (`RecommenderSystems/self_study/`: collaborative_filtering, content_based;
the hybrid and sequential notebook the brief mentions is not there). The practice notebooks use
MovieLens 20M from Kaggle (grouplens/movielens-20m-dataset), not the project data.

### Final goal

The system generates a **ranked list of videos for a user**. The question is not "will the user
interact with this video?" but "which videos should appear at the top of the feed?".

Because the data is implicit feedback (views, completions, likes, skips), the ranking formulation
follows from its one-class nature (Day 1 §3, Day 2 §5). The system follows the reduced
**retrieval -> ranking -> reordering** pipeline (Day 4 §2):

- candidate generation (e.g. by embedding similarity),
- a ranking model over engagement signals,
- a reordering step that attends to diversity (limiting videos per category is sufficient).

Each stage may be kept simple.

### Evaluation

Primary metrics: **NDCG@10** (are relevant videos near the top) and **Recall@10** (does the system
find the videos the user will engage with). Defined in Day 5 §2. Errors of method to avoid
(Day 5 §4):

- Use a **temporal split** (train on earlier, evaluate on later interactions), not a random one.
- Compare against a **popularity baseline**; popular-item recommendation can score deceptively
  well.
- Report **at least one property beyond accuracy** (coverage, novelty or diversity, Day 5 §3)
  alongside NDCG@10 and Recall@10, so the effect of the reordering step is visible.

Other cut-offs (e.g. Recall@100 for candidate generation) are allowed if justified.

### Deliverables

- A working recommendation model.
- A comparison with a **different type of model architecture** (tip: choose one from a paper).
- An evaluation of its performance.
- A discussion of design choices, including the responsibility considerations of Day 4 §6:
  feedback loops, popularity bias, engagement as a proxy objective.
- Ideally, a simple interactive demo to explore the recommendations.

Study load: about 50 hours (5 days of 8 hours plus self-study). Textbook: Aggarwal (2016),
*Recommender Systems: The Textbook*, chapters 1, 2, 3, 4, 6.1-6.3 and 7.

## Formulas (Day 2)

### User-based neighbourhood prediction (mean-centred)

$$
\hat r_{ui} = \bar r_u + \frac{\sum_{v \in N_k(u,i)} \mathrm{sim}(u,v)\,(r_{vi} - \bar r_v)}
{\sum_{v \in N_k(u,i)} \lvert \mathrm{sim}(u,v) \rvert}
$$

$N_k(u,i)$: the $k$ users most similar to $u$ who have rated item $i$. Similarity: Pearson
correlation over co-rated items (= cosine of mean-centred vectors), discounted when the overlap is
small.

### Biased matrix factorisation

$$
\hat r_{ui} = \mu + b_u + b_i + p_u^\top q_i
$$

$$
\min_{P,Q,b} \sum_{(u,i)\in\mathcal{O}} \left(r_{ui} - \hat r_{ui}\right)^2
+ \lambda\left(\lVert p_u\rVert^2 + \lVert q_i\rVert^2 + b_u^2 + b_i^2\right)
$$

Summed over the observed set $\mathcal{O}$ only; absent entries are not zeros.

### SGD updates

With $e_{ui} = r_{ui} - \hat r_{ui}$ and learning rate $\eta$:

$$
b_u \leftarrow b_u + \eta(e_{ui} - \lambda b_u), \qquad
b_i \leftarrow b_i + \eta(e_{ui} - \lambda b_i)
$$

$$
p_u \leftarrow p_u + \eta(e_{ui}\, q_i - \lambda p_u), \qquad
q_i \leftarrow q_i + \eta(e_{ui}\, p_u - \lambda q_i)
$$

$p_u$ and $q_i$ must be updated from the same old values (keep a copy of $p_u$ before
overwriting it).

## Ranking metrics (standard definitions, not restored from the brief)

The brief's NDCG definition (Day 5 §2) was not captured. Standard form, to be checked against the
study materials:

$$
\mathrm{DCG@}K = \sum_{j=1}^{K} \frac{\mathrm{rel}_j}{\log_2(j+1)}, \qquad
\mathrm{NDCG@}K = \frac{\mathrm{DCG@}K}{\mathrm{IDCG@}K}
$$

$$
\mathrm{Recall@}K = \frac{\lvert \text{relevant} \cap \text{top-}K \rvert}{\lvert \text{relevant} \rvert}
$$

Beyond accuracy (Day 5 §3): coverage = fraction of the catalogue recommended to anyone; novelty =
mean of $-\log_2 p(i)$ over recommended items, with $p(i)$ the item's popularity share in the
training window; diversity = $1 - \text{ILS}$, the mean pairwise dissimilarity within a list.

## Referenced papers

- Hu, Koren & Volinsky (2008), implicit-feedback ALS. doi:10.1109/ICDM.2008.22
- Rendle et al. (2009), BPR. arXiv:1205.2618
- Covington, Adams & Sargin (2016), YouTube DNN / two-tower. doi:10.1145/2959100.2959190
- He et al. (2017), Neural Collaborative Filtering. doi:10.1145/3038912.3052569
- Kang & McAuley (2018), SASRec. doi:10.1109/ICDM.2018.00035
- Sun et al. (2019), BERT4Rec. doi:10.1145/3357384.3357895
- Liu et al. (2022), Monolith. arXiv:2209.07663
- McNee, Riedl & Konstan (2006), "Being accurate is not enough". doi:10.1145/1125451.1125659
- Burke (2002), hybrid recommender survey. doi:10.1023/A:1021240730564
- Herlocker et al. (2004), evaluating CF recommenders. doi:10.1145/963770.963772
- Koren, Bell & Volinsky (2009), matrix factorization techniques. doi:10.1109/MC.2009.263
- Sarwar et al. (2001), item-based CF. doi:10.1145/371920.372071
- Pariser (2011), *The Filter Bubble*. Penguin Press.
