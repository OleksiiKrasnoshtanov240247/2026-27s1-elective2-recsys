"""Comparison model: Neural Collaborative Filtering, NeuMF variant (He et al. 2017).

NeuMF adds a GMF branch (element-wise product of user and item embeddings, i.e. matrix
factorisation) to an MLP branch over concatenated embeddings, and learns from implicit feedback
with a log loss over observed pairs and sampled negatives. Needs torch (the "train" group).
shortcut: no GMF/MLP pre-training as in the paper; worth adding only if NCF is close to the cascade.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from recsys import data


class NeuMF(nn.Module):
    def __init__(self, n_users: int, n_items: int, gmf_dim: int = 16, mlp_dim: int = 32):
        super().__init__()
        self.gmf_u, self.gmf_i = nn.Embedding(n_users, gmf_dim), nn.Embedding(n_items, gmf_dim)
        self.mlp_u, self.mlp_i = nn.Embedding(n_users, mlp_dim), nn.Embedding(n_items, mlp_dim)
        self.mlp = nn.Sequential(nn.Linear(2 * mlp_dim, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
        self.out = nn.Linear(gmf_dim + 16, 1)
        for e in (self.gmf_u, self.gmf_i, self.mlp_u, self.mlp_i):
            nn.init.normal_(e.weight, std=0.01)

    def forward(self, u: torch.Tensor, i: torch.Tensor) -> torch.Tensor:
        gmf = self.gmf_u(u) * self.gmf_i(i)
        mlp = self.mlp(torch.cat([self.mlp_u(u), self.mlp_i(i)], dim=1))
        return self.out(torch.cat([gmf, mlp], dim=1)).squeeze(1)


def fit(history: pd.DataFrame, users: pd.DataFrame, videos: pd.DataFrame, cutoff: pd.Timestamp,
        epochs: int = 40, negatives: int = 4, lr: float = 1e-3, batch: int = 1024, seed: int = 0):
    """Train on relevant (gain > 0) pairs before `cutoff`; return (users, items, scores, seen).

    epochs and negatives picked on validation (fit on retrieval-train, NDCG@10 on the ranker window).

    scores is a dense users x items matrix of logits over the catalogue at the cutoff.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    uidx, items = pd.Index(users["user_id"]), pd.Index(data.catalogue(videos, cutoff))
    seen = np.zeros((len(uidx), len(items)), dtype=bool)
    seen[uidx.get_indexer(history["user_id"]), items.get_indexer(history["video_id"])] = True
    pos = history[data.gain(history) > 0][["user_id", "video_id"]].drop_duplicates()
    pu, pi = uidx.get_indexer(pos["user_id"]), items.get_indexer(pos["video_id"])

    model = NeuMF(len(uidx), len(items))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    for _ in range(epochs):
        # Fresh negatives each epoch: random catalogue videos the user never watched (resampled
        # up to three times when the draw hits a watched one; the few left over are kept).
        nu = np.repeat(pu, negatives)
        ni = rng.integers(0, len(items), len(nu))
        for _ in range(3):
            hit = seen[nu, ni]
            ni[hit] = rng.integers(0, len(items), hit.sum())
        u = torch.as_tensor(np.concatenate([pu, nu]))
        i = torch.as_tensor(np.concatenate([pi, ni]))
        y = torch.cat([torch.ones(len(pu)), torch.zeros(len(nu))])
        for b in torch.randperm(len(y)).split(batch):
            opt.zero_grad()
            loss_fn(model(u[b], i[b]), y[b]).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        uu, ii = torch.meshgrid(torch.arange(len(uidx)), torch.arange(len(items)), indexing="ij")
        scores = model(uu.reshape(-1), ii.reshape(-1)).reshape(len(uidx), len(items)).numpy()
    return uidx, items, scores, seen
