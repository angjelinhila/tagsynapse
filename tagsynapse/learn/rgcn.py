"""Inductive R-GCN encoder + relation-typing head (g_phi). Torch only here.

Encoder: h_i^{l+1} = act( W_self h_i^l + sum_r sum_{j in N_r(i)} (1/c_{i,r}) W_r h_j^l )
with one W_r per message relation and its inverse. A node with no edges is
encoded through W_self alone, which is what makes a brand-new user tag
scorable before it has any relations.

Head: softmax over data.CLASSES from
      [h_s, h_d, |h_s - h_d|, h_s * h_d, lexical_pair_features(6)].
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CLASSES, MESSAGE_RELATIONS


def _norm_adj(src: np.ndarray, dst: np.ndarray, n: int) -> torch.Tensor:
    """Sparse row-normalised adjacency for messages dst <- src (mean over in-neighbours)."""
    idx = torch.tensor(np.vstack([dst, src]), dtype=torch.long)
    vals = torch.ones(len(src), dtype=torch.float32)
    A = torch.sparse_coo_tensor(idx, vals, (n, n)).coalesce()
    deg = torch.sparse.sum(A, dim=1).to_dense().clamp(min=1.0)
    inv = 1.0 / deg[A.indices()[0]]
    return torch.sparse_coo_tensor(A.indices(), A.values() * inv, (n, n)).coalesce()


class RGCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, relations: list[str]):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.rel_lin = nn.ModuleDict({r: nn.Linear(in_dim, out_dim, bias=False) for r in relations})

    def forward(self, H: torch.Tensor, adjs: dict[str, torch.Tensor]) -> torch.Tensor:
        out = self.self_lin(H)
        for r, A in adjs.items():
            if r in self.rel_lin:
                out = out + torch.sparse.mm(A, self.rel_lin[r](H))
        return out


class RelationModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, out: int = 64, lex_dim: int = 6, dropout: float = 0.2):
        super().__init__()
        rels = [r for r in MESSAGE_RELATIONS] + [f"{r}__inv" for r in MESSAGE_RELATIONS]
        self.l1 = RGCNLayer(in_dim, hidden, rels)
        self.l2 = RGCNLayer(hidden, out, rels)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(out * 4 + lex_dim, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, len(CLASSES)))
        self.register_buffer("class_mask", torch.zeros(len(CLASSES)))   # 0 = active, -1e9 = masked
        self.cfg = {"in_dim": in_dim, "hidden": hidden, "out": out, "lex_dim": lex_dim}

    def set_active_classes(self, active: list[int]) -> None:
        mask = torch.full((len(CLASSES),), -1e9)
        mask[active] = 0.0
        self.class_mask.copy_(mask)
        self.cfg["active_classes"] = list(active)

    def encode(self, X: torch.Tensor, adjs: dict[str, torch.Tensor]) -> torch.Tensor:
        H = F.relu(self.l1(X, adjs))
        H = self.drop(H)
        return self.l2(H, adjs)

    def encode_isolated(self, x: torch.Tensor) -> torch.Tensor:
        """A node with no edges: self path only. x: (k, in_dim)."""
        H = F.relu(self.l1.self_lin(x))
        return self.l2.self_lin(H)

    def pair_logits(self, hs: torch.Tensor, hd: torch.Tensor, lex: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([hs, hd, (hs - hd).abs(), hs * hd, lex], dim=1)) + self.class_mask


def build_adjs(edges_by_rel: dict[str, tuple[np.ndarray, np.ndarray]], n: int) -> dict[str, torch.Tensor]:
    adjs = {}
    for r, (s, d) in edges_by_rel.items():
        adjs[r] = _norm_adj(s, d, n)              # messages along r:   dst <- src
        adjs[f"{r}__inv"] = _norm_adj(d, s, n)    # and against it:     src <- dst
    return adjs


def train(model: RelationModel, X: torch.Tensor, adjs: dict, pairs, lex: torch.Tensor, *, epochs: int = 60,
          lr: float = 2e-3, class_weights: torch.Tensor | None = None, log=print) -> list[float]:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    src = torch.tensor(pairs["src"].to_numpy(), dtype=torch.long)
    dst = torch.tensor(pairs["dst"].to_numpy(), dtype=torch.long)
    y = torch.tensor(pairs["label"].to_numpy(), dtype=torch.long)
    w = torch.tensor(pairs["weight"].to_numpy(), dtype=torch.float32)
    losses = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        H = model.encode(X, adjs)
        logits = model.pair_logits(H[src], H[dst], lex)
        loss = (F.cross_entropy(logits, y, weight=class_weights, reduction="none") * w).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss))
        if ep % 10 == 0 or ep == epochs - 1:
            log(f"  epoch {ep:3d}  loss {float(loss):.4f}")
    return losses


@torch.no_grad()
def evaluate(model: RelationModel, H: torch.Tensor, pairs, lex: torch.Tensor) -> dict:
    model.eval()
    src = torch.tensor(pairs["src"].to_numpy(), dtype=torch.long)
    dst = torch.tensor(pairs["dst"].to_numpy(), dtype=torch.long)
    y = pairs["label"].to_numpy()
    pred = model.pair_logits(H[src], H[dst], lex).argmax(dim=1).cpu().numpy()
    report = {"n": int(len(y)), "accuracy": float((pred == y).mean())}
    per = {}
    for ci, cname in enumerate(CLASSES):
        tp = int(((pred == ci) & (y == ci)).sum()); fp = int(((pred == ci) & (y != ci)).sum()); fn = int(((pred != ci) & (y == ci)).sum())
        if tp + fn == 0 and tp + fp == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
        per[cname] = {"support": int((y == ci).sum()), "precision": round(p, 3), "recall": round(r, 3),
                      "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}
    report["per_class"] = per
    f1s = [v["f1"] for v in per.values() if v["support"] > 0]
    report["macro_f1"] = round(float(np.mean(f1s)), 3) if f1s else 0.0
    return report
