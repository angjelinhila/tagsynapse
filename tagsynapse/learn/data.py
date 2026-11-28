"""Training pairs from the typed ontology (no torch here)."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

# Relations the head can predict. "none" = no ontological relation.
CLASSES = ["none", "is_a", "aspect_of", "associated", "part_of", "instance_of", "member_of", "equivalent"]
CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}
# Relations the encoder passes messages along (plus their inverses and a self loop).
MESSAGE_RELATIONS = ["is_a", "aspect_of", "associated", "part_of", "instance_of", "member_of", "equivalent",
                     "broader_unclassified", "has_version"]
EXCLUDED_FROM_TRAINING = {"broader_unclassified", "narrower_unclassified"}   # these are what we predict


def node_index(nodes_df: pd.DataFrame) -> dict[str, int]:
    return {str(n): i for i, n in enumerate(nodes_df["node_id"].astype(str))}


def message_edges(edges_df: pd.DataFrame, idx: dict[str, int]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{relation: (src_rows, dst_rows)} for every message relation present."""
    out = {}
    for rel in MESSAGE_RELATIONS:
        e = edges_df[(edges_df["relation"] == rel) & (edges_df["layer"] == "shared")]
        s = [idx[x] for x in e["src_id"].astype(str) if x in idx]
        d = [idx[x] for x in e["dst_id"].astype(str) if x in idx]
        n = min(len(s), len(d))
        if n:
            out[rel] = (np.array(s[:n], dtype="int64"), np.array(d[:n], dtype="int64"))
    return out


def training_pairs(nodes_df: pd.DataFrame, edges_df: pd.DataFrame, idx: dict[str, int], X: np.ndarray,
                   assertions: pd.DataFrame | None = None, *, neg_per_pos: int = 1, hard_neg_k: int = 20,
                   user_weight: float = 3.0, seed: int = 42) -> pd.DataFrame:
    """Rows: src, dst, label (class index), weight.

    Positives: every shared typed edge whose relation is a CLASS (excluding the
    unclassified placeholders), plus accepted user assertions (weighted up).
    Negatives ("none"): accepted-refusals from the assertion log (weight up), one
    random tail per positive among nodes of the same type, and one hard negative
    per positive: a text-nearest neighbour of the source that is NOT connected.
    """
    rng = random.Random(seed)
    rows = []
    connected: set[tuple[int, int]] = set()
    e = edges_df[(edges_df["layer"] == "shared") & (~edges_df["relation"].isin(EXCLUDED_FROM_TRAINING))]
    for r in e.itertuples(index=False):
        s, d = idx.get(str(r.src_id)), idx.get(str(r.dst_id))
        if s is None or d is None or r.relation not in CLASS_IDX:
            continue
        w = user_weight if str(r.provenance).startswith("user:") else 1.0
        rows.append((s, d, CLASS_IDX[r.relation], w))
        connected.add((s, d)); connected.add((d, s))
    # unclassified edges are still "connected" for negative sampling purposes
    for r in edges_df[edges_df["relation"].isin(EXCLUDED_FROM_TRAINING)].itertuples(index=False):
        s, d = idx.get(str(r.src_id)), idx.get(str(r.dst_id))
        if s is not None and d is not None:
            connected.add((s, d)); connected.add((d, s))

    if assertions is not None and not assertions.empty:
        for r in assertions.itertuples(index=False):
            s, d = idx.get(str(r.src_id)), idx.get(str(r.dst_id))
            if s is None or d is None:
                continue
            if not bool(r.accepted) and str(r.relation) in CLASS_IDX:
                rows.append((s, d, CLASS_IDX["none"], user_weight))   # a refusal is a labelled negative

    types = nodes_df["node_type"].astype(str).to_numpy()
    by_type = {t: np.where(types == t)[0] for t in np.unique(types)}
    pos = [r for r in rows if r[2] != CLASS_IDX["none"]]

    # random negatives
    for s, d, _, _ in pos:
        pool = by_type.get(types[d], np.arange(len(types)))
        for _ in range(neg_per_pos):
            for _try in range(10):
                cand = int(pool[rng.randrange(len(pool))])
                if cand != s and (s, cand) not in connected:
                    rows.append((s, cand, CLASS_IDX["none"], 1.0)); break

    # hard negatives: nearest text neighbours not connected (blocked cosine over positives' sources)
    if hard_neg_k and len(pos):
        src_rows = np.array(sorted({s for s, _, _, _ in pos}), dtype="int64")
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        for start in range(0, len(src_rows), 512):          # 512 x 50k floats ~ 100 MB per block
            block = src_rows[start:start + 512]
            sims = Xn[block] @ Xn.T
            top = np.argpartition(-sims, hard_neg_k + 1, axis=1)[:, :hard_neg_k + 1]
            for i, s in enumerate(block):
                for cand in top[i]:
                    cand = int(cand)
                    if cand != s and (s, cand) not in connected:
                        rows.append((int(s), cand, CLASS_IDX["none"], 1.0)); break
    return pd.DataFrame(rows, columns=["src", "dst", "label", "weight"])


def stratified_split(pairs: pd.DataFrame, holdout: float = 0.15, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    test_mask = np.zeros(len(pairs), dtype=bool)
    for lab, grp in pairs.groupby("label").groups.items():
        g = np.array(list(grp))
        k = int(round(len(g) * holdout))
        if k:
            test_mask[rng.choice(g, size=k, replace=False)] = True
    return pairs[~test_mask].reset_index(drop=True), pairs[test_mask].reset_index(drop=True)


def active_classes(pairs: pd.DataFrame, min_support: int = 20) -> list[int]:
    """Class indices with enough training examples to be predictable. A class
    with one or two examples (an early user assertion) would otherwise be
    learned as a trivial 'this target => this relation' rule."""
    counts = pairs["label"].value_counts()
    return sorted(int(c) for c, n in counts.items() if n >= min_support or c == CLASS_IDX["none"])


def active_classes(pairs: pd.DataFrame, min_support: int = 20) -> list[int]:
    """Class indices with enough training examples to be predictable. A class
    with one or two examples (an early user assertion) would otherwise be
    learned as a trivial 'this target => this relation' rule."""
    counts = pairs["label"].value_counts()
    return sorted(int(c) for c, n in counts.items() if n >= min_support or c == CLASS_IDX["none"])
