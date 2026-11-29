"""TagSynapse Streamlit interface.

Thin UI layer: corpus browsing, semantic + lexical search, tagging with
controlled-vocabulary and KG-mediated suggestions, and vocabulary analytics.
Every path and knob comes from tagsynapse.config; every bit of logic that
doesn't need Streamlit lives in the tagsynapse package so it can be tested
without a corpus or a GPU.

    streamlit run app/streamlit_app.py
"""
import re
import sys
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

# `streamlit run app/streamlit_app.py` puts app/ on sys.path, not the repo
# root - make the package importable regardless of CWD.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import requests
import streamlit as st
import streamlit.components.v1 as components
from sentence_transformers import SentenceTransformer

import plotly.express as px
import plotly.graph_objects as go
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from tagsynapse import config, store
from tagsynapse import kb
from tagsynapse import coding
from tagsynapse import discourse
from tagsynapse import browse
from tagsynapse import task_ontology as _T
from tagsynapse import schema as _S


def _applicable(vocab):
    """Only tags that may be applied to data: drop category levels a kind does not attach at (e.g. stance dimensions)."""
    if vocab is None or vocab.empty:
        return vocab
    keep = [(_T.spec(k) is None) or (int(l) in _T.spec(k).attach_levels) for k, l in zip(vocab["kind"], vocab["level"])]
    return vocab[keep]


from tagsynapse.store import read_log as _read_log, canonical_corpus_path as _canon
kb.T = _T
from tagsynapse.guide import GUIDE_MD
from tagsynapse.relations import relation_bucket as _relation_bucket, RELATIONS as _RELATIONS
R_INVERSE = {n: sp.inverse for n, sp in _RELATIONS.items() if sp.inverse}
from tagsynapse.text import STOPWORDS, normalize_rows as _normalize_matrix, tokenize as tokenize_query

# ============================================================
# CONFIG - all values live in tagsynapse/config.py; aliased here so the
# rest of this file reads the same as before the extraction.
# ============================================================

FAISS_API_URL = config.FAISS_API_URL
SUBREDDIT_CONFIG = config.SUBREDDIT_CONFIG
EMBEDDING_MODEL_NAME = config.EMBEDDING_MODEL_NAME
TFIDF_MAX_FEATURES = config.TFIDF_MAX_FEATURES
TFIDF_MAX_DOCS = config.TFIDF_MAX_DOCS
BM25_MAX_DOCS = config.BM25_MAX_DOCS

INDEX_DIR = config.INDEX_DIR
TAG_DATA_DIR = config.TAG_DATA_DIR
TAG_DATA_DIR.mkdir(parents=True, exist_ok=True)

USER_TAGS_PATH = config.USER_TAGS_PATH
TAG_ASSIGN_PATH = config.TAG_ASSIGN_PATH
TAG_VOCAB_PATH = config.TAG_VOCAB_PATH
TAG_VOCAB_INDEX_PATH = config.TAG_VOCAB_INDEX_PATH
TAG_VOCAB_EMB_PATH = config.TAG_VOCAB_EMB_PATH
KG_EDGES_INDEX_PATH = config.KG_EDGES_INDEX_PATH
TAG_EDGES_CAT_PATH = config.TAG_EDGES_CAT_PATH
TAG_CANON_LOG_PATH = config.TAG_CANON_LOG_PATH
TAG_COOCCUR_PATH = config.TAG_COOCCUR_PATH
USED_NODES_PATH = config.USED_NODES_PATH
USED_EDGES_PATH = config.USED_EDGES_PATH
TAG_GNN_PRED_PATH = config.TAG_GNN_PRED_PATH
USER_TAG_EMB_PATH = config.USER_TAG_EMB_PATH
TAG_CENTRALITY_PATH = config.TAG_CENTRALITY_PATH
HYBRID_GRAPH_PATH = config.HYBRID_GRAPH_PATH

# ============================================================
# TAG STORAGE
# ============================================================

load_user_tags = store.load_user_tags
save_user_tags = store.save_user_tags
load_tag_assignments = store.load_tag_assignments
save_tag_assignments = store.save_tag_assignments
_next_tag_id = store.next_tag_id


def get_tags_for_doc(subreddit_key: str, corpus_path: str, row_id: int):
    assign_df = load_tag_assignments()
    if assign_df.empty:
        return []
    mask = (
        (assign_df["subreddit_key"] == subreddit_key)
        & (assign_df["corpus_path"] == corpus_path)
        & (assign_df["row_id"] == int(row_id))
    )
    if not mask.any():
        return []
    tags = (
        assign_df.loc[mask, "tag_label"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
        .tolist()
    )
    tags = [t for t in tags if t]
    return sorted(tags)


def add_tags_to_doc(
    subreddit_key: str,
    corpus_path: str,
    row: pd.Series,
    tag_text: str,
    parent_tag_text: str | None = None,
    carrier: str = "unit",
):
    tags_df = load_user_tags()
    assign_df = load_tag_assignments()

    if not isinstance(tag_text, str):
        return False, "No tags given."

    raw_tags = [t.strip() for t in tag_text.split(",") if t.strip()]
    if not raw_tags:
        return False, "No non-empty tags given."

    parent_label = ""
    if isinstance(parent_tag_text, str):
        parent_label = parent_tag_text.strip()

    if parent_label:
        existing_parent = tags_df[tags_df["tag_label"] == parent_label]
        if existing_parent.empty:
            new_id = _next_tag_id(tags_df)
            tags_df = pd.concat(
                [
                    tags_df,
                    pd.DataFrame(
                        [{"tag_id": new_id, "tag_label": parent_label, "parent_tag_label": ""}]
                    ),
                ],
                ignore_index=True,
            )

    for label in raw_tags:
        existing = tags_df[tags_df["tag_label"] == label]
        if existing.empty:
            new_id = _next_tag_id(tags_df)
            tags_df = pd.concat(
                [
                    tags_df,
                    pd.DataFrame(
                        [{"tag_id": new_id, "tag_label": label, "parent_tag_label": parent_label}]
                    ),
                ],
                ignore_index=True,
            )
        else:
            if parent_label and existing["parent_tag_label"].iloc[0] == "":
                tags_df.loc[existing.index, "parent_tag_label"] = parent_label

        doc_id = row.get("doc_id") if "doc_id" in row.index else None
        this_row_id = int(row["row_id"])
        mask = (
            (assign_df["subreddit_key"] == subreddit_key)
            & (assign_df["corpus_path"] == corpus_path)
            & (assign_df["row_id"] == this_row_id)
            & (assign_df["tag_label"] == label)
        )
        if not mask.any():
            assign_df = pd.concat(
                [
                    assign_df,
                    pd.DataFrame(
                        [{
                            "subreddit_key": subreddit_key,
                            "corpus_path": corpus_path,
                            "doc_id": doc_id if doc_id is not None else "",
                            "row_id": this_row_id,
                            "tag_label": label,
                            "user": st.session_state.get("user_id", "anonymous"),
                            "timestamp": pd.Timestamp.utcnow().isoformat(),
                            "carrier": carrier,
                        }]
                    ),
                ],
                ignore_index=True,
            )

    save_user_tags(tags_df)
    save_tag_assignments(assign_df)
    return True, f"Added/updated {len(raw_tags)} tag(s)."

# ============================================================
# CONTROLLED VOCAB / KG
# ============================================================

@st.cache_resource
def load_kb():
    """The typed ontology (FAST import + replayed user assertions). Cached for
    the process; assert_user mutates it in place and appends to the log."""
    return kb.load_ontology()


@st.cache_resource
def load_scorer():
    """The trained relation-typing model (tagging/train_relation_model.py), if present."""
    try:
        from tagsynapse.learn.scorer import RelationScorer
        if RelationScorer.available(config.TAG_DATA_DIR):
            return RelationScorer(config.TAG_DATA_DIR)
    except Exception:
        pass
    return None


@st.cache_resource
def load_controlled_vocab_and_kg():
    if not TAG_VOCAB_PATH.exists() or not TAG_VOCAB_EMB_PATH.exists():
        return None, None, None

    try:
        vocab_df = pd.read_csv(TAG_VOCAB_PATH)
    except Exception:
        return None, None, None

    label_candidates = [
        c for c in vocab_df.columns
        if c.lower() in ("tag_label", "label", "tag", "canonical_label", "name")
    ]
    if not label_candidates:
        return None, None, None

    if label_candidates[0] != "tag_label":
        vocab_df = vocab_df.rename(columns={label_candidates[0]: "tag_label"})
    vocab_df["tag_label"] = vocab_df["tag_label"].astype(str).str.strip()

    try:
        emb = np.load(TAG_VOCAB_EMB_PATH).astype("float32")
    except Exception:
        return vocab_df, None, None

    idx_to_label = {}
    idx_to_tag_id = {}

    if TAG_VOCAB_INDEX_PATH.exists():
        try:
            idx_df = pd.read_csv(TAG_VOCAB_INDEX_PATH)
            label_candidates = [
                c for c in idx_df.columns
                if c.lower() in ("tag_label", "label", "tag", "canonical_label", "name")
            ]
            idx_candidates = [
                c for c in idx_df.columns
                if c.lower() in ("tag_idx", "emb_idx", "index", "idx", "row", "row_id")
            ]
            id_candidates = [
                c for c in idx_df.columns
                if c.lower() in ("tag_id", "id", "uri")
            ]
            if label_candidates and idx_candidates:
                lab_col = label_candidates[0]
                idx_col = idx_candidates[0]
                idx_to_label = {
                    int(row[idx_col]): str(row[lab_col]).strip()
                    for _, row in idx_df.iterrows()
                }
                if id_candidates:
                    id_col = id_candidates[0]
                    idx_to_tag_id = {
                        int(row[idx_col]): str(row[id_col]).strip()
                        for _, row in idx_df.iterrows()
                    }
        except Exception:
            idx_to_label = {}
            idx_to_tag_id = {}

    if not idx_to_label:
        idx_to_label = {
            i: str(vocab_df.iloc[i]["tag_label"]).strip()
            for i in range(min(len(vocab_df), emb.shape[0]))
        }

    n = min(len(vocab_df), emb.shape[0])
    vocab_df = vocab_df.iloc[:n].reset_index(drop=True)
    vocab_emb = emb[:n].astype("float32")

    tag_id_to_label = {}
    if "tag_id" in vocab_df.columns:
        tag_id_to_label = {
            str(row["tag_id"]).strip(): str(row["tag_label"]).strip()
            for _, row in vocab_df.iterrows()
        }

    kg_edges_df = None

    if KG_EDGES_INDEX_PATH.exists():
        try:
            raw = pd.read_csv(KG_EDGES_INDEX_PATH)
            src_candidates = [c for c in raw.columns if c.lower() in ("src_idx", "source_idx", "src", "source")]
            dst_candidates = [c for c in raw.columns if c.lower() in ("dst_idx", "target_idx", "dst", "target")]
            rel_candidates = [c for c in raw.columns if c.lower() in ("relation", "rel", "edge_type")]
            wt_candidates = [c for c in raw.columns if c.lower() in ("weight", "score")]

            if src_candidates and dst_candidates:
                src_col = src_candidates[0]
                dst_col = dst_candidates[0]
                rel_col = rel_candidates[0] if rel_candidates else None
                wt_col = wt_candidates[0] if wt_candidates else None

                out = raw.copy()
                out["src_label"] = out[src_col].map(idx_to_label)
                out["dst_label"] = out[dst_col].map(idx_to_label)
                out = out.dropna(subset=["src_label", "dst_label"]).copy()
                out["relation"] = out[rel_col].astype(str) if rel_col else "related_to"
                out["weight"] = pd.to_numeric(out[wt_col], errors="coerce").fillna(1.0) if wt_col else 1.0
                kg_edges_df = out[["src_label", "dst_label", "relation", "weight"]]
        except Exception:
            kg_edges_df = None

    if kg_edges_df is None and TAG_EDGES_CAT_PATH.exists():
        try:
            raw = pd.read_csv(TAG_EDGES_CAT_PATH)
            cols_lower = [c.lower() for c in raw.columns]

            src_label_col = None
            dst_label_col = None
            src_id_col = None
            dst_id_col = None

            for cand in ("src_label", "source_label", "src_tag", "source_tag", "src"):
                if cand in cols_lower:
                    src_label_col = raw.columns[cols_lower.index(cand)]
                    break
            for cand in ("dst_label", "target_label", "dst_tag", "target_tag", "dst"):
                if cand in cols_lower:
                    dst_label_col = raw.columns[cols_lower.index(cand)]
                    break

            for cand in ("src_tag_id", "source_tag_id", "src_id", "source_id"):
                if cand in cols_lower:
                    src_id_col = raw.columns[cols_lower.index(cand)]
                    break
            for cand in ("dst_tag_id", "target_tag_id", "dst_id", "target_id"):
                if cand in cols_lower:
                    dst_id_col = raw.columns[cols_lower.index(cand)]
                    break

            rel_col = raw.columns[cols_lower.index("relation")] if "relation" in cols_lower else None
            wt_col = raw.columns[cols_lower.index("weight")] if "weight" in cols_lower else None

            out = raw.copy()

            if src_label_col and dst_label_col:
                out["src_label"] = out[src_label_col].astype(str).str.strip()
                out["dst_label"] = out[dst_label_col].astype(str).str.strip()
            elif src_id_col and dst_id_col and tag_id_to_label:
                out["src_label"] = out[src_id_col].astype(str).str.strip().map(tag_id_to_label)
                out["dst_label"] = out[dst_id_col].astype(str).str.strip().map(tag_id_to_label)
            else:
                out["src_label"] = np.nan
                out["dst_label"] = np.nan

            out = out.dropna(subset=["src_label", "dst_label"]).copy()
            out["relation"] = out[rel_col].astype(str) if rel_col else "related_to"
            out["weight"] = pd.to_numeric(out[wt_col], errors="coerce").fillna(1.0) if wt_col else 1.0
            kg_edges_df = out[["src_label", "dst_label", "relation", "weight"]]
        except Exception:
            kg_edges_df = None

    # Prefer the typed ontology when it has been built: typed relations with
    # confidence, plus whatever users have asserted. Falls back to the legacy
    # edge files above when tagging/import_fast_ontology.py has not been run.
    if config.ONTOLOGY_EDGES_PATH.exists():
        try:
            typed = kb.edges_for_expansion(load_kb())
            if not typed.empty:
                kg_edges_df = typed[["src_label", "dst_label", "relation", "weight"]]
        except Exception:
            pass

    return vocab_df, vocab_emb, kg_edges_df


def suggest_tags_for_text(
    text: str,
    model,
    vocab_df: pd.DataFrame | None,
    vocab_emb: np.ndarray | None,
    top_k: int = 5,
    sim_threshold: float = 0.4,
):
    if not text or vocab_df is None or vocab_emb is None or vocab_df.empty:
        return []

    q = model.encode(text, convert_to_numpy=True).astype("float32")
    q_norm = q / (np.linalg.norm(q) + 1e-8)

    emb_mat = _normalize_matrix(vocab_emb)
    sims = emb_mat @ q_norm

    top_idx = np.argsort(sims)[::-1][:top_k]
    suggestions = []
    for idx in top_idx:
        score = float(sims[idx])
        if score < sim_threshold:
            continue
        label = vocab_df.loc[idx, "tag_label"]
        facet = vocab_df.loc[idx, "facet"] if "facet" in vocab_df.columns else None
        categories = vocab_df.loc[idx, "categories"] if "categories" in vocab_df.columns else None
        suggestions.append(
            {
                "tag_label": label,
                "score": score,
                "facet": facet,
                "categories": categories,
            }
        )
    return suggestions


def get_kg_neighbors(tag_label: str, kg_edges_df: pd.DataFrame | None):
    if kg_edges_df is None or kg_edges_df.empty:
        return {}

    neighbors = defaultdict(set)

    for _, row in kg_edges_df.iterrows():
        src = str(row["src_label"]).strip()
        tgt = str(row["dst_label"]).strip()
        if src == tag_label:
            other = tgt
        elif tgt == tag_label:
            other = src
        else:
            continue

        rel = str(row["relation"]) if "relation" in row.index else "related_to"
        neighbors[rel].add(other)

    return {k: sorted(list(v)) for k, v in neighbors.items()}

# ============================================================
# CANONICALIZATION / RELATION LOGGING
# ============================================================

load_canonicalization_events = store.load_canonicalization_events
append_canonicalization_events = store.append_canonicalization_events


def canonicalize_input_labels_detailed(
    tag_text: str,
    vocab_df: pd.DataFrame | None,
    vocab_emb: np.ndarray | None,
    model,
    sim_threshold: float = 0.7,
):
    raw_labels = [t.strip() for t in str(tag_text).split(",") if t.strip()]
    if not raw_labels:
        return [], [], ""

    if vocab_df is None or vocab_emb is None or vocab_df.empty:
        details = [
            {
                "original_label": lab,
                "canonical_label": lab,
                "similarity": np.nan,
                "was_canonicalized": False,
            }
            for lab in raw_labels
        ]
        return raw_labels, details, ""

    emb_mat = _normalize_matrix(vocab_emb)
    queries = model.encode(raw_labels, convert_to_numpy=True).astype("float32")
    queries = _normalize_matrix(queries)

    canonical = []
    details = []
    messages = []

    sims = queries @ emb_mat.T

    for i, lab in enumerate(raw_labels):
        best_idx = int(np.argmax(sims[i]))
        best_score = float(sims[i, best_idx])
        best_label = str(vocab_df.loc[best_idx, "tag_label"]).strip()

        if best_score >= sim_threshold:
            stored_label = best_label
            was_canonicalized = best_label.lower() != lab.lower()
            if was_canonicalized:
                messages.append(f'"{lab}" → "{best_label}" (sim={best_score:.2f})')
        else:
            stored_label = lab
            was_canonicalized = False

        canonical.append(stored_label)
        details.append(
            {
                "original_label": lab,
                "canonical_label": stored_label,
                "similarity": best_score,
                "was_canonicalized": was_canonicalized,
            }
        )

    msg = "Suggested anchors: " + "; ".join(messages) if messages else ""
    return canonical, details, msg

# ============================================================
# GNN PREDICTIONS
# ============================================================

def load_gnn_predictions() -> pd.DataFrame:
    if TAG_GNN_PRED_PATH.exists():
        try:
            return pd.read_csv(TAG_GNN_PRED_PATH)
        except Exception:
            pass
    return pd.DataFrame(columns=["raw_tag_label", "predicted_control_tag", "score", "rank"])


def get_gnn_predictions_for_label(label: str, gnn_df: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    if gnn_df.empty:
        return pd.DataFrame(columns=["predicted_control_tag", "score", "rank"])
    out = gnn_df[gnn_df["raw_tag_label"].astype(str).str.strip().str.lower() == str(label).strip().lower()].copy()
    if out.empty:
        return out
    return out.sort_values(["rank", "score"], ascending=[True, False]).head(top_k)

# ============================================================
# USER-TAG SUGGESTIONS
# ============================================================

@st.cache_data
def load_user_tags_for_suggestions():
    tags_df = load_user_tags()
    assign_df = load_tag_assignments()

    if tags_df.empty:
        return pd.DataFrame(columns=["tag_label", "parent_tag_label", "n_assignments"])

    tmp = tags_df.copy()
    tmp["tag_label"] = tmp["tag_label"].astype(str).str.strip()
    tmp["parent_tag_label"] = tmp["parent_tag_label"].fillna("").astype(str).str.strip()

    assign_counts = (
        assign_df.groupby("tag_label").size().to_dict()
        if not assign_df.empty else {}
    )

    tmp["n_assignments"] = tmp["tag_label"].map(assign_counts).fillna(0).astype(int)
    tmp = tmp[tmp["tag_label"] != ""].drop_duplicates(subset=["tag_label"]).reset_index(drop=True)
    return tmp


@st.cache_resource
def build_user_tag_embedding_index(user_tags_df: pd.DataFrame, _model):
    if user_tags_df is None or user_tags_df.empty:
        return None, None
    labels = user_tags_df["tag_label"].astype(str).tolist()
    emb = _model.encode(labels, convert_to_numpy=True).astype("float32")
    emb = _normalize_matrix(emb)
    return labels, emb


def suggest_user_tags_for_text(
    text: str,
    model,
    user_tags_df: pd.DataFrame,
    user_tag_labels,
    user_tag_emb: np.ndarray | None,
    top_k: int = 5,
    sim_threshold: float = 0.35,
):
    if not text or user_tags_df is None or user_tags_df.empty or user_tag_emb is None:
        return []

    q = model.encode(text, convert_to_numpy=True).astype("float32")
    q = q / (np.linalg.norm(q) + 1e-8)

    sims = user_tag_emb @ q
    top_idx = np.argsort(sims)[::-1][:top_k]

    suggestions = []
    for idx in top_idx:
        score = float(sims[idx])
        if score < sim_threshold:
            continue
        row = user_tags_df.iloc[int(idx)]
        suggestions.append(
            {
                "tag_label": row["tag_label"],
                "score": score,
                "n_assignments": int(row.get("n_assignments", 0)),
                "parent_tag_label": row.get("parent_tag_label", ""),
            }
        )
    return suggestions


def suggest_tags_for_typed_label(
    typed_label: str,
    model,
    user_tags_df: pd.DataFrame,
    user_tag_labels,
    user_tag_emb: np.ndarray | None,
    vocab_df: pd.DataFrame | None,
    vocab_emb: np.ndarray | None,
    top_k_user: int = 5,
    top_k_controlled: int = 5,
    sim_threshold_user: float = 0.35,
    sim_threshold_controlled: float = 0.45,
):
    if not typed_label or not typed_label.strip():
        return {"user": [], "controlled": []}

    q = model.encode(typed_label.strip(), convert_to_numpy=True).astype("float32")
    q = q / (np.linalg.norm(q) + 1e-8)

    out = {"user": [], "controlled": []}

    if user_tags_df is not None and not user_tags_df.empty and user_tag_emb is not None:
        sims_user = user_tag_emb @ q
        top_idx = np.argsort(sims_user)[::-1][:top_k_user]
        for idx in top_idx:
            score = float(sims_user[idx])
            if score < sim_threshold_user:
                continue
            row = user_tags_df.iloc[int(idx)]
            out["user"].append(
                {
                    "tag_label": row["tag_label"],
                    "score": score,
                    "n_assignments": int(row.get("n_assignments", 0)),
                }
            )

    if vocab_df is not None and vocab_emb is not None and not vocab_df.empty:
        emb_mat = _normalize_matrix(vocab_emb)
        sims_ctrl = emb_mat @ q
        top_idx = np.argsort(sims_ctrl)[::-1][:top_k_controlled]
        for idx in top_idx:
            score = float(sims_ctrl[idx])
            if score < sim_threshold_controlled:
                continue
            row = vocab_df.iloc[int(idx)]
            out["controlled"].append(
                {
                    "tag_label": row["tag_label"],
                    "score": score,
                    "facet": row["facet"] if "facet" in row.index else None,
                    "categories": row["categories"] if "categories" in row.index else None,
                }
            )

    return out

# ============================================================
# HYBRID GRAPH HELPERS
# ============================================================

def expand_tags_via_kg(selected_tags: list[str], kg_edges_df: pd.DataFrame, allowed_buckets: list[str]) -> tuple[set[str], dict[str, list[str]]]:
    if kg_edges_df is None or kg_edges_df.empty or not selected_tags:
        return set(selected_tags), {}

    expanded = set(selected_tags)
    mapping = defaultdict(list)

    for tag in selected_tags:
        tmp = kg_edges_df[
            (kg_edges_df["src_label"] == tag) | (kg_edges_df["dst_label"] == tag)
        ].copy()

        if tmp.empty:
            continue

        for _, row in tmp.iterrows():
            neigh = row["dst_label"] if row["src_label"] == tag else row["src_label"]
            rel = str(row.get("relation", "related"))
            bucket = _relation_bucket(rel)
            if bucket in allowed_buckets:
                expanded.add(neigh)
                # direction matters for typed relations: show it from the selected tag's side
                shown = rel if row["src_label"] == tag else (R_INVERSE.get(rel) or rel)
                try:
                    shown += f" {float(row.get('weight', 1.0)):.2f}"
                except Exception:
                    pass
                mapping[tag].append(f"{neigh} [{shown}]")

    return expanded, dict(mapping)


def build_used_tag_subgraph(
    assign_df: pd.DataFrame,
    user_tags_df: pd.DataFrame,
    vocab_df: pd.DataFrame | None,
    kg_edges_df: pd.DataFrame | None,
    canon_df: pd.DataFrame | None,
):
    used_labels = set()
    if not assign_df.empty:
        used_labels |= set(assign_df["tag_label"].dropna().astype(str).str.strip().tolist())
    if canon_df is not None and not canon_df.empty:
        used_labels |= set(canon_df["original_label"].dropna().astype(str).str.strip().tolist())
        used_labels |= set(canon_df["canonical_label"].dropna().astype(str).str.strip().tolist())

    if not used_labels:
        return pd.DataFrame(), pd.DataFrame()

    assign_counts = (
        assign_df.groupby("tag_label").size().to_dict()
        if not assign_df.empty else {}
    )
    entry_counts = (
        canon_df.groupby("original_label").size().to_dict()
        if canon_df is not None and not canon_df.empty else {}
    )

    user_label_set = set(user_tags_df["tag_label"].astype(str).str.strip().tolist()) if not user_tags_df.empty else set()
    vocab_label_set = set(vocab_df["tag_label"].astype(str).str.strip().tolist()) if vocab_df is not None and not vocab_df.empty else set()

    nodes = []
    for label in sorted(used_labels):
        if label in vocab_label_set and label in user_label_set:
            node_type = "hybrid"
        elif label in vocab_label_set:
            node_type = "controlled"
        elif label in user_label_set:
            node_type = "user"
        else:
            node_type = "other"

        nodes.append(
            {
                "label": label,
                "node_type": node_type,
                "n_assignments": int(assign_counts.get(label, 0)),
                "n_entries": int(entry_counts.get(label, 0)),
            }
        )

    nodes_df = pd.DataFrame(nodes)
    nodes_df = nodes_df.reset_index(drop=True)
    nodes_df.insert(0, "node_id", nodes_df.index.astype(int))

    edges = []

    if not user_tags_df.empty:
        tmp = user_tags_df.copy()
        tmp["tag_label"] = tmp["tag_label"].astype(str).str.strip()
        tmp["parent_tag_label"] = tmp["parent_tag_label"].fillna("").astype(str).str.strip()
        for _, row in tmp.iterrows():
            child = row["tag_label"]
            parent = row["parent_tag_label"]
            if child in used_labels and parent and parent in used_labels:
                edges.append(
                    {"src_label": parent, "dst_label": child, "relation": "user_parent", "weight": 1.0}
                )

    if kg_edges_df is not None and not kg_edges_df.empty:
        kg_sub = kg_edges_df[
            kg_edges_df["src_label"].isin(used_labels) & kg_edges_df["dst_label"].isin(used_labels)
        ].copy()
        if not kg_sub.empty:
            edges.extend(kg_sub.to_dict("records"))

    if canon_df is not None and not canon_df.empty:
        tmp = (
            canon_df.groupby(["original_label", "canonical_label"]).size().reset_index(name="weight")
        )
        for _, row in tmp.iterrows():
            a = str(row["original_label"]).strip()
            b = str(row["canonical_label"]).strip()
            if a in used_labels and b in used_labels and a != b:
                edges.append(
                    {"src_label": a, "dst_label": b, "relation": "canonicalized_to", "weight": float(row["weight"])}
                )

    if not assign_df.empty:
        tmp = assign_df.copy()
        tmp["doc_key"] = (
            tmp["subreddit_key"].astype(str) + "||" +
            tmp["corpus_path"].astype(str) + "||" +
            tmp["row_id"].astype(str)
        )
        pair_counts = Counter()
        for _, g in tmp.groupby("doc_key"):
            labels = sorted(set(g["tag_label"].dropna().astype(str).str.strip()))
            if len(labels) < 2:
                continue
            for a, b in combinations(labels, 2):
                if a in used_labels and b in used_labels:
                    pair_counts[(a, b)] += 1
        for (a, b), wt in pair_counts.items():
            edges.append(
                {"src_label": a, "dst_label": b, "relation": "cooccurs_with", "weight": float(wt)}
            )

    edges_df = pd.DataFrame(edges)
    if edges_df.empty:
        return nodes_df, edges_df

    edges_df["weight"] = pd.to_numeric(edges_df["weight"], errors="coerce").fillna(1.0)
    edges_df = (
        edges_df.groupby(["src_label", "dst_label", "relation"], as_index=False)["weight"]
        .sum()
        .sort_values(["relation", "weight"], ascending=[True, False])
        .reset_index(drop=True)
    )
    return nodes_df, edges_df


def add_semantic_neighbor_edges(nodes_df: pd.DataFrame, model, top_k: int = 3, sim_threshold: float = 0.55):
    if nodes_df.empty or len(nodes_df) < 2:
        return pd.DataFrame(columns=["src_label", "dst_label", "relation", "weight"])

    labels = nodes_df["label"].astype(str).tolist()
    emb = model.encode(labels, convert_to_numpy=True).astype("float32")
    emb = _normalize_matrix(emb)
    sims = emb @ emb.T

    edges = []
    for i, src in enumerate(labels):
        ranked = np.argsort(sims[i])[::-1]
        kept = 0
        for j in ranked:
            if i == j:
                continue
            score = float(sims[i, j])
            if score < sim_threshold:
                continue
            dst = labels[j]
            a, b = sorted([src, dst])
            edges.append(
                {"src_label": a, "dst_label": b, "relation": "semantic_neighbor", "weight": score}
            )
            kept += 1
            if kept >= top_k:
                break

    if not edges:
        return pd.DataFrame(columns=["src_label", "dst_label", "relation", "weight"])

    out = pd.DataFrame(edges).drop_duplicates(subset=["src_label", "dst_label", "relation"])
    return out.reset_index(drop=True)


def compute_tag_centrality_scores(nodes_df: pd.DataFrame, edges_df: pd.DataFrame):
    if nodes_df.empty:
        return pd.DataFrame(columns=["label"])

    G = nx.Graph()

    for _, row in nodes_df.iterrows():
        G.add_node(
            row["label"],
            node_type=row.get("node_type", "other"),
            n_assignments=float(row.get("n_assignments", 0)),
            n_entries=float(row.get("n_entries", 0)),
        )

    if not edges_df.empty:
        for _, row in edges_df.iterrows():
            G.add_edge(
                row["src_label"],
                row["dst_label"],
                relation=row.get("relation", "related"),
                weight=float(row.get("weight", 1.0)),
            )

    degree_c = nx.degree_centrality(G) if G.number_of_nodes() > 0 else {}
    betweenness_c = nx.betweenness_centrality(G, weight="weight") if G.number_of_nodes() > 0 else {}

    try:
        eigen_c = nx.eigenvector_centrality_numpy(G, weight="weight")
    except Exception:
        eigen_c = {n: 0.0 for n in G.nodes()}

    rows = []
    for n, attrs in G.nodes(data=True):
        n_assign = float(attrs.get("n_assignments", 0))
        n_entries = float(attrs.get("n_entries", 0))

        bridge_score = float(betweenness_c.get(n, 0.0))
        anchor_score = (
            0.35 * float(eigen_c.get(n, 0.0)) +
            0.25 * float(degree_c.get(n, 0.0)) +
            0.25 * np.log1p(n_assign) +
            0.15 * np.log1p(n_entries)
        )

        rows.append(
            {
                "label": n,
                "node_type": attrs.get("node_type", "other"),
                "degree_centrality": float(degree_c.get(n, 0.0)),
                "betweenness_centrality": float(betweenness_c.get(n, 0.0)),
                "eigenvector_centrality": float(eigen_c.get(n, 0.0)),
                "n_assignments": n_assign,
                "n_entries": n_entries,
                "anchor_score": float(anchor_score),
                "bridge_score": float(bridge_score),
            }
        )

    return pd.DataFrame(rows).sort_values("anchor_score", ascending=False).reset_index(drop=True)


def get_graph_neighborhood(nodes_df: pd.DataFrame, edges_df: pd.DataFrame, focus_label: str | None, hops: int = 1):
    if nodes_df.empty:
        return nodes_df, edges_df

    if not focus_label or focus_label not in set(nodes_df["label"].astype(str)):
        return nodes_df, edges_df

    G = nx.Graph()
    for _, row in nodes_df.iterrows():
        G.add_node(row["label"])
    for _, row in edges_df.iterrows():
        G.add_edge(row["src_label"], row["dst_label"])

    keep = {focus_label}
    frontier = {focus_label}
    for _ in range(max(1, hops)):
        next_frontier = set()
        for n in frontier:
            if n in G:
                next_frontier |= set(G.neighbors(n))
        keep |= next_frontier
        frontier = next_frontier

    sub_nodes = nodes_df[nodes_df["label"].isin(keep)].copy()
    sub_edges = edges_df[
        edges_df["src_label"].isin(keep) & edges_df["dst_label"].isin(keep)
    ].copy()

    return sub_nodes.reset_index(drop=True), sub_edges.reset_index(drop=True)

# ============================================================
# CYTOSCAPE RENDERER
# ============================================================

def render_cytoscape_graph(nodes_df: pd.DataFrame, edges_df: pd.DataFrame, centrality_df: pd.DataFrame | None = None, height: int = 700):
    if nodes_df.empty:
        st.caption("No graph to render.")
        return

    nodes_df = nodes_df.copy()
    if centrality_df is not None and not centrality_df.empty:
        nodes_df = nodes_df.merge(
            centrality_df[["label", "anchor_score", "bridge_score", "degree_centrality"]],
            on="label",
            how="left",
        )

    elements = []

    for _, row in nodes_df.iterrows():
        node_type = row.get("node_type", "other")
        anchor_score = float(row.get("anchor_score", 0.0) or 0.0)
        bridge_score = float(row.get("bridge_score", 0.0) or 0.0)
        size = 28 + 55 * min(anchor_score, 1.0)

        elements.append(
            {
                "data": {
                    "id": row["label"],
                    "label": row["label"],
                    "node_type": node_type,
                    "n_assignments": int(row.get("n_assignments", 0)),
                    "n_entries": int(row.get("n_entries", 0)),
                    "anchor_score": round(anchor_score, 4),
                    "bridge_score": round(bridge_score, 4),
                    "size": size,
                }
            }
        )

    for i, row in edges_df.reset_index(drop=True).iterrows():
        rel = str(row.get("relation", "related"))
        elements.append(
            {
                "data": {
                    "id": f"e{i}",
                    "source": row["src_label"],
                    "target": row["dst_label"],
                    "relation": rel,
                    "weight": float(row.get("weight", 1.0)),
                }
            }
        )

    html = f"""
    <html>
    <head>
      <script src="https://unpkg.com/cytoscape/dist/cytoscape.min.js"></script>
      <style>
        html, body, #cy {{
          width: 100%;
          height: {height}px;
          margin: 0;
          padding: 0;
          background: white;
          font-family: Arial, sans-serif;
        }}
      </style>
    </head>
    <body>
      <div id="cy"></div>
      <script>
        const elements = {json.dumps(elements)};
        const cy = cytoscape({{
          container: document.getElementById('cy'),
          elements: elements,
          style: [
            {{
              selector: 'node',
              style: {{
                'label': 'data(label)',
                'width': 'data(size)',
                'height': 'data(size)',
                'font-size': '10px',
                'text-wrap': 'wrap',
                'text-max-width': '110px',
                'text-valign': 'center',
                'text-halign': 'center',
                'color': '#111',
                'background-color': '#999',
                'border-width': 2,
                'border-color': '#555'
              }}
            }},
            {{
              selector: 'node[node_type = "controlled"]',
              style: {{
                'background-color': '#1f77b4'
              }}
            }},
            {{
              selector: 'node[node_type = "user"]',
              style: {{
                'background-color': '#ff7f0e'
              }}
            }},
            {{
              selector: 'node[node_type = "hybrid"]',
              style: {{
                'background-color': '#17a2b8'
              }}
            }},
            {{
              selector: 'node[node_type = "other"]',
              style: {{
                'background-color': '#2ca02c'
              }}
            }},
            {{
              selector: 'edge',
              style: {{
                'curve-style': 'bezier',
                'width': 'mapData(weight, 0, 10, 1, 6)',
                'line-color': '#bbb',
                'opacity': 0.75,
                'label': 'data(relation)',
                'font-size': '8px',
                'text-rotation': 'autorotate',
                'text-background-opacity': 1,
                'text-background-color': '#fff',
                'text-background-padding': '1px'
              }}
            }},
            {{
              selector: 'edge[relation = "semantic_neighbor"]',
              style: {{
                'line-color': '#9467bd'
              }}
            }},
            {{
              selector: 'edge[relation = "cooccurs_with"]',
              style: {{
                'line-color': '#2ca02c'
              }}
            }},
            {{
              selector: 'edge[relation = "canonicalized_to"]',
              style: {{
                'line-color': '#d62728'
              }}
            }},
            {{
              selector: 'edge[relation = "user_parent"]',
              style: {{
                'line-color': '#8c564b'
              }}
            }}
          ],
          layout: {{
            name: 'cose',
            animate: false,
            fit: true,
            padding: 20
          }}
        }});
      </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=False)

# ============================================================
# CACHED LOADERS
# ============================================================

def _resolve_corpus_path(candidates):
    """First existing corpus file. Candidates are relative to config.INDEX_DIR;
    absolute paths and legacy CWD-relative paths are honoured too."""
    for p in candidates:
        for cand in (INDEX_DIR / p, Path(p)):
            if cand.exists():
                return str(cand)
    raise FileNotFoundError(
        f"None of the corpus paths exist under {INDEX_DIR}: {candidates}"
    )


@st.cache_resource
def load_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


@st.cache_data
def load_corpus(corpus_path: str):
    df = pd.read_csv(corpus_path)

    if "text" not in df.columns:
        if "proposition" in df.columns:
            df["text"] = df["proposition"].astype(str)
        elif "body" in df.columns:
            df["text"] = df["body"].astype(str)
        else:
            df["text"] = ""

    if "author" not in df.columns and "user" in df.columns:
        df["author"] = df["user"]
    if "author" not in df.columns:
        df["author"] = "[unknown]"

    df["text"] = df["text"].fillna("")
    df["text_len"] = df["text"].astype(str).str.len().astype("int32")
    df["text_lower"] = df["text"].astype(str).str.lower()

    time_col = None
    for cand in ["created_utc", "created_utc_x", "created_utc_y", "created", "timestamp"]:
        if cand in df.columns:
            time_col = cand
            break

    created_dt = None
    if time_col is not None:
        col = df[time_col]
        numeric_col = pd.to_numeric(col, errors="coerce")
        num_non_na = numeric_col.notna().sum()

        if num_non_na > 0:
            max_val = numeric_col.max()
            unit = "s"
            if max_val > 1e11:
                unit = "ms"
            created_dt = pd.to_datetime(numeric_col, unit=unit, errors="coerce", utc=True)
        else:
            created_dt = pd.to_datetime(col.astype(str), errors="coerce", utc=True)

    if created_dt is not None:
        df["created_dt"] = created_dt
        df["year"] = df["created_dt"].dt.year
        df["year_month"] = df["created_dt"].dt.to_period("M").astype(str)
    else:
        df["created_dt"] = pd.NaT
        df["year"] = np.nan
        df["year_month"] = ""

    if "row_id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "row_id"})

    return df


@st.cache_resource
def build_tfidf_index(df: pd.DataFrame):
    n_docs = len(df)
    if n_docs == 0 or n_docs > TFIDF_MAX_DOCS:
        return None, None

    texts = df["text"].astype(str).tolist()
    vectorizer = TfidfVectorizer(
        max_features=TFIDF_MAX_FEATURES,
        stop_words="english",
        lowercase=True,
        token_pattern=r"(?u)\b\w\w+\b",
    )
    X = vectorizer.fit_transform(texts)
    return vectorizer, X


@st.cache_resource
def build_bm25_index(df: pd.DataFrame):
    n_docs = len(df)
    if n_docs == 0 or n_docs > BM25_MAX_DOCS:
        return None

    docs_tokens = []
    doc_lens = []
    df_counts = Counter()

    for text in df["text_lower"].astype(str).tolist():
        toks = re.findall(r"[a-z0-9_]+", text)
        toks = [t for t in toks if t not in STOPWORDS and len(t) > 2]
        docs_tokens.append(toks)
        doc_lens.append(len(toks))
        for t in set(toks):
            df_counts[t] += 1

    N = len(docs_tokens)
    avgdl = np.mean(doc_lens) if N > 0 else 0.0

    idf = {}
    for term, df_t in df_counts.items():
        idf_val = np.log(1 + (N - df_t + 0.5) / (df_t + 0.5))
        idf[term] = float(idf_val)

    doc_term_freqs = []
    for toks in docs_tokens:
        doc_term_freqs.append(Counter(toks))

    return {
        "docs_tokens": docs_tokens,
        "doc_lens": np.array(doc_lens, dtype="float32"),
        "avgdl": float(avgdl),
        "idf": idf,
        "doc_term_freqs": doc_term_freqs,
        "N": N,
    }


@st.cache_data
def get_overview_stats(df: pd.DataFrame):
    df = df.copy()

    docs_per_year = (
        df.dropna(subset=["created_dt"])
        .groupby("year")["row_id"]
        .count()
        .reset_index()
    )
    docs_per_year.columns = ["year", "n_docs"]

    docs_per_month = (
        df.dropna(subset=["created_dt"])
        .groupby("year_month")["row_id"]
        .count()
        .reset_index()
    )
    docs_per_month.columns = ["year_month", "n_docs"]

    score_col = "score" if "score" in df.columns else None
    if score_col:
        score_df = df[[score_col]].copy()
        score_df = score_df[score_df[score_col].notna()]
    else:
        score_df = pd.DataFrame(columns=["score"])

    vc = df["author"].fillna("[unknown]").value_counts().head(25)
    top_authors = pd.DataFrame({"author": vc.index, "n_docs": vc.values})

    topic_counts = pd.DataFrame()
    topic_time = pd.DataFrame()

    return docs_per_year, docs_per_month, score_df, top_authors, topic_counts, topic_time


def get_topic_stats(df: pd.DataFrame, topic_id_col: str, topic_label_col: str):
    if topic_id_col not in df.columns:
        return pd.DataFrame(), pd.DataFrame()

    tmp = df.copy()

    topic_counts = (
        tmp.groupby(topic_id_col)["row_id"]
        .count()
        .reset_index(name="n_docs")
    )

    if topic_label_col in tmp.columns:
        topic_counts = topic_counts.merge(
            tmp[[topic_id_col, topic_label_col]].drop_duplicates(),
            on=topic_id_col,
            how="left",
        )
    else:
        topic_counts[topic_label_col] = topic_counts[topic_id_col].apply(
            lambda x: f"{topic_id_col}_{x}"
        )

    if tmp["created_dt"].notna().any():
        topic_time = (
            tmp.dropna(subset=["created_dt"])
            .groupby(["year_month", topic_id_col])["row_id"]
            .count()
            .reset_index(name="n_docs")
        )
        if topic_label_col in tmp.columns:
            topic_time = topic_time.merge(
                tmp[[topic_id_col, topic_label_col]].drop_duplicates(),
                on=topic_id_col,
                how="left",
            )
        else:
            topic_time[topic_label_col] = topic_time[topic_id_col].apply(
                lambda x: f"{topic_id_col}_{x}"
            )
    else:
        topic_time = pd.DataFrame()

    return topic_counts, topic_time


@st.cache_data
def build_user_network(df: pd.DataFrame, max_nodes: int = 50):
    if "author" not in df.columns or "thread_id" not in df.columns:
        return pd.DataFrame(), pd.DataFrame()

    G = nx.Graph()

    df_small = df.copy()
    if len(df_small) > 20_000:
        df_small = df_small.sample(20_000, random_state=42)

    grouped = df_small.groupby("thread_id")
    for _, g in grouped:
        users = g["author"].dropna().unique()
        if len(users) < 2:
            continue
        if len(users) > 20:
            users = users[:20]

        for u in users:
            if not G.has_node(u):
                G.add_node(u)
        for u, v in combinations(users, 2):
            if u == v:
                continue
            if G.has_edge(u, v):
                G[u][v]["weight"] += 1
            else:
                G.add_edge(u, v, weight=1)

    if G.number_of_nodes() == 0:
        return pd.DataFrame(), pd.DataFrame()

    try:
        eig = nx.eigenvector_centrality_numpy(G, weight="weight")
    except Exception:
        eig = {n: 0.0 for n in G.nodes()}

    deg = nx.degree_centrality(G)

    nodes_df = pd.DataFrame(
        [
            {
                "user": n,
                "eigenvector": eig.get(n, 0.0),
                "degree": deg.get(n, 0.0),
                "weighted_degree": sum(d.get("weight", 1) for _, _, d in G.edges(n, data=True)),
            }
            for n in G.nodes()
        ]
    )

    nodes_df = nodes_df.sort_values("eigenvector", ascending=False).head(max_nodes)
    keep_users = set(nodes_df["user"])

    edges = []
    for u, v, d in G.edges(data=True):
        if u in keep_users and v in keep_users:
            edges.append({"source": u, "target": v, "weight": d.get("weight", 1.0)})

    edges_df = pd.DataFrame(edges)
    return nodes_df, edges_df


@st.cache_data
def build_topic_graph(
    df: pd.DataFrame,
    topic_id_col: str,
    topic_label_col: str,
    max_topics: int = 30,
):
    if topic_id_col not in df.columns:
        return None, None, None

    topic_counts = (
        df.groupby(topic_id_col)["row_id"].count().reset_index(name="n_docs")
    ).sort_values("n_docs", ascending=False)
    top_topics = topic_counts.head(max_topics)[topic_id_col].tolist()
    top_topics_set = set(top_topics)

    if topic_label_col in df.columns:
        topic_labels = (
            df[[topic_id_col, topic_label_col]]
            .drop_duplicates()
            .set_index(topic_id_col)[topic_label_col]
            .to_dict()
        )
    else:
        topic_labels = {tid: f"{topic_id_col}_{tid}" for tid in top_topics}

    author_topics = (
        df[df[topic_id_col].isin(top_topics_set)]
        .groupby("author")[topic_id_col]
        .apply(lambda x: list(set(x)))
    )

    G = nx.Graph()
    for tid in top_topics:
        size = int(topic_counts.loc[topic_counts[topic_id_col] == tid, "n_docs"].iloc[0])
        G.add_node(tid, size=size)

    for _, tlist in author_topics.items():
        if len(tlist) < 2:
            continue
        for a, b in combinations(tlist, 2):
            if a == b:
                continue
            if not (a in top_topics_set and b in top_topics_set):
                continue
            if G.has_edge(a, b):
                G[a][b]["weight"] += 1
            else:
                G.add_edge(a, b, weight=1)

    if G.number_of_nodes() == 0:
        return None, None, None

    return G, topic_counts, topic_labels

# ============================================================
# FAISS + CONTEXT
# ============================================================

def embed_query(model, text: str) -> np.ndarray:
    emb = model.encode(text, convert_to_numpy=True)
    return emb.astype("float32")


def faiss_search(vector: np.ndarray, k: int = 5):
    """Query the FAISS service for the currently selected corpus.

    The index name comes from SUBREDDIT_CONFIG[<corpus>]["faiss_index"], set
    by main() into st.session_state; corpora without one use the service's
    default index (the legacy single-index behaviour). FAISS pads with -1
    when it has fewer than k results, so those are dropped here.
    """
    payload = {"vector": vector.tolist(), "k": int(k)}
    index_name = st.session_state.get("faiss_index_name")
    if index_name:
        payload["index"] = index_name
    resp = requests.post(FAISS_API_URL, json=payload, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    indices = data.get("results") or data.get("indices")
    if indices is None:
        raise KeyError(f"FAISS response missing 'indices'/'results' keys: {data.keys()}")
    pairs = [(i, d) for i, d in zip(indices[0], data["distances"][0]) if i is not None and int(i) >= 0]
    return [i for i, _ in pairs], [d for _, d in pairs]


def _is_thread_corpus(df: pd.DataFrame) -> bool:
    """True for the full-threads corpus (units are submissions/comments with depth),
    False for propositions corpora. Gates every threads-only control."""
    if "type" not in df.columns or "depth" not in df.columns:
        return False
    vals = set(df["type"].dropna().astype(str).unique())
    return bool(vals) and vals <= {"submission", "comment"}


def get_thread_context(df: pd.DataFrame, thread_id, exclude_row_id=None, limit=10):
    if "thread_id" not in df.columns:
        return pd.DataFrame()

    ctx = df[df["thread_id"] == thread_id].copy()
    if exclude_row_id is not None:
        ctx = ctx[ctx["row_id"] != exclude_row_id]

    if "created_dt" in ctx.columns:
        try:
            if "score" in ctx.columns:
                ctx = ctx.sort_values(["created_dt", "score"], ascending=[True, False])
            else:
                ctx = ctx.sort_values(["created_dt"], ascending=[True])
        except Exception:
            if "score" in ctx.columns:
                ctx = ctx.sort_values("score", ascending=False)
    elif "score" in ctx.columns:
        ctx = ctx.sort_values("score", ascending=False)

    return ctx.head(limit)


def build_rag_context(df: pd.DataFrame, indices, max_chars=3000):
    snippets = []
    total_len = 0
    for idx in indices:
        row = df.iloc[int(idx)]
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        meta = []
        if "author" in df.columns:
            meta.append(f"by {row.get('author', '[unknown]')}")
        if "subreddit" in df.columns:
            meta.append(f"r/{row.get('subreddit', '')}")
        if "year" in df.columns and not pd.isna(row.get("year")):
            meta.append(str(int(row.get("year"))))
        meta_str = " · ".join([m for m in meta if m])

        chunk = text
        if meta_str:
            chunk = f"[{meta_str}]\n{chunk}"

        if total_len + len(chunk) > max_chars:
            break
        snippets.append(chunk)
        total_len += len(chunk)

    return "\n\n---\n\n".join(snippets)

# ============================================================
# LEXICAL HELPERS
# ============================================================

def bm25_search(query: str, bm25_index, k: int = 20):
    if bm25_index is None:
        return []

    q_terms = tokenize_query(query)
    if not q_terms:
        return []

    idf = bm25_index["idf"]
    doc_term_freqs = bm25_index["doc_term_freqs"]
    doc_lens = bm25_index["doc_lens"]
    avgdl = bm25_index["avgdl"]

    k1 = 1.5
    b = 0.75

    scores = np.zeros(len(doc_term_freqs), dtype="float32")

    for term in set(q_terms):
        term_idf = idf.get(term)
        if term_idf is None:
            continue
        for doc_idx, tf_map in enumerate(doc_term_freqs):
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            dl = doc_lens[doc_idx]
            denom = tf + k1 * (1 - b + b * dl / avgdl)
            scores[doc_idx] += term_idf * ((tf * (k1 + 1)) / denom)

    nonzero_idx = np.nonzero(scores)[0]
    if len(nonzero_idx) == 0:
        return []

    ranked = sorted(
        [(int(i), float(scores[i])) for i in nonzero_idx],
        key=lambda x: x[1],
        reverse=True,
    )
    return ranked[:k]


def boolean_and_search(query: str, df: pd.DataFrame, k: int = 50):
    q_terms = tokenize_query(query)
    if not q_terms:
        return []

    hits = []
    texts = df["text_lower"].astype(str).tolist()
    for idx, doc in enumerate(texts):
        ok = True
        for t in q_terms:
            if t not in doc:
                ok = False
                break
        if not ok:
            continue
        hits.append(idx)
        if len(hits) >= k * 5:
            break

    return hits

# ============================================================
# CONCEPT NETWORK
# ============================================================

def build_concept_network_figure(texts, max_nodes=30, min_edge_weight=1):
    tokens_per_doc = []
    global_counts = Counter()

    for t in texts:
        if not isinstance(t, str):
            continue
        toks = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_]+", t)]
        toks = [w for w in toks if w not in STOPWORDS and len(w) > 2]
        if not toks:
            continue
        toks = list(set(toks))
        tokens_per_doc.append(toks)
        global_counts.update(toks)

    if not global_counts:
        return None

    top_terms = {w for w, _ in global_counts.most_common(max_nodes)}

    G = nx.Graph()
    for w in top_terms:
        G.add_node(w, freq=global_counts[w])

    for toks in tokens_per_doc:
        toks = [w for w in toks if w in top_terms]
        for a, b in combinations(toks, 2):
            if a == b:
                continue
            if G.has_edge(a, b):
                G[a][b]["weight"] += 1
            else:
                G.add_edge(a, b, weight=1)

    to_drop = [
        (u, v) for u, v, d in G.edges(data=True)
        if d.get("weight", 0) < min_edge_weight
    ]
    G.remove_edges_from(to_drop)

    if len(G.nodes) == 0:
        return None

    pos = nx.spring_layout(G, k=0.7, iterations=50, seed=42)

    edge_x, edge_y = [], []
    for u, v, data in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x += [x0, x1, None]
        edge_y += [y0, y1, None]

    degrees = dict(G.degree())
    node_x, node_y, node_text, node_size, node_color = [], [], [], [], []
    for node, (x, y) in pos.items():
        node_x.append(x)
        node_y.append(y)
        node_text.append(f"{node} (freq={global_counts[node]}, deg={degrees[node]})")
        node_size.append(10 + 2 * np.log1p(global_counts[node]))
        node_color.append(degrees[node])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        hoverinfo="none",
        line=dict(width=1),
    )
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[n for n in G.nodes()],
        hovertext=node_text,
        hoverinfo="text",
        textposition="top center",
        marker=dict(
            size=node_size,
            color=node_color,
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title="Degree"),
        ),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin=dict(l=10, r=10, t=30, b=10),
        title="Concept co-occurrence network (current results)",
    )
    return fig

# ============================================================
# UI TABS
# ============================================================

def _thread_neighbours(df: pd.DataFrame, row: pd.Series):
    """(parent_row|None, replies_df) for a unit in the threads corpus."""
    if not _is_thread_corpus(df) or "parent_id" not in df.columns:
        return None, pd.DataFrame()
    tid = row.get("thread_id")
    my_id = row.get("comment_id") if row.get("type") == "comment" else tid
    thread = df[df["thread_id"] == tid]
    parent = None
    if row.get("type") == "comment":
        pid = row.get("parent_id")
        cand = thread[(thread["comment_id"] == pid)] if pd.notna(pid) else thread.iloc[0:0]
        if cand.empty:
            cand = thread[thread["type"] == "submission"]
        if not cand.empty:
            parent = cand.iloc[0]
    replies = thread[(thread["parent_id"] == my_id) & (thread["type"] == "comment")]
    if "created_dt" in replies.columns:
        replies = replies.sort_values("created_dt")
    return parent, replies


def _unit_line(r: pd.Series, subreddit_key: str, corpus_path: str, max_chars: int = 220) -> str:
    tags = get_tags_for_doc(subreddit_key, corpus_path, int(r["row_id"]))
    typ = "📄" if r.get("type") == "submission" else f"💬 d{int(r.get('depth', 0))}"
    txt = str(r.get("text", "")).replace("\n", " ")
    txt = txt[:max_chars] + ("…" if len(txt) > max_chars else "")
    tag_s = f"  ·  tags: {', '.join(tags)}" if tags else "  ·  (untagged)"
    return f"{typ} `{r.get('author', '[unknown]')}` — {txt}{tag_s}"


def _kind_select(key: str):
    kind = st.selectbox(
        "Kind of tag", ["(not sure)"] + list(kb.T.KINDS.keys()),
        format_func=lambda k: k if k == "(not sure)" else f"{kb.T.KINDS[k]['label']}: {kb.T.KINDS[k]['help']}",
        key=key,
    )
    return None if kind == "(not sure)" else kind


def _finish_tagging(df, row, subreddit_key, corpus_path, model, vocab_df, vocab_emb, raw_tag_labels, legacy_parent, typed_actions):
    """Shared tail of both tabs: schema checks, legacy write, typed assertions, canonicalisation log."""
    onto = load_kb() if config.ONTOLOGY_NODES_PATH.exists() else None
    if onto is not None:
        existing = get_tags_for_doc(subreddit_key, corpus_path, int(row["row_id"]))
        raw_tag_labels, problems = kb.check_assignment(onto, raw_tag_labels, existing)
        for pmsg in problems:
            st.warning(pmsg)
        if not raw_tag_labels:
            return
    ok, msg = add_tags_to_doc(subreddit_key, corpus_path, row, ", ".join(raw_tag_labels), legacy_parent)
    if not ok:
        st.warning(msg)
        return
    st.success(msg)
    try:
        typed_actions()
    except Exception as e:
        st.warning(f"Typed ontology not updated: {e}")
    if vocab_df is not None and vocab_emb is not None:
        canon_rows = []
        _, canon_details, canon_msg = canonicalize_input_labels_detailed(
            ", ".join(raw_tag_labels), vocab_df, vocab_emb, model, sim_threshold=0.7)
        for d in canon_details:
            canon_rows.append({"original_label": d["original_label"], "canonical_label": d["canonical_label"],
                               "similarity": d["similarity"], "subreddit_key": subreddit_key,
                               "corpus_path": corpus_path, "row_id": int(row["row_id"]),
                               "timestamp": pd.Timestamp.utcnow().isoformat()})
        if canon_rows:
            append_canonicalization_events(canon_rows)
        if canon_msg:
            st.caption("Anchor suggestions logged: " + canon_msg)


def render_tag_entry(df, row, base_key, subreddit_key, corpus_path, model,
                     user_tags_suggest_df, user_tag_labels, user_tag_emb, vocab_df, vocab_emb, gnn_df):
    """The Add-tags panel: thread context, then two tabs - Guided (the system
    proposes, the user accepts) and Ontologist (the user asserts). Both write
    the legacy user_tags/assignments files AND the typed ontology."""
    is_threads = _is_thread_corpus(df)
    onto = load_kb() if config.ONTOLOGY_NODES_PATH.exists() else None
    who = st.session_state.get("user_id", "anonymous")

    with st.expander("Add tags to this unit" if is_threads else "Add tags to this proposition", expanded=False):
        # ---------------- thread context ----------------
        if is_threads:
            parent, replies = _thread_neighbours(df, row)
            with st.container(border=True):
                st.markdown("**In this thread**")
                if parent is not None:
                    st.markdown("↑ in reply to: " + _unit_line(parent, subreddit_key, corpus_path))
                else:
                    st.caption("↑ this is the submission (thread root)")
                if replies.empty:
                    st.caption("↓ no direct replies")
                else:
                    st.markdown(f"↓ {len(replies)} direct repl{'y' if len(replies)==1 else 'ies'}:")
                    for _, rr in replies.head(5).iterrows():
                        st.markdown("&nbsp;&nbsp;&nbsp;" + _unit_line(rr, subreddit_key, corpus_path, 160))
                    if len(replies) > 5:
                        st.caption(f"… and {len(replies)-5} more")

        tab_apply, tab_guided, tab_onto = st.tabs(["Apply existing tags", "Guided: the system integrates your tags", "Ontologist: you create the relations"])

        # ================= Apply existing =================
        with tab_apply:
            if onto is None:
                st.caption("Vocabulary not available until the ontology is built.")
            else:
                vocab = _applicable(kb.vocabulary(onto))
                existing = set(get_tags_for_doc(subreddit_key, corpus_path, int(row["row_id"])))
                if vocab.empty:
                    st.caption("No task vocabulary yet. Create tags in Guided or Ontologist; they appear here for everyone to reuse.")
                else:
                    kinds_present = [k for k in list(kb.T.KINDS.keys()) + [""] if (vocab["kind"] == k).any()]
                    kind_filter = st.multiselect("Show kinds", kinds_present, default=kinds_present,
                                                 format_func=lambda k: k or "(no kind)", key=f"apply_kinds_{base_key}")
                    pool = vocab[vocab["kind"].isin(kind_filter)]
                    labels = [f"{r.label}  ·  {r.kind or 'no kind'}" for r in pool.itertuples()]
                    chosen = st.multiselect("Tags from the task vocabulary", labels, key=f"apply_pick_{base_key}",
                                            help="Type to filter. These are tags you or your collaborators already created.")
                    picked = [c.split("  ·  ")[0] for c in chosen]
                if not vocab.empty and picked:
                    for lab in picked:
                        d = vocab.loc[vocab["label"] == lab, "definition"]
                        if len(d) and str(d.iloc[0]).strip():
                            st.caption(f"{lab}: {d.iloc[0]}")
                to_apply = [t for t in (picked if not vocab.empty else []) if t not in existing]
                if existing:
                    st.caption("Already on this unit: " + ", ".join(sorted(existing)))
                if st.button("Apply tag(s)", key=f"apply_btn_{base_key}", disabled=not to_apply):
                    allowed, problems = kb.check_assignment(onto, to_apply, sorted(existing))
                    for pmsg in problems:
                        st.warning(pmsg)
                    ok, msg = (add_tags_to_doc(subreddit_key, corpus_path, row, ", ".join(allowed), "") if allowed else (False, "Nothing applied."))
                    (st.success if ok else st.warning)(msg)
                    if ok:
                        st.caption("Applied existing concepts only; nothing new was created in the ontology.")

        # ================= Guided =================
        with tab_guided:
            new_tags = st.text_input("New tag(s), comma-separated", key=f"tag_input_g_{base_key}",
                                     placeholder="e.g. agentic AI, skeptical, counter-claim")
            kind = _kind_select(f"kind_g_{base_key}")
            raw_tag_labels = [t.strip() for t in str(new_tags or "").split(",") if t.strip()]
            accepted: dict[str, list[tuple[str, str]]] = {}
            shown_props: dict[str, list[dict]] = {}

            if raw_tag_labels and onto is not None:
                src_type = kb.T.node_type_for_kind(kind)
                for raw_lab in raw_tag_labels:
                    nid, how = kb.identity_match(onto, raw_lab)
                    if nid is not None and onto.nodes[nid].label.lower() != raw_lab.lower():
                        same = st.checkbox(
                            f"'{raw_lab}' matches the existing concept **{onto.nodes[nid].label}**. Use it instead of creating a new tag.",
                            value=True, key=f"same_{base_key}_{raw_lab}",
                            help="Unticked: a separate tag is created with this exact label (treat as a different concept).",
                        )
                        if not same:
                            onto_force_new = st.session_state.setdefault("force_new_labels", set())
                            onto_force_new.add(raw_lab.lower())
                        else:
                            st.session_state.setdefault("force_new_labels", set()).discard(raw_lab.lower())
                    bridge = suggest_tags_for_typed_label(raw_lab, model, user_tags_suggest_df, user_tag_labels, user_tag_emb,
                                                          vocab_df, vocab_emb, top_k_user=3, top_k_controlled=4)
                    anchors = [(r["tag_label"], r["score"], "controlled") for r in bridge["controlled"]] + \
                              [(r["tag_label"], r["score"], "user") for r in bridge["user"]]
                    gnn_preview = get_gnn_predictions_for_label(raw_lab, gnn_df, top_k=2)
                    if gnn_preview is not None and not gnn_preview.empty:
                        anchors += [(r["predicted_control_tag"], float(r["score"]), "gnn") for _, r in gnn_preview.iterrows()]
                    props = kb.proposals(onto, raw_lab, src_type, anchors)
                    scorer = load_scorer()
                    if scorer is not None and props:
                        try:
                            vec = model.encode([raw_lab], convert_to_numpy=True, normalize_embeddings=True)[0]
                            typed = scorer.type_pairs(raw_lab, [p["target_id"] for p in props], text_vec=vec)
                            props = kb.apply_typing(props, typed)
                        except Exception as e:
                            st.caption(f"(relation model unavailable: {e})")
                    shown_props[raw_lab] = props
                    st.markdown(f"**{raw_lab}**: proposed placements")
                    if not props:
                        st.caption("no confident proposals; the tag will be created on its own (add relations later, or use the Ontologist tab).")
                        continue
                    opts = {f"{kb.USER_RELATIONS[p['relation']]} **{p['target_label']}**  ({p['score']:.2f}, {p['source']}"
                            + (f", unsure {p['p_none']:.0%}" if p.get("p_none", 0) > 0.5 else "") + ")": p for p in props}
                    chosen = st.multiselect("Tick the ones that are true", list(opts.keys()), key=f"props_{base_key}_{raw_lab}")
                    rel_alt = st.multiselect("…or accept these as *related to* instead",
                                             [k for k in opts.keys() if k not in chosen], key=f"props_rel_{base_key}_{raw_lab}")
                    accepted[raw_lab] = [(opts[c]["relation"], opts[c]["target_label"]) for c in chosen] + \
                                        [("associated", opts[c]["target_label"]) for c in rel_alt]

            if st.button("Add tag(s)", key=f"add_g_{base_key}"):
                if not raw_tag_labels:
                    st.warning("No non-empty tags given.")
                else:
                    legacy_parent = next((tgt for rels in accepted.values() for rel, tgt in rels if rel in ("is_a", "instance_of")), "")

                    def _typed_guided():
                        if onto is None:
                            return
                        forced = st.session_state.get("force_new_labels", set())
                        for raw_lab in raw_tag_labels:
                            try:
                                nid, created, kmsgs = kb.create_tag(onto, who, raw_lab, kind, force_new=raw_lab.lower() in forced)
                            except PermissionError as pe:
                                st.warning(str(pe)); continue
                            if created:
                                st.info(f"'{raw_lab}' created as a new {onto.nodes[nid].node_type}" + (f" ({kind})" if kind else "") + ".")
                            for m in kmsgs:
                                st.info("✓ " + m)
                            for rel, tgt in accepted.get(raw_lab, []):
                                dec, kmsg = kb.assert_user(onto, who, raw_lab, rel, tgt,
                                                           src_type=str(onto.nodes[nid].node_type), dst_type="class")
                                (st.info if dec else st.warning)(kmsg)
                            kb.log_proposals(who, raw_lab, str(onto.nodes[nid].node_type), kind,
                                             shown_props.get(raw_lab, []), accepted.get(raw_lab, []))

                    _finish_tagging(df, row, subreddit_key, corpus_path, model, vocab_df, vocab_emb,
                                    raw_tag_labels, legacy_parent, _typed_guided)

        # ================= Ontologist =================
        with tab_onto:
            new_tags_o = st.text_input("New tag(s), comma-separated", key=f"tag_input_o_{base_key}",
                                       placeholder="e.g. attention head")
            kind_o = _kind_select(f"kind_o_{base_key}")
            spec_o = kb.T.spec(kind_o)
            if spec_o:
                root_rel = spec_o.root_relation
                st.caption(f"A {spec_o.label} tag is a **{spec_o.node_type}**"
                           + (f", filed automatically as *{kb.USER_RELATIONS[root_rel]}* **{spec_o.label}**." if root_rel != "none" else "; it attaches to FAST or other tags through the relation below."))
                type_o = spec_o.node_type
            else:
                type_o = st.radio("No kind chosen: the tag is a…", ["class", "individual", "event"], horizontal=True,
                                  key=f"newtag_type_{base_key}",
                                  help="class = a kind of thing · individual = one specific thing · event = one happening")
            c1, c2 = st.columns([1, 2])
            rel_o = c1.selectbox("Relate it to a specific tag (optional)", list(kb.USER_RELATIONS.keys()),
                                 format_func=lambda k: kb.USER_RELATIONS[k], key=f"rel_{base_key}")
            target_o = c2.text_input("which tag", key=f"parent_tag_input_{base_key}",
                                     placeholder="e.g. skeptical, transformer, or a FAST heading; blank = no relation")
            st.caption("The kind already places the tag. Use this only for a relation to a particular tag: doomer is a kind of skeptical; attention head is part of transformer.")
            raw_o = [t.strip() for t in str(new_tags_o or "").split(",") if t.strip()]

            if st.button("Add tag(s)", key=f"add_o_{base_key}"):
                if not raw_o:
                    st.warning("No non-empty tags given.")
                else:
                    legacy_parent = target_o.strip() if target_o and rel_o in ("is_a", "instance_of", "part_of", "aspect_of") else ""

                    def _typed_onto():
                        if onto is None:
                            return
                        for raw_lab in raw_o:
                            if kind_o:
                                try:
                                    nid, created, kmsgs = kb.create_tag(onto, who, raw_lab, kind_o)
                                except PermissionError as pe:
                                    st.warning(str(pe)); continue
                                for m in kmsgs:
                                    st.info("✓ " + m)
                            else:
                                nid = kb._ensure_node(onto, raw_lab, type_o, who)
                            if target_o and target_o.strip():
                                dec, kmsg = kb.assert_user(onto, who, raw_lab, rel_o, target_o.strip(),
                                                           src_type=str(onto.nodes[nid].node_type), dst_type="class")
                                (st.info if dec else st.warning)(kmsg)
                            else:
                                st.info(f"'{raw_lab}' is a {onto.nodes[nid].node_type} node; no relation asserted.")

                    _finish_tagging(df, row, subreddit_key, corpus_path, model, vocab_df, vocab_emb,
                                    raw_o, legacy_parent, _typed_onto)


# ---------------------------------------------------------------------------
# Ontology tab: the global user tag graph
# ---------------------------------------------------------------------------
_KIND_COLOR = {"topic": "#f59e0b", "actor": "#fb7185", "stance": "#34d399", "frame": "#a78bfa",
               "discursive_role": "#22d3ee", "event": "#facc15", None: "#f59e0b"}
_FAST_COLOR, _TASK_COLOR = "#38bdf8", "#10b981"
_REL_STYLE = {"is_a": ("#38bdf8", "solid", 2.0), "instance_of": ("#38bdf8", "solid", 1.5), "part_of": ("#f59e0b", "dash", 2.0),
              "aspect_of": ("#a78bfa", "solid", 1.5), "member_of": ("#fb7185", "dash", 1.5), "has_version": ("#94a3b8", "dot", 1.0),
              "equivalent": ("#34d399", "solid", 2.5), "associated": ("#c4b5fd", "dot", 1.0),
              "broader_unclassified": ("#64748b", "dot", 1.0)}


def _living_graph(onto, user: str | None, *, fast_hops: int = 1, max_nodes: int = 400):
    """Node ids for the living graph: task roots and seeds, every user node, the
    FAST nodes they connect to, and `fast_hops` of FAST neighbourhood around
    those (shared layer plus the user's overlay)."""
    from tagsynapse.ontology import SHARED, overlay
    layers = (SHARED, overlay(user)) if user else (SHARED,)
    core = {nid for nid, n in onto.nodes.items() if nid.startswith("user:") or nid.startswith("task:")}
    frontier = set(core)
    chosen = set(core)
    for hop in range(fast_hops + 1):
        nxt = set()
        for e in onto.edges.values():
            if e.layer not in layers or e.rel in ("coUsedWith", "semantic_neighbor"):
                continue
            if e.src in frontier and e.dst not in chosen:
                nxt.add(e.dst)
            if e.dst in frontier and e.src not in chosen:
                nxt.add(e.src)
        if hop == 0:
            chosen |= nxt           # direct FAST attachments always included
        else:
            budget = max_nodes - len(chosen)
            if budget <= 0:
                break
            chosen |= set(sorted(nxt)[:budget])
        frontier = nxt
    edges = [e for e in onto.edges.values() if e.layer in layers and e.src in chosen and e.dst in chosen
             and e.rel not in ("coUsedWith", "semantic_neighbor")]
    return chosen, edges


def tab_ontology(onto, user: str | None):
    st.subheader("Ontology: the global user tag graph")
    if onto is None:
        st.info("The typed ontology has not been built yet (run tagging/import_fast_ontology.py).")
        return

    # ---------------- structure stats ----------------
    nodes = onto.nodes
    n_fast = sum(1 for n in nodes.values() if n.provenance == "fast")
    n_task = sum(1 for n in nodes.values() if n.provenance == "task")
    n_user = sum(1 for n in nodes.values() if n.provenance.startswith("user:"))
    by_kind = Counter(n.kind or "(no kind)" for n in nodes.values() if n.provenance.startswith("user:"))
    rel_counts = Counter(e.rel for e in onto.edges.values())
    user_edges = Counter(e.rel for e in onto.edges.values() if e.provenance.startswith("user:"))
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("FAST concepts", f"{n_fast:,}")
    c2.metric("Task categories", f"{n_task:,}")
    c3.metric("User tags", f"{n_user:,}")
    c4.metric("User relations", f"{sum(user_edges.values()):,}")
    if by_kind:
        st.caption("User tags by kind: " + ", ".join(f"{k} {v}" for k, v in by_kind.most_common()))
    st.caption("All typed edges: " + ", ".join(f"{k} {v:,}" for k, v in rel_counts.most_common()))

    try:
        if config.USER_ASSERTIONS_PATH.exists():
            log = _read_log(config.USER_ASSERTIONS_PATH, kb.ASSERTION_COLS)
            log["accepted"] = log["accepted"].astype(str).str.lower().isin(["true", "1"])
            acc = int(log["accepted"].sum()); ref = int((~log["accepted"].astype(bool)).sum())
            refusals = Counter(v for vs in log.loc[~log["accepted"].astype(bool), "violations"].dropna() for v in str(vs).split("|") if v)
            st.caption(f"Assertions: {acc} accepted, {ref} refused" + (f" ({', '.join(f'{k} {v}' for k, v in refusals.most_common())})" if refusals else ""))
    except Exception:
        pass

    # ---------------- graph ----------------
    cc1, cc2, cc3 = st.columns([1, 1, 2])
    fast_hops = cc1.slider("FAST neighbourhood (hops)", 0, 2, 1, key="onto_hops")
    max_nodes = cc2.slider("Max nodes", 50, 800, 300, step=50, key="onto_max")
    rels = cc3.multiselect("Relations to draw", list(_REL_STYLE.keys()),
                           default=[r for r in _REL_STYLE if r != "associated"], key="onto_rels")

    chosen, edges = _living_graph(onto, user, fast_hops=fast_hops, max_nodes=max_nodes)
    edges = [e for e in edges if e.rel in rels]
    if len(chosen) <= len([n for n in chosen if n.startswith("task:")]):
        st.info("No user tags yet. Tag a few units and the graph appears here.")
        return

    G = nx.Graph()
    for nid in chosen:
        G.add_node(nid)
    for e in edges:
        G.add_edge(e.src, e.dst)
    pos = nx.spring_layout(G, seed=7, k=1.2 / max(1, len(G)) ** 0.5)

    fig = go.Figure()
    for rel, (color, dash, width) in _REL_STYLE.items():
        xs, ys = [], []
        for e in edges:
            if e.rel != rel:
                continue
            x0, y0 = pos[e.src]; x1, y1 = pos[e.dst]
            xs += [x0, x1, None]; ys += [y0, y1, None]
        if xs:
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=rel, hoverinfo="skip",
                                     line=dict(color=color, width=width, dash=dash), opacity=0.8))

    def node_color(n):
        if n.provenance == "fast":
            return _FAST_COLOR
        if n.provenance == "task":
            return _TASK_COLOR
        return _KIND_COLOR.get(n.kind, _KIND_COLOR[None])

    def node_symbol(n):
        return {"class": "circle", "individual": "square", "event": "diamond"}.get(str(n.node_type), "circle")

    groups = {"FAST concept": [], "task category": [], "user tag": []}
    for nid in chosen:
        n = nodes[nid]
        grp = "FAST concept" if n.provenance == "fast" else "task category" if n.provenance == "task" else "user tag"
        groups[grp].append(nid)
    for grp, ids in groups.items():
        if not ids:
            continue
        fig.add_trace(go.Scatter(
            x=[pos[i][0] for i in ids], y=[pos[i][1] for i in ids], mode="markers+text", name=grp,
            text=[nodes[i].label if (grp != "FAST concept" or len(ids) <= 60) else "" for i in ids],
            textposition="top center", textfont=dict(size=10),
            marker=dict(size=[14 if grp != "FAST concept" else 9 for _ in ids],
                        color=[node_color(nodes[i]) for i in ids],
                        symbol=[node_symbol(nodes[i]) for i in ids],
                        line=dict(width=1, color="#0f172a")),
            hovertext=[f"{nodes[i].label}<br>type: {nodes[i].node_type}<br>kind: {nodes[i].kind or '·'}<br>provenance: {nodes[i].provenance}"
                       for i in ids],
            hoverinfo="text",
        ))
    fig.update_layout(height=640, showlegend=True, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      legend=dict(orientation="h", y=-0.02), plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Circles are classes, squares individuals, diamonds events. Blue nodes are FAST concepts, green the task categories, "
               "other colours user tags by kind. Solid blue edges are kinds and instances, dashed amber parts, purple aspects, "
               "grey dotted FAST links not yet typed.")

    # ---------------- assertion log ----------------
    with st.expander("Assertion log", expanded=False):
        if config.USER_ASSERTIONS_PATH.exists():
            log = _read_log(config.USER_ASSERTIONS_PATH, kb.ASSERTION_COLS).sort_values("timestamp", ascending=False)
            st.dataframe(log[["timestamp", "user", "src_label", "relation", "dst_label", "accepted", "promoted", "violations"]],
                         use_container_width=True, hide_index=True)
        else:
            st.caption("No assertions yet.")
    with st.expander("Unclassified FAST links (the queue)", expanded=False):
        qp = config.TAG_DATA_DIR / "queue_predictions.csv"
        if qp.exists():
            q = pd.read_csv(qp)
            st.caption(f"{len(q):,} FAST broader links not typed by rule; the relation model's prediction and confidence for each.")
            st.caption("Predicted: " + ", ".join(f"{k} {v:,}" for k, v in q["predicted"].value_counts().items()))
            st.dataframe(q.sort_values("prob", ascending=False).head(40)[["src_label", "dst_label", "predicted", "prob"]],
                         use_container_width=True, hide_index=True)
        else:
            qp = config.TAG_DATA_DIR / "ontology_unclassified_queue.csv"
            if qp.exists():
                q = pd.read_csv(qp)
                st.caption(f"{len(q):,} FAST broader links whose type is not yet determined (train the relation model to type them).")
                st.dataframe(q.sample(min(25, len(q)), random_state=1)[["src_label", "dst_label"]], use_container_width=True, hide_index=True)
            else:
                st.caption("Queue not built.")
    rp = config.TAG_DATA_DIR / "relation_model_report.json"
    if rp.exists():
        try:
            import json as _json
            rep = _json.loads(rp.read_text())["report"]
            st.caption(f"Relation model: held-out accuracy {rep['accuracy']:.2f}, macro-F1 {rep['macro_f1']}, "
                       + ", ".join(f"{k} F1 {v['f1']}" for k, v in rep["per_class"].items()))
        except Exception:
            pass
    pl = config.PROPOSAL_LOG_PATH
    if pl.exists():
        try:
            plog = _read_log(pl, kb.PROPOSAL_COLS); plog["accepted"] = plog["accepted"].astype(str).str.lower().isin(["true", "1"])
            by_src = plog.groupby("source")["accepted"].agg(["mean", "size"]).rename(columns={"mean": "acceptance", "size": "shown"})
            st.caption("Proposal acceptance by source: " + ", ".join(f"{i} {r.acceptance:.0%} of {int(r.shown)}" for i, r in by_src.iterrows()))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Coding tab: sort, count, collocate
# ---------------------------------------------------------------------------
def _show_units(df: pd.DataFrame, row_ids, subreddit_key: str, corpus_path: str, limit: int = 40):
    sub = df[df["row_id"].isin(list(row_ids))]
    if "thread_id" in sub.columns and "created_dt" in sub.columns:
        sub = sub.sort_values(["thread_id", "created_dt"])
    for _, r in sub.head(limit).iterrows():
        hdr = f"`row_id={int(r['row_id'])}` · `{r.get('author', '[unknown]')}`"
        if _is_thread_corpus(df):
            hdr += " · 📄 submission" if r.get("type") == "submission" else f" · 💬 depth {int(r.get('depth', 0))}"
        own = get_tags_for_doc(subreddit_key, corpus_path, int(r["row_id"]))
        if own:
            hdr += f" · tags: {', '.join(own)}"
        st.markdown(hdr)
        st.markdown(str(r.get("text", ""))[:600] + ("…" if len(str(r.get("text", ""))) > 600 else ""))
        st.markdown("---")
    if len(sub) > limit:
        st.caption(f"… {len(sub) - limit} more not shown; download the table for all.")


def tab_coding(df: pd.DataFrame, subreddit_key: str, corpus_path: str, onto):
    st.subheader("Coding: sort, count, collocate")
    assign = load_tag_assignments()
    table = coding.coding_table(assign, df, subreddit_key, corpus_path, onto, kb.resolve)
    if table.empty:
        st.info("No tags on this corpus yet.")
        return
    if _is_thread_corpus(df) and "carrier" in table.columns and (table["carrier"] != "unit").any():
        if st.checkbox("Count subtree and thread codes for every unit beneath them", value=True, key="cod_carriers"):
            table = discourse.expand_subtree_assignments(table, df)

    f1, f2, f3, f4 = st.columns(4)
    users = sorted(table["user"].dropna().unique())
    kinds = sorted(k for k in table["kind"].dropna().unique())
    threads = sorted(table["thread_id"].dropna().astype(str).unique())
    sel_users = f1.multiselect("Tagger", users, default=[], key="cod_users")
    sel_kinds = f2.multiselect("Kind", kinds, default=[], key="cod_kinds")
    sel_threads = f3.multiselect("Thread", threads, default=[], key="cod_threads",
                                 format_func=lambda t: (df.loc[df["thread_id"] == t, "title"].iloc[0][:50] if "title" in df.columns and (df["thread_id"] == t).any() else t))
    expand_hier = f4.checkbox("Count a tag as any kind of it", value=True, key="cod_expand",
                              help="A unit tagged 'hype-critical' also counts for 'skeptical' if hype-critical is a kind of skeptical.")
    view = table.copy()
    if sel_users:
        view = view[view["user"].isin(sel_users)]
    if sel_kinds:
        view = view[view["kind"].isin(sel_kinds)]
    if sel_threads:
        view = view[view["thread_id"].astype(str).isin(sel_threads)]
    st.caption(f"{len(view):,} assignments · {view['row_id'].nunique():,} units · {view['thread_id'].nunique():,} threads · "
               f"{view['user'].nunique()} tagger(s) · {view['tag_label'].nunique()} distinct tags")

    st.markdown("#### Inter-coder agreement")
    excl = {name: k.exclusive for name, k in _T.SCHEMA.kinds.items()}
    agr = coding.agreement(view, excl)
    if agr.empty or agr["n_units"].sum() == 0:
        st.caption("Needs units coded by at least two coders. Exclusive kinds report Krippendorff's alpha; the rest mean Jaccard.")
    else:
        st.dataframe(agr, use_container_width=True, hide_index=True)
        st.caption("alpha: 1 = perfect agreement, 0 = chance (exclusive kinds). Jaccard: overlap of coders' tag sets per unit (non-exclusive kinds).")

    st.markdown("#### Tag frequencies")
    by = st.radio("Count by", ["user", "community", "thread", "kind", "type"], horizontal=True, key="cod_by")
    piv = coding.counts_by(view, by)
    if not piv.empty:
        st.dataframe(piv, use_container_width=True)
        st.download_button("Download counts (CSV)", piv.to_csv().encode(), f"tag_counts_by_{by}.csv", key="cod_dl_counts")

    st.markdown("#### Co-occurrence")
    level = st.radio("Tags that occur together within the same…", ["unit", "thread", "author"], horizontal=True, key="cod_level")
    co = coding.cooccurrence(view, level)
    if co.empty:
        st.caption("No co-occurring pairs at this level yet.")
    else:
        st.dataframe(co.head(50).style.format({"jaccard": "{:.2f}", "pmi": "{:.2f}"}), use_container_width=True, hide_index=True)

    st.markdown("#### Collocation")
    all_tags = sorted(view["tag_label"].unique())
    c1, c2, c3 = st.columns([2, 2, 1])
    tags_a = c1.multiselect("Units carrying any of…", all_tags, key="cod_a")
    tags_b = c2.multiselect("…together with any of (optional)", all_tags, key="cod_b")
    clevel = c3.radio("within the same", ["unit", "thread"], key="cod_clevel")
    if tags_a:
        A = coding.expand_tags(onto, tags_a, resolve=kb.resolve) if expand_hier else set(tags_a)
        B = coding.expand_tags(onto, tags_b, resolve=kb.resolve) if (expand_hier and tags_b) else set(tags_b)
        hits = coding.collocate(view, A, B, level=clevel)
        if hits.empty:
            st.info("Nothing matches.")
        else:
            key = coding.LEVEL_KEY[clevel]
            st.write(f"**{len(hits):,}** {clevel}(s) match" + (f" (expanded: {', '.join(sorted(A))[:200]})" if expand_hier and len(A) > len(tags_a) else ""))
            st.dataframe(hits, use_container_width=True, hide_index=True)
            st.download_button("Download matches (CSV)", hits.to_csv(index=False).encode(), "collocation.csv", key="cod_dl_colloc")
            if clevel == "unit":
                _show_units(df, hits[key].tolist(), subreddit_key, corpus_path)
            else:
                rows = view[view["thread_id"].isin(hits[key])]["row_id"].unique()
                _show_units(df, rows, subreddit_key, corpus_path)

    if _is_thread_corpus(df):
        st.markdown("#### Discourse relations")
        st.caption("Relations coded between units in the thread view (disputes, supports, elaborates, asks, restates, concedes).")
        edges = discourse.current_edges()
        edges = edges[(edges["subreddit_key"] == subreddit_key) & (edges["corpus_path"] == corpus_path)] if not edges.empty else edges
        if edges.empty:
            st.caption("None yet. Open a thread (results as threads), tick two units, and code the relation between them.")
        else:
            st.caption("Coded: " + ", ".join(f"{k} {v}" for k, v in edges["relation"].value_counts().items()))
            d1, d2, d3 = st.columns([1, 2, 2])
            rel_f = d1.selectbox("Relation", ["(any)"] + list(_T.SCHEMA.discourse_relations), key="cod_rel")
            src_t = d2.multiselect("Source unit tagged…", all_tags, key="cod_src_tags")
            dst_t = d3.multiselect("…target unit tagged", all_tags, key="cod_dst_tags")
            S_ = coding.expand_tags(onto, src_t, resolve=kb.resolve) if (expand_hier and src_t) else set(src_t)
            T_ = coding.expand_tags(onto, dst_t, resolve=kb.resolve) if (expand_hier and dst_t) else set(dst_t)
            pairs = discourse.coded_pairs(edges, view, None if rel_f == "(any)" else rel_f, S_, T_)
            if pairs.empty:
                st.info("No coded pairs match.")
            else:
                st.write(f"**{len(pairs):,}** coded pair(s)")
                st.dataframe(pairs, use_container_width=True, hide_index=True)
                st.download_button("Download pairs (CSV)", pairs.to_csv(index=False).encode(), "discourse_pairs.csv", key="cod_dl_pairs")
                for _, pr in pairs.head(10).iterrows():
                    with st.container(border=True):
                        st.markdown(f"**{pr.relation}**  ·  {pr.user}")
                        st.markdown("source · " + _unit_line(df[df.row_id == pr.src_row_id].iloc[0], subreddit_key, corpus_path, 300))
                        st.markdown("target · " + _unit_line(df[df.row_id == pr.dst_row_id].iloc[0], subreddit_key, corpus_path, 300))
        with st.expander("Reply-structure heuristic (tags on parent and direct reply, no coded relation needed)", expanded=False):
            r1, r2 = st.columns(2)
            tp = r1.multiselect("Parent tagged…", all_tags, key="cod_rp")
            tc = r2.multiselect("…and the reply tagged", all_tags, key="cod_rc")
            if tp and tc:
                P = coding.expand_tags(onto, tp, resolve=kb.resolve) if expand_hier else set(tp)
                C = coding.expand_tags(onto, tc, resolve=kb.resolve) if expand_hier else set(tc)
                pairs = coding.reply_pairs(view, df, P, C)
                st.write(f"**{len(pairs):,}** reply pair(s)")
                st.dataframe(pairs, use_container_width=True, hide_index=True)

    with st.expander("Full coding table", expanded=False):
        show_cols = [c for c in ["row_id", "tag_label", "kind", "user", "timestamp", "thread_id", "author", "type", "depth", "created_dt"] if c in view.columns]
        st.dataframe(view[show_cols].sort_values(["thread_id", "row_id"]), use_container_width=True, hide_index=True)
        st.download_button("Download coding table (CSV)", view[show_cols].to_csv(index=False).encode(), "coding_table.csv", key="cod_dl_table")


# ---------------------------------------------------------------------------
# Vocabulary tab: author the task ontology top-down, revise it, see what came bottom-up
# ---------------------------------------------------------------------------
def tab_vocabulary(onto, df, subreddit_key, corpus_path):
    st.subheader("Vocabulary: the task ontology, top-down and bottom-up")
    if onto is None:
        st.info("The typed ontology has not been built yet.")
        return
    who = st.session_state.get("user_id", "anonymous")
    assign = load_tag_assignments()
    counts = assign["tag_label"].value_counts() if not assign.empty else pd.Series(dtype=int)

    sch = _T.SCHEMA
    with st.expander(f"Schema (version {sch.version}): the kinds of tag and how each behaves", expanded=False):
        st.caption("Set before coding, revisable after. See docs/TASK_SCHEMA.md for what each control does.")
        g1, g2 = st.columns(2)
        promote_k = g1.number_input("Coders needed to share a gated tag or relation", 1, 10, int(sch.promote_k), key="sch_k")
        sat_win = g2.number_input("Saturation window (assignments)", 20, 1000, int(sch.saturation_window), step=10, key="sch_win")
        new_specs = {}
        for name, k in sch.kinds.items():
            with st.container(border=True):
                c0, c1, c2, c3 = st.columns([1.2, 1, 1, 1])
                c0.markdown(f"**{k.label}**  \n<span style='color:#888;font-size:0.85em'>{k.node_type}, root: {k.root_relation}</span>", unsafe_allow_html=True)
                levels = c1.number_input("levels", 1, 5, int(k.levels), key=f"sch_lv_{name}")
                attach = c1.multiselect("attach at", list(range(1, levels + 1)), default=[l for l in k.attach_levels if l <= levels] or [1], key=f"sch_at_{name}")
                exclusive = c2.checkbox("one per unit", value=k.exclusive, key=f"sch_ex_{name}")
                defreq = c2.checkbox("definition required", value=k.definition_required, key=f"sch_df_{name}")
                admission = c3.selectbox("admission", list(_S.ADMISSION), index=_S.ADMISSION.index(k.admission), key=f"sch_ad_{name}",
                                         help="closed: only top-down tags · open: anyone creates, shared at once · gated: created in your layer, shared at k coders")
                carriers = st.multiselect("attaches to", list(_S.CARRIERS), default=k.carriers, key=f"sch_ca_{name}",
                                          help="unit today; span, subtree, thread and pair arrive with the thread view")
                new_specs[name] = _S.KindSpec(k.label, k.node_type, int(levels), sorted(attach) or [1], bool(exclusive), carriers or ["unit"],
                                              admission, k.root_relation, k.width_warn, bool(defreq), k.automation, list(k.seeds), k.help)
        st.markdown("**Add a kind**")
        a1, a2, a3, a4 = st.columns([1.2, 1, 1, 1])
        nk_label = a1.text_input("label", key="sch_new_label", placeholder="e.g. Emotion")
        nk_type = a2.selectbox("node type", list(_S.NODE_TYPES), key="sch_new_type")
        nk_root = a3.selectbox("root relation", list(_S.ROOT_RELATIONS), key="sch_new_root")
        nk_adm = a4.selectbox("admission ", list(_S.ADMISSION), index=2, key="sch_new_adm")
        if st.button("Save schema", key="sch_save"):
            new = _S.Schema(version=sch.version, promote_k=int(promote_k), saturation_window=int(sat_win),
                            kinds=dict(new_specs), relations=list(sch.relations), discourse_relations=list(sch.discourse_relations))
            if nk_label.strip():
                key = nk_label.strip().lower().replace(" ", "_")
                new.kinds[key] = _S.KindSpec(nk_label.strip(), nk_type, 2, [1], False, ["unit"], nk_adm,
                                            nk_root if nk_type == "class" or nk_root != "is_a" else "instance_of", 12, True, "propose", [], "")
            errs = new.validate()
            if errs:
                st.warning("Not saved: " + "; ".join(errs))
            else:
                _S.save_schema(new)
                _T.set_schema(new)
                _T.ensure_task_roots(onto)
                st.success(f"Schema saved as version {new.version}. New kinds get their roots now.")

    # ---------------- values: the predefined categories and values of each kind ----------------
    with st.expander("Values: the predefined categories and values of each kind", expanded=False):
        editable = [k for k, spec in sch.kinds.items() if spec.root_relation != "none"]
        vk = st.selectbox("Kind", editable, format_func=lambda k: sch.kinds[k].label, key="val_kind")
        vspec = sch.kinds[vk]
        recs = _S.seed_records(vspec)
        ids = {r["label"]: (r["id"] or _T.seed_id(vk, r["label"])) for r in recs}
        parent_labels = {r["parent"] for r in recs if r["parent"]}
        two_level = vspec.levels >= 2
        st.caption(("Two levels: categories, and values within each category. " if two_level else "One level: a list of values. ")
                   + "Edit cells, add rows at the bottom, delete rows with the row selector. Renaming keeps a value's identity: "
                   "what was coded with the old label still counts. Deleting retires a value: it leaves the pickers, its codings stay.")
        cats_df = pd.DataFrame([{"id": ids[r["label"]], "label": r["label"], "definition": r["definition"] or ""}
                                for r in recs if r["label"] in parent_labels or (two_level and not r["parent"])],
                               columns=["id", "label", "definition"])
        vals_df = pd.DataFrame([{"id": ids[r["label"]], "category": r["parent"] or "", "label": r["label"], "definition": r["definition"] or ""}
                                for r in recs if not (two_level and (r["label"] in parent_labels or not r["parent"]))],
                               columns=["id", "category", "label", "definition"])
        if two_level:
            st.markdown(f"**{vspec.label} categories**")
            cats_ed = st.data_editor(cats_df, num_rows="dynamic", hide_index=True, use_container_width=True, key=f"val_cats_{vk}_{sch.version}",
                                     column_config={"id": None,
                                                    "label": st.column_config.TextColumn("category", required=True),
                                                    "definition": st.column_config.TextColumn("definition", width="large")})
            cat_choices = sorted(set(cats_df["label"]) | set(str(x) for x in cats_ed["label"].dropna() if str(x).strip()))
            st.markdown(f"**{vspec.label} values**")
            vals_ed = st.data_editor(vals_df.sort_values(["category", "label"]), num_rows="dynamic", hide_index=True, use_container_width=True,
                                     key=f"val_vals_{vk}_{sch.version}",
                                     column_config={"id": None,
                                                    "category": st.column_config.SelectboxColumn("category", options=cat_choices, required=True),
                                                    "label": st.column_config.TextColumn("value", required=True),
                                                    "definition": st.column_config.TextColumn("definition", width="large")})
        else:
            cats_ed = cats_df.iloc[0:0]
            vals_ed = st.data_editor(vals_df.drop(columns=["category"]), num_rows="dynamic", hide_index=True, use_container_width=True,
                                     key=f"val_vals_{vk}_{sch.version}",
                                     column_config={"id": None, "label": st.column_config.TextColumn("value", required=True),
                                                    "definition": st.column_config.TextColumn("definition", width="large")})
            vals_ed = vals_ed.assign(category=None)
        def _rows(df):
            out = []
            for r in df.to_dict("records"):
                r = {k: (None if (v is None or (isinstance(v, float) and v != v)) else v) for k, v in r.items()}
                out.append(r)
            return out
        new_recs, errs = _S.edit_seeds(vk, recs, _rows(cats_ed), _rows(vals_ed), seed_id=_T.seed_id)
        before = {(r["id"] or _T.seed_id(vk, r["label"])): r for r in recs}
        after = {r["id"]: r for r in new_recs}
        added = [r["label"] for i, r in after.items() if i not in before]
        removed = [r["label"] for i, r in before.items() if i not in after]
        renamed = [f"{before[i]['label']} → {r['label']}" for i, r in after.items() if i in before and before[i]["label"] != r["label"]]
        moved = [f"{r['label']}: {before[i]['parent']} → {r['parent']}" for i, r in after.items() if i in before and before[i]["parent"] != r["parent"] and before[i]["label"] == r["label"]]
        redefined = [r["label"] for i, r in after.items() if i in before and (before[i]["definition"] or None) != (r["definition"] or None)]
        changes = [("added", added), ("retired", removed), ("renamed", renamed), ("moved", moved), ("redefined", redefined)]
        if any(v for _, v in changes):
            st.markdown("**Pending changes:** " + "  ·  ".join(f"{n}: {', '.join(v)}" for n, v in changes if v))
        for e in errs:
            st.warning(e)
        if st.button("Save values", key=f"val_save_{vk}", disabled=bool(errs) or not any(v for _, v in changes)):
            new_schema = _S.Schema.from_dict(sch.to_dict())
            new_schema.kinds[vk].seeds = new_recs
            _S.save_schema(new_schema)
            _T.set_schema(new_schema)
            _T.ensure_task_roots(onto)
            st.success(f"Saved as schema version {new_schema.version}.")
            st.rerun()

    sat = kb.saturation()
    if not sat.empty:
        piv = sat.pivot_table(index="window", columns="kind", values="new_codes", aggfunc="sum").fillna(0).astype(int)
        with st.expander("Saturation: new bottom-up codes per window of coding", expanded=False):
            st.caption("Open coding has saturated for a kind when its recent windows are near zero.")
            st.dataframe(piv, use_container_width=True)

    col_a, col_b = st.columns([1, 1])

    with col_a:
        st.markdown("#### Define a tag")
        st.caption("Top-down: write the codebook first. Definitions are what make a tag applicable by someone else.")
        v_label = st.text_input("Tag", key="voc_label", placeholder="e.g. techno-optimism")
        v_kind = st.selectbox("Kind", list(kb.T.KINDS.keys()), format_func=lambda k: kb.T.KINDS[k]["label"], key="voc_kind")
        v_spec = _T.spec(v_kind)
        v_level = st.selectbox("Level", list(range(1, (v_spec.levels if v_spec else 3) + 1)), key="voc_level",
                               format_func=lambda l: {1: "1 · code", 2: "2 · category", 3: "3 · theme"}.get(l, str(l)))
        v_def = st.text_area("Definition (scope note)" + (" (required for this kind)" if v_spec and v_spec.definition_required else ""),
                             key="voc_def", height=90, placeholder="What it means, when to apply it, and when not to.")
        v_rel = st.selectbox("Relation to a parent (optional)", ["(none)"] + list(kb.USER_RELATIONS.keys()),
                             format_func=lambda k: k if k == "(none)" else kb.USER_RELATIONS[k], key="voc_rel")
        v_parent = st.text_input("Parent or target", key="voc_parent",
                                 placeholder="a tag you defined, a task category, or a FAST heading")
        if st.button("Define", key="voc_define", disabled=not v_label.strip()):
            if v_spec and v_spec.definition_required and not v_def.strip():
                st.warning(f"{v_spec.label} tags need a definition before others can apply them.")
                st.stop()
            nid, created, msgs = kb.create_tag(onto, who, v_label.strip(), v_kind, method="top_down",
                                               definition=v_def.strip() or None)
            if int(v_level) != 1:
                kb.set_level(onto, who, v_label.strip(), int(v_level))
            st.success(("Created" if created else "Updated") + f" '{onto.nodes[nid].label}' (level {v_level}).")
            st.session_state.pop("voc_kind", None)      # do not carry the kind over to the next definition
            for m in msgs:
                st.info("✓ " + m)
            if v_rel != "(none)" and v_parent.strip():
                dec, kmsg = kb.assert_user(onto, who, v_label.strip(), v_rel, v_parent.strip(),
                                           src_type=str(onto.nodes[nid].node_type), dst_type="class")
                (st.info if dec else st.warning)(kmsg)

        st.markdown("#### Import a codebook (CSV)")
        st.caption("Columns: label, kind, definition, relation, parent. Rows become top-down tags.")
        up = st.file_uploader("Codebook CSV", type=["csv"], key="voc_upload", label_visibility="collapsed")
        if up is not None and st.button("Import", key="voc_import"):
            cb = pd.read_csv(up)
            n_ok = 0
            for r in cb.itertuples(index=False):
                lab = str(getattr(r, "label", "")).strip()
                if not lab:
                    continue
                kind = str(getattr(r, "kind", "") or "").strip() or None
                kind = kind if kind in kb.T.KINDS else None
                nid, created, _ = kb.create_tag(onto, who, lab, kind, method="top_down",
                                                definition=str(getattr(r, "definition", "") or "").strip() or None)
                rel = str(getattr(r, "relation", "") or "").strip(); par = str(getattr(r, "parent", "") or "").strip()
                if rel in kb.USER_RELATIONS and par:
                    kb.assert_user(onto, who, lab, rel, par, src_type=str(onto.nodes[nid].node_type), dst_type="class")
                n_ok += 1
            st.success(f"Imported {n_ok} tags.")

    with col_b:
        st.markdown("#### The vocabulary")
        show_retired = st.checkbox("Show retired tags", value=False, key="voc_retired")
        vocab = kb.vocabulary(onto, include_retired=show_retired)
        if vocab.empty:
            st.caption("Nothing defined yet.")
        else:
            vocab = vocab.copy()
            vocab["uses"] = vocab["label"].map(counts).fillna(0).astype(int)
            vocab["parents"] = vocab["label"].map(lambda l: ", ".join(
                f"{r['relation']} {r['dst']}" for r in kb.relations_of(onto, l) if r["src"] == l and r["relation"] in ("is_a", "instance_of", "part_of", "aspect_of", "member_of"))[:80])
            vocab["level"] = vocab["label"].map(lambda l: onto.nodes[kb.resolve(onto, l)].level if kb.resolve(onto, l) else 1)
            st.dataframe(vocab[["label", "kind", "level", "method", "uses", "parents", "definition", "status"]],
                         use_container_width=True, hide_index=True, height=300)
            tot = (vocab["method"] == "top_down").sum(), (vocab["method"] == "bottom_up").sum()
            st.caption(f"{tot[0]} defined top-down · {tot[1]} created bottom-up while tagging · "
                       f"{(vocab['definition'] == '').sum()} without a definition")
            st.download_button("Download vocabulary (CSV)", vocab.to_csv(index=False).encode(), "vocabulary.csv", key="voc_dl")

        st.markdown("#### Revise a tag")
        st.caption("Bottom-up: what tagging revealed. Rename keeps identity; retire keeps history; merge declares two tags one concept.")
        choices = sorted(vocab["label"].tolist()) if not vocab.empty else []
        target = st.selectbox("Tag", ["(choose)"] + choices, key="voc_target")
        if target != "(choose)" and str(kb.resolve(onto, target)).startswith("task:"):
            st.info(f"'{target}' is a predefined value of {kb.T.KINDS.get(onto.nodes[kb.resolve(onto, target)].kind, {}).get('label', 'its kind')}. "
                    "Rename, redefine, move or retire it in **Values** above.")
        elif target != "(choose)":
            node = onto.nodes[kb.resolve(onto, target)]
            rels = kb.relations_of(onto, target)
            if rels:
                st.caption("Relations: " + "; ".join(f"{r['src']} {r['relation']} {r['dst']}" for r in rels[:8]))
            r1, r2 = st.columns(2)
            new_name = r1.text_input("Rename to", key="voc_rename")
            if r1.button("Rename", key="voc_rename_btn", disabled=not new_name.strip()):
                ok, msg = kb.rename_tag(onto, who, target, new_name.strip()); (st.success if ok else st.warning)(msg)
            new_def = r2.text_area("Definition", value=node.definition or "", key="voc_def_edit", height=68)
            if r2.button("Save definition", key="voc_def_btn"):
                ok, msg = kb.set_definition(onto, who, target, new_def); (st.success if ok else st.warning)(msg)
            r3, r4 = st.columns(2)
            move_rel = r3.selectbox("Add relation", list(kb.USER_RELATIONS.keys()), format_func=lambda k: kb.USER_RELATIONS[k], key="voc_move_rel")
            move_to = r3.text_input("to", key="voc_move_to", placeholder="tag, task category or FAST heading")
            if r3.button("Add", key="voc_move_btn", disabled=not move_to.strip()):
                dec, kmsg = kb.assert_user(onto, who, target, move_rel, move_to.strip(), src_type=str(node.node_type), dst_type="class")
                (st.success if dec else st.warning)(kmsg)
            own = [r for r in rels if r["src"] == target]
            if own:
                drop = r4.selectbox("Remove relation", [f"{r['relation']} → {r['dst']}" for r in own], key="voc_drop")
                if r4.button("Remove", key="voc_drop_btn"):
                    rel, dst = drop.split(" → ", 1)
                    ok, msg = kb.retract_relation(onto, who, target, rel, dst); (st.success if ok else st.warning)(msg)
            kind_opts = ["(no kind)"] + list(kb.T.KINDS.keys())
            cur_kind = node.kind if node.kind in kb.T.KINDS else "(no kind)"
            k1, k2, k3 = st.columns([2, 1.3, 1])
            new_kind = k1.selectbox("Kind", kind_opts, index=kind_opts.index(cur_kind), key="voc_kind_edit",
                                    format_func=lambda k: k if k == "(no kind)" else kb.T.KINDS[k]["label"],
                                    help="Re-files the tag under the new kind's root; other relations and assignments stay.")
            implied = kb.T.spec(new_kind).node_type if new_kind != "(no kind)" else None
            types = ["class", "individual", "event"]
            new_type = k2.selectbox("Type", types, index=types.index(implied or str(node.node_type)), key="voc_type_edit",
                                    disabled=implied is not None, help="Set by the kind; choose freely only for a tag with no kind.")
            if (new_kind != cur_kind or new_type != str(node.node_type)) and k3.button("Re-file", key="voc_kind_btn"):
                ok, msg = kb.set_kind(onto, who, target, None if new_kind == "(no kind)" else new_kind, new_type)
                (st.success if ok else st.warning)(msg)
            spec_t = _T.spec(node.kind)
            lv_top = spec_t.levels if spec_t else 3
            lv = st.selectbox("Level", list(range(1, lv_top + 1)), index=min(node.level, lv_top) - 1, key="voc_lv_edit",
                              format_func=lambda l: {1: "1 · code", 2: "2 · category", 3: "3 · theme"}.get(l, str(l)))
            if lv != node.level and st.button("Set level", key="voc_lv_btn"):
                ok, msg = kb.set_level(onto, who, target, int(lv)); (st.success if ok else st.warning)(msg)
            r5, r6 = st.columns(2)
            merge_into = r5.selectbox("Merge into", ["(choose)"] + [c for c in choices if c != target], key="voc_merge")
            if r5.button("Merge", key="voc_merge_btn", disabled=merge_into == "(choose)"):
                ok, msg = kb.merge_tags(onto, who, target, merge_into); (st.success if ok else st.warning)(msg)
            if node.status == "active":
                if r6.button("Retire", key="voc_retire_btn"):
                    ok, msg = kb.retire_tag(onto, who, target); (st.success if ok else st.warning)(msg)
            else:
                if r6.button("Restore", key="voc_restore_btn"):
                    ok, msg = kb.retire_tag(onto, who, target, restore=True); (st.success if ok else st.warning)(msg)


# ---------------------------------------------------------------------------
# Thread view: the reply tree as the working surface
# ---------------------------------------------------------------------------
def render_thread(df, thread_id, subreddit_key, corpus_path, hit_row_ids=None, key_prefix="th"):
    """Collapsible reply tree with inline codes; select units, then code them
    (unit, subtree or thread) or code a relation between two of them."""
    hit_row_ids = set(hit_row_ids or [])
    onto = load_kb() if config.ONTOLOGY_NODES_PATH.exists() else None
    who = st.session_state.get("user_id", "anonymous")
    tree = discourse.thread_tree(df, thread_id)
    if not tree:
        st.caption("Thread not found in this corpus.")
        return
    by_id = df.set_index("row_id")
    edges = discourse.edges_for_thread(df, thread_id, subreddit_key, corpus_path)
    rel_out = {}
    for e in edges.itertuples(index=False):
        rel_out.setdefault(int(e.src_row_id), []).append(f"{e.relation} → {int(e.dst_row_id)}")
    root = by_id.loc[tree[0][0]]
    st.markdown(f"**{root.get('title', thread_id)}**  ·  {len(tree)} units  ·  {int(root.get('n_live_descendants', len(tree)-1))} comments"
                + (f"  ·  {len(hit_row_ids)} hits" if hit_row_ids else ""))
    sel_key = f"{key_prefix}_sel_{thread_id}"
    selected = set(st.session_state.get(sel_key, []))
    max_depth = st.slider("Show depth up to", 1, max(1, max(d for _, d in tree)), min(4, max(1, max(d for _, d in tree))), key=f"{key_prefix}_depth_{thread_id}")
    new_sel = []
    for rid, depth in tree:
        if depth > max_depth:
            continue
        r = by_id.loc[rid]
        tags = get_tags_for_doc(subreddit_key, corpus_path, int(rid))
        marker = "●" if rid in hit_row_ids else "○"
        indent = "&nbsp;" * 6 * depth
        txt = str(r.get("text", "")).replace("\n", " ")
        short = txt[:260] + ("…" if len(txt) > 260 else "")
        cols = st.columns([0.06, 0.94])
        chk = cols[0].checkbox("", value=rid in selected, key=f"{key_prefix}_chk_{thread_id}_{rid}", label_visibility="collapsed")
        if chk:
            new_sel.append(int(rid))
        head = f"{indent}{marker} `{rid}` **{r.get('author', '[unknown]')}**" + (" 📄" if r.get("type") == "submission" else f" d{depth}")
        if tags:
            head += "  ·  " + ", ".join(f"`{t}`" for t in tags)
        if rid in rel_out:
            head += "  ·  " + "; ".join(rel_out[rid])
        cols[1].markdown(head, unsafe_allow_html=True)
        cols[1].markdown(f"{indent}{short}", unsafe_allow_html=True)
        if len(txt) > 260:
            with cols[1].expander("full text", expanded=False):
                st.write(txt)
    st.session_state[sel_key] = new_sel
    if not new_sel:
        st.caption("Tick one unit to open its tagging panel, several to code them together, two to code a relation.")
        return

    st.markdown("---")
    if onto is not None:
        vocab = _applicable(kb.vocabulary(onto))
        c1, c2, c3 = st.columns([2, 1, 1])
        labels = [f"{v.label}  ·  {v.kind or 'no kind'}" for v in vocab.itertuples()] if not vocab.empty else []
        picked = c1.multiselect("Apply tags to the selected units", labels, key=f"{key_prefix}_apply_{thread_id}")
        carrier_opts = ["unit"]
        if any(by_id.loc[rid].get("type") == "submission" for rid in new_sel):
            carrier_opts.append("thread")
        if any(discourse.descendants(df, rid) for rid in new_sel):
            carrier_opts.append("subtree")
        carrier = c2.radio("as", carrier_opts, horizontal=True, key=f"{key_prefix}_carrier_{thread_id}",
                           help="unit: each selected unit · subtree: the unit and everything beneath it · thread: the whole thread")
        if c3.button("Apply", key=f"{key_prefix}_applybtn_{thread_id}", disabled=not picked):
            tag_labels = [p.split("  ·  ")[0] for p in picked]
            n_ok = 0
            for rid in new_sel:
                row = by_id.loc[rid].copy(); row["row_id"] = rid
                existing = get_tags_for_doc(subreddit_key, corpus_path, int(rid))
                allowed, problems = kb.check_assignment(onto, tag_labels, existing)
                for pmsg in problems:
                    st.warning(f"unit {rid}: {pmsg}")
                if allowed:
                    ok, msg = add_tags_to_doc(subreddit_key, corpus_path, row, ", ".join(allowed), "", carrier=carrier)
                    n_ok += int(ok)
            st.success(f"Applied to {n_ok} unit(s) as {carrier}.")
    if len(new_sel) == 2:
        a, b = new_sel
        allowed_rels = list(_T.SCHEMA.discourse_relations)
        r1, r2, r3 = st.columns([1, 2, 1])
        direction = r1.radio("Direction", [f"{a} → {b}", f"{b} → {a}"], key=f"{key_prefix}_dir_{thread_id}",
                             help="source → target: the source replies to, or comments on, the target")
        rel = r2.selectbox("Relation", allowed_rels, format_func=lambda x: f"{x}: {discourse.RELATION_HELP.get(x, '')}",
                           key=f"{key_prefix}_rel_{thread_id}")
        if r3.button("Code relation", key=f"{key_prefix}_relbtn_{thread_id}"):
            src, dst = (a, b) if direction.startswith(str(a)) else (b, a)
            ok, msg = discourse.code_relation(who, subreddit_key, corpus_path, src, dst, rel, allowed_rels)
            (st.success if ok else st.warning)(msg)
    if len(new_sel) == 1:
        rid = new_sel[0]
        row = by_id.loc[rid].copy(); row["row_id"] = rid
        st.markdown(f"Full tagging panel for unit `{rid}`:")
        render_tag_entry(df, row, f"{key_prefix}_{thread_id}_{rid}", subreddit_key, corpus_path,
                         st.session_state.get("_model"), *st.session_state.get("_suggest_ctx", (None, None, None, None, None)), load_gnn_predictions())


def _score_label(agg: str) -> str:
    return {"sum_top3": "sum of top-3 unit scores", "max": "best unit score", "mean": "mean unit score"}.get(agg, "score")


def render_thread_results(df, rows, subreddit_key, corpus_path):
    """Thread-mode results: rank threads from unit hits, open each as a tree."""
    agg = st.radio("Rank threads by", ["sum_top3", "max", "mean"], horizontal=True, key="thread_agg",
                   help="sum_top3 rewards several relevant turns; max finds the single best unit; mean penalises long threads")
    ranked = discourse.rank_threads(rows, df, agg=agg)
    if ranked.empty:
        st.info("No threads.")
        return
    st.caption(f"{len(ranked)} threads from {len(rows)} matching units.")
    for i, t in ranked.head(25).iterrows():
        when = t["created_dt"].strftime("%Y-%m") if pd.notna(t["created_dt"]) else ""
        with st.expander(f"#{i+1} · {t['title'][:90]}  ·  {t['n_hits']} hits / {t['n_units']} units  ·  {_score_label(agg)} {t['score']:.2f}  ·  {when}", expanded=(i == 0)):
            render_thread(df, t["thread_id"], subreddit_key, corpus_path, hit_row_ids=t["hit_row_ids"], key_prefix=f"res{i}")


# ---------------------------------------------------------------------------
# Browse the ontology: top-down retrieval
# ---------------------------------------------------------------------------
def _rows_from_ids(df, row_ids):
    sub = df[df["row_id"].isin(list(row_ids))]
    return [(i + 1, int(ix), 1.0, r) for i, (ix, r) in enumerate(sub.iterrows())]


def render_browse(df, subreddit_key, corpus_path, model, user_tags_suggest_df, user_tag_labels, user_tag_emb, vocab_df, vocab_emb):
    onto = load_kb() if config.ONTOLOGY_NODES_PATH.exists() else None
    if onto is None:
        st.caption("The ontology is not built yet.")
        return
    from tagsynapse.ontology import SHARED, overlay
    who = st.session_state.get("user_id") or None
    assign = load_tag_assignments()
    assign = assign[(assign["subreddit_key"] == subreddit_key) & (assign["corpus_path"] == corpus_path)]
    b = browse.Browser(onto, assign, kb.resolve, layers=(SHARED, overlay(who)) if who else (SHARED,))
    sel_key = f"browse_sel_{subreddit_key}"
    selection = st.session_state.setdefault(sel_key, [])          # list of (label, node_id)

    tab_kind, tab_fast = st.tabs(["By kind", "By FAST"])

    # ---------------- by kind ----------------
    with tab_kind:
        kinds = list(kb.T.KINDS.keys())
        kind = st.selectbox("Kind", kinds, format_func=lambda k: kb.T.KINDS[k]["label"], key=f"br_kind_{subreddit_key}")
        root = kb.T.root_id(kind) if kb.T.KINDS[kind]["root"] else None
        show_empty = st.checkbox("show values with no units yet", value=False, key=f"br_empty_{subreddit_key}")
        tree = b.kind_tree(kind, root, include_empty=show_empty)
        if not tree:
            st.caption("Nothing under this kind yet" + ("" if show_empty else " (tick to see empty values)") + ".")
        else:
            opts = {}
            for r in tree:
                indent = "\u2003" * r["depth"]
                lab = f"{indent}{r['label']}  ·  {r['count']}" + (f" ({r['direct']} direct)" if r["count"] != r["direct"] else "")
                opts[lab] = r
            picked = st.multiselect("Pick nodes (a category retrieves everything beneath it)", list(opts.keys()), key=f"br_pick_{subreddit_key}")
            for p in picked:
                r = opts[p]
                if r["definition"]:
                    st.caption(f"{r['label']}: {r['definition']}")
            if st.button("Add to selection", key=f"br_add_{subreddit_key}", disabled=not picked):
                for p in picked:
                    item = (opts[p]["label"], opts[p]["node_id"])
                    if item not in selection:
                        selection.append(item)
                st.session_state[sel_key] = selection

    # ---------------- by FAST ----------------
    with tab_fast:
        cur_key = f"br_fast_cur_{subreddit_key}"
        cur = st.session_state.get(cur_key)
        only_units = st.checkbox("only branches with units", value=True, key=f"br_fast_only_{subreddit_key}")
        if cur is None or cur not in onto.nodes:
            st.caption("Headings with units beneath them, most first. Click one to descend.")
            for e in b.fast_entry_points(limit=25):
                if st.button(f"{e['label']}  ·  {e['count']}", key=f"br_entry_{subreddit_key}_{e['node_id']}"):
                    st.session_state[cur_key] = e["node_id"]; st.rerun()
            q = st.text_input("or jump to a heading", key=f"br_fast_q_{subreddit_key}", placeholder="type part of a FAST heading")
            if q.strip():
                for h in kb.search_fast(onto, q, limit=12):
                    nid = kb.resolve(onto, h)
                    if st.button(f"{h}  ·  {b.count(nid)}", key=f"br_jump_{subreddit_key}_{nid}"):
                        st.session_state[cur_key] = nid; st.rerun()
        else:
            crumbs = b.breadcrumbs(cur)
            if crumbs:
                cols = st.columns(len(crumbs[0]) + 1)
                if cols[0].button("⌂ start", key=f"br_home_{subreddit_key}"):
                    st.session_state.pop(cur_key, None); st.rerun()
                for i, nid in enumerate(crumbs[0]):
                    lab = onto.nodes[nid].label
                    if nid == cur:
                        cols[i + 1].markdown(f"**{lab}**")
                    elif cols[i + 1].button(lab[:28], key=f"br_crumb_{subreddit_key}_{i}_{nid}"):
                        st.session_state[cur_key] = nid; st.rerun()
            node = onto.nodes[cur]
            st.markdown(f"**{node.label}**  ·  {b.count(cur)} units beneath" + (f"  ·  {node.definition}" if node.definition else ""))
            c1, c2 = st.columns([1, 1])
            if c1.button(f"Add '{node.label}' to selection", key=f"br_fast_add_{subreddit_key}"):
                item = (node.label, cur)
                if item not in selection:
                    selection.append(item)
                st.session_state[sel_key] = selection
            kids = b.fast_children(cur, only_with_units=only_units)
            if not kids:
                st.caption("No narrower headings" + (" with units" if only_units else "") + ".")
            for k in kids[:60]:
                tag = "" if k["provenance"] == "fast" else f"  [{k['kind'] or 'user tag'}]"
                if st.button(f"↳ {k['label']}  ·  {k['count']}{tag}" + (f"  ·  {k['n_children']} narrower" if k["n_children"] else ""),
                             key=f"br_kid_{subreddit_key}_{k['node_id']}"):
                    st.session_state[cur_key] = k["node_id"]; st.rerun()

    # ---------------- selection and retrieval ----------------
    st.markdown("---")
    if not selection:
        st.caption("Selection is empty. Add nodes from either tab; retrieval is the union or intersection of what is beneath them.")
        return
    s1, s2, s3 = st.columns([3, 1, 1])
    s1.markdown("**Selection:** " + "  ·  ".join(f"`{lab}`" for lab, _ in selection))
    mode = s2.radio("combine", ["and", "or"], horizontal=True, key=f"br_mode_{subreddit_key}", help="and: units beneath every node; or: beneath any")
    if s3.button("Clear", key=f"br_clear_{subreddit_key}"):
        st.session_state[sel_key] = []; st.rerun()
    last = st.session_state.get(f"_last_rows_{subreddit_key}")
    restrict = st.checkbox("restrict to the last search's results", value=False, key=f"br_restrict_{subreddit_key}", disabled=not last)
    sets = [b.rows_beneath(nid) for _, nid in selection]
    rows_ids = browse.combine(sets, mode)
    if restrict and last:
        rows_ids &= set(last)
    st.write(f"**{len(rows_ids):,}** units" + (" in the last search" if restrict and last else ""))
    if not rows_ids:
        return
    rows = _rows_from_ids(df, rows_ids)
    if _is_thread_corpus(df):
        st.session_state["_model"] = model
        st.session_state["_suggest_ctx"] = (user_tags_suggest_df, user_tag_labels, user_tag_emb, vocab_df, vocab_emb)
        as_threads = st.radio("Show as", ["threads", "units"], horizontal=True, key=f"br_view_{subreddit_key}") == "threads"
        if as_threads:
            render_thread_results(df, rows, subreddit_key, corpus_path)
            return
    _show_units(df, rows_ids, subreddit_key, corpus_path, limit=40)


def tab_semantic_search(
    df: pd.DataFrame,
    model,
    tfidf_vec,
    tfidf_mat,
    bm25_index,
    subreddit_key: str,
    corpus_path: str,
    vocab_df,
    vocab_emb,
    kg_edges_df,
):
    st.subheader("Semantic & Lexical Search")

    if "search_triggered" not in st.session_state:
        st.session_state["search_triggered"] = False
    if "selected_graph_tag" not in st.session_state:
        st.session_state["selected_graph_tag"] = None
    if "tag_search_from_graph" not in st.session_state:
        st.session_state["tag_search_from_graph"] = None

    user_tags_df = load_user_tags()
    tag_assign_df = load_tag_assignments()
    canon_df = load_canonicalization_events()

    user_tags_suggest_df = load_user_tags_for_suggestions()
    user_tag_labels, user_tag_emb = build_user_tag_embedding_index(user_tags_suggest_df, model)

    with st.expander("Browse the ontology (top-down retrieval)", expanded=False):
        render_browse(df, subreddit_key, corpus_path, model, user_tags_suggest_df, user_tag_labels, user_tag_emb, vocab_df, vocab_emb)

    if _is_thread_corpus(df):
        with st.expander("Find threads", expanded=False):
            st.caption("Describe the topic, bound the time, require structure or tags. Minimum hits and the ranking rule trade recall against precision.")
            fq1, fq2 = st.columns([3, 1])
            f_query = fq1.text_input("Topic", key=f"tf_q_{subreddit_key}", placeholder="e.g. alignment is unsolvable; job losses from automation")
            f_mode = fq2.selectbox("via", ["Dense (FAISS)", "BM25"], key=f"tf_mode_{subreddit_key}")
            d_min_all, d_max_all = df["created_dt"].min().date(), df["created_dt"].max().date()
            f_dates = st.slider("Time range", min_value=d_min_all, max_value=d_max_all, value=(d_min_all, d_max_all),
                                format="MMM YYYY", key=f"tf_dates_{subreddit_key}")
            s1, s2, s3, s4 = st.columns(4)
            f_minc = s1.number_input("min comments", 0, 200, 3, key=f"tf_minc_{subreddit_key}")
            f_maxc = s2.number_input("max comments (0 = any)", 0, 2000, 0, key=f"tf_maxc_{subreddit_key}")
            f_mind = s3.number_input("min depth", 0, 50, 0, key=f"tf_mind_{subreddit_key}")
            f_mina = s4.number_input("min authors", 0, 200, 0, key=f"tf_mina_{subreddit_key}")
            p1, p2, p3 = st.columns(3)
            f_minhits = p1.slider("min matching units in thread", 1, 10, 1, key=f"tf_minhits_{subreddit_key}",
                                  help="1 = any thread with a matching unit (recall); 3+ = the topic recurs (precision)")
            f_agg = p2.selectbox("rank threads by", ["sum_top3", "max", "mean"], key=f"tf_agg_{subreddit_key}")
            f_sort = p3.selectbox("sort", ["relevance", "comments", "depth", "recency", "oldest"], key=f"tf_sort_{subreddit_key}")
            assign_all = load_tag_assignments()
            assign_here = assign_all[(assign_all["subreddit_key"] == subreddit_key) & (assign_all["corpus_path"] == corpus_path)]
            tag_opts = sorted(assign_here["tag_label"].unique()) if not assign_here.empty else []
            f_tags = st.multiselect("Thread must contain a unit tagged…", tag_opts, key=f"tf_tags_{subreddit_key}")
            f_title = st.text_input("Title contains (optional)", key=f"tf_title_{subreddit_key}")
            f_k = st.slider("units to retrieve for the topic", 50, 1000, 300, step=50, key=f"tf_k_{subreddit_key}",
                            help="more units reach more threads (recall) at the cost of weaker matches")
            if st.button("Find", key=f"tf_go_{subreddit_key}"):
                hits = None
                if f_query.strip():
                    hits = []
                    if f_mode.startswith("Dense"):
                        q_vec = embed_query(model, f_query.strip())
                        idxs, dists = faiss_search(q_vec, k=int(f_k))
                        for rank, (ix, dd) in enumerate(zip(idxs, dists), start=1):
                            if 0 <= int(ix) < len(df):
                                hits.append((rank, int(ix), float(dd), df.iloc[int(ix)]))
                    else:
                        for rank, (ix, sc) in enumerate(bm25_search(f_query.strip(), bm25_index, k=int(f_k)), start=1):
                            hits.append((rank, int(ix), float(sc), df.iloc[int(ix)]))
                cat = discourse.thread_catalog(df)
                onto_f = load_kb() if config.ONTOLOGY_NODES_PATH.exists() else None
                must = coding.expand_tags(onto_f, f_tags, resolve=kb.resolve) if f_tags else None
                found = discourse.find_threads(cat, df, hits, date_range=f_dates, min_comments=int(f_minc),
                                               max_comments=int(f_maxc) or None, min_depth=int(f_mind), min_authors=int(f_mina),
                                               must_tags=must, assign_table=assign_here, min_hits=int(f_minhits), agg=f_agg,
                                               sort=f_sort, title_contains=f_title)
                st.session_state[f"tf_found_{subreddit_key}"] = found
            found = st.session_state.get(f"tf_found_{subreddit_key}")
            if found is not None:
                if found.empty:
                    st.info("No threads match. Lower minimum hits or comments, widen the dates, or retrieve more units.")
                else:
                    show = found[["title", "created_dt", "n_comments", "max_depth", "n_authors", "n_hits", "score"]].copy()
                    show["created_dt"] = pd.to_datetime(show["created_dt"]).dt.strftime("%Y-%m")
                    show = show.rename(columns={"score": _score_label(f_agg) + (" (cosine)" if f_mode.startswith("Dense") else " (BM25)"),
                                                "n_hits": "matching units", "max_depth": "depth", "n_comments": "comments", "n_authors": "authors"})
                    st.caption(f"{len(found)} threads match.")
                    st.dataframe(show.head(50), use_container_width=True, hide_index=True)
                    st.session_state["_model"] = model
                    st.session_state["_suggest_ctx"] = (user_tags_suggest_df, user_tag_labels, user_tag_emb, vocab_df, vocab_emb)
                    for i, t in found.head(15).iterrows():
                        when = pd.to_datetime(t["created_dt"]).strftime("%Y-%m") if pd.notna(t["created_dt"]) else ""
                        label = f"{t['title'][:90]}  ·  {int(t['n_comments'])} comments  ·  depth {int(t['max_depth'])}  ·  {when}"
                        if int(t.get("n_hits", 0) or 0):
                            label += f"  ·  {int(t['n_hits'])} hits"
                        with st.expander(label, expanded=False):
                            render_thread(df, t["thread_id"], subreddit_key, corpus_path, hit_row_ids=t.get("hit_row_ids", []), key_prefix=f"find{i}")

    with st.expander("Browse by tags", expanded=False):
        available_tags = set()
        if not user_tags_df.empty:
            available_tags |= set(user_tags_df["tag_label"].dropna().astype(str).str.strip().tolist())
        if vocab_df is not None and not vocab_df.empty:
            available_tags |= set(vocab_df["tag_label"].dropna().astype(str).str.strip().tolist())

        all_tags = sorted([t for t in available_tags if t])

        graph_seed = st.session_state.get("tag_search_from_graph")
        if graph_seed and graph_seed not in all_tags:
            all_tags = sorted(all_tags + [graph_seed])

        default_selected = [graph_seed] if graph_seed else []

        selected_tags = st.multiselect(
            "Filter documents by selected tag(s)",
            all_tags,
            default=default_selected,
            key=f"tag_search_multiselect_{subreddit_key}",
        )

        expand_with_kg = st.checkbox(
            "Expand selected tags via logical KG relations",
            value=False,
            key=f"expand_with_kg_{subreddit_key}",
        )

        allowed_buckets = st.multiselect(
            "KG relations to expand through",
            ["equivalence", "broader", "narrower", "related", "cooccurs_with"],
            default=["equivalence", "broader", "narrower", "related"],
            key=f"kg_expand_rel_{subreddit_key}",
        )

        if selected_tags:
            effective_tags = set(selected_tags)
            kg_map = {}

            if expand_with_kg and kg_edges_df is not None and not kg_edges_df.empty:
                live_edges = kg_edges_df
                if config.ONTOLOGY_EDGES_PATH.exists():
                    try:  # live typed graph incl. this user's own assertions, no cache to invalidate
                        live_edges = kb.edges_for_expansion(load_kb(), st.session_state.get("user_id"))
                    except Exception:
                        pass
                effective_tags, kg_map = expand_tags_via_kg(selected_tags, live_edges, allowed_buckets)

            if kg_map:
                st.caption(
                    "KG expansion: " +
                    " | ".join(f"{k}: {', '.join(v)}" for k, v in kg_map.items())
                )

            mask = (
                (tag_assign_df["subreddit_key"] == subreddit_key)
                & (tag_assign_df["corpus_path"] == corpus_path)
                & (tag_assign_df["tag_label"].isin(list(effective_tags)))
            )
            matched_assign = tag_assign_df[mask]
            elsewhere = tag_assign_df[tag_assign_df["tag_label"].isin(list(effective_tags)) & ~mask]
            if matched_assign.empty:
                if elsewhere.empty:
                    st.info("No documents currently have those tags.")
                else:
                    where = elsewhere.groupby("subreddit_key").size()
                    names = ", ".join(f"**{SUBREDDIT_CONFIG.get(k, {}).get('label', k)}** ({n} unit{'s' if n != 1 else ''})" for k, n in where.items())
                    st.info(f"No units in this corpus carry those tags, but they are used in {names}. Switch corpus in the sidebar to see them.")
            elif not elsewhere.empty:
                where = elsewhere.groupby("subreddit_key").size()
                st.caption("Also used in: " + ", ".join(f"{SUBREDDIT_CONFIG.get(k, {}).get('label', k)} ({n})" for k, n in where.items()))
            else:
                row_ids = matched_assign["row_id"].unique().tolist()
                df_tag = df[df["row_id"].isin(row_ids)].copy()
                if _is_thread_corpus(df) and "parent_id" in df.columns:
                    cc1, cc2 = st.columns(2)
                    with_parents = cc1.checkbox("also show the units these reply to", key=f"tag_parents_{subreddit_key}")
                    with_replies = cc2.checkbox("also show direct replies to them", key=f"tag_replies_{subreddit_key}")
                    ids = df_tag["comment_id"].where(df_tag["type"] == "comment", df_tag["thread_id"])
                    extra = []
                    if with_parents:
                        pids = set(df_tag["parent_id"].dropna())
                        extra.append(df[df["comment_id"].isin(pids) | (df["thread_id"].isin(pids) & (df["type"] == "submission"))])
                    if with_replies:
                        extra.append(df[df["parent_id"].isin(set(ids.dropna()))])
                    if extra:
                        df_tag = pd.concat([df_tag] + extra).drop_duplicates("row_id")
                        df_tag = df_tag.sort_values(["thread_id", "created_dt"]) if "created_dt" in df_tag.columns else df_tag
                st.write(
                    f"Found **{len(df_tag):,}** documents with effective tags: "
                    + ", ".join(sorted(effective_tags))
                )
                for _, r in df_tag.head(50).iterrows():
                    st.markdown("---")
                    hdr = f"`row_id={int(r['row_id'])}` · `{r.get('author','[unknown]')}`"
                    if _is_thread_corpus(df):
                        hdr += " · 📄 submission" if r.get("type") == "submission" else f" · 💬 depth {int(r.get('depth', 0))}"
                        own = get_tags_for_doc(subreddit_key, corpus_path, int(r["row_id"]))
                        hdr += f" · tags: {', '.join(own)}" if own else " · _(context, untagged)_"
                    if "created_dt" in r and not pd.isna(r["created_dt"]):
                        hdr += f" · `{r['created_dt']}`"
                    st.markdown(hdr)
                    st.markdown(r.get("text", ""))

    with st.expander("Browse tag graph", expanded=False):
        nodes_df, edges_df = build_used_tag_subgraph(
            tag_assign_df, user_tags_df, vocab_df, kg_edges_df, canon_df
        )

        if nodes_df.empty:
            st.caption("No used tag graph yet.")
        else:
            include_semantic_neighbors = st.checkbox(
                "Include semantic-neighbor edges",
                value=True,
                key=f"include_semantic_neighbors_{subreddit_key}",
            )

            if include_semantic_neighbors:
                semantic_edges_df = add_semantic_neighbor_edges(nodes_df, model, top_k=3, sim_threshold=0.55)
                if not semantic_edges_df.empty:
                    edges_df = pd.concat([edges_df, semantic_edges_df], ignore_index=True)
                    edges_df = (
                        edges_df.groupby(["src_label", "dst_label", "relation"], as_index=False)["weight"]
                        .sum()
                        .reset_index(drop=True)
                    )

            all_relations = sorted(edges_df["relation"].astype(str).unique().tolist()) if not edges_df.empty else []
            relation_filter = st.multiselect(
                "Relations to show",
                all_relations,
                default=all_relations,
                key=f"graph_relation_filter_{subreddit_key}",
            )

            if relation_filter:
                edges_df = edges_df[edges_df["relation"].astype(str).isin(relation_filter)].copy()

            centrality_df = compute_tag_centrality_scores(nodes_df, edges_df)

            focus_options = sorted(nodes_df["label"].astype(str).tolist())
            current_focus = st.session_state.get("selected_graph_tag")
            if current_focus not in focus_options:
                current_focus = focus_options[0] if focus_options else None

            col_graph_a, col_graph_b, col_graph_c = st.columns([2, 1, 1])
            with col_graph_a:
                selected_graph_tag = st.selectbox(
                    "Focus tag",
                    focus_options,
                    index=focus_options.index(current_focus) if current_focus in focus_options else 0,
                    key=f"selected_graph_tag_{subreddit_key}",
                )
            with col_graph_b:
                hops = st.selectbox("Neighborhood hops", [1, 2], index=0, key=f"graph_hops_{subreddit_key}")
            with col_graph_c:
                if st.button("Use focused tag in retrieval", key=f"use_graph_tag_{subreddit_key}"):
                    st.session_state["tag_search_from_graph"] = selected_graph_tag

            st.session_state["selected_graph_tag"] = selected_graph_tag

            sub_nodes_df, sub_edges_df = get_graph_neighborhood(nodes_df, edges_df, selected_graph_tag, hops=hops)
            sub_centrality_df = compute_tag_centrality_scores(sub_nodes_df, sub_edges_df)

            st.caption(f"Nodes: {len(sub_nodes_df):,} · Edges: {len(sub_edges_df):,}")
            render_cytoscape_graph(sub_nodes_df, sub_edges_df, centrality_df=sub_centrality_df, height=700)

            st.markdown("**Top tags by anchor score**")
            st.dataframe(
                sub_centrality_df[[
                    "label",
                    "node_type",
                    "anchor_score",
                    "bridge_score",
                    "degree_centrality",
                    "betweenness_centrality",
                    "eigenvector_centrality",
                    "n_assignments",
                    "n_entries",
                ]].head(25),
                use_container_width=True,
            )

            # ---- retrieve the focused tag's units, here and elsewhere ----
            st.markdown(f"**Units tagged `{selected_graph_tag}`**")
            onto_g = load_kb() if config.ONTOLOGY_NODES_PATH.exists() else None
            expand_g = st.checkbox("include everything filed beneath it", value=True, key=f"graph_expand_{subreddit_key}")
            labels_g = coding.expand_tags(onto_g, [selected_graph_tag], resolve=kb.resolve) if (onto_g is not None and expand_g) else {selected_graph_tag}
            assign_g = load_tag_assignments()
            hits_g = assign_g[assign_g["tag_label"].isin(list(labels_g))]
            if hits_g.empty:
                st.caption("No units carry this tag in any corpus.")
            else:
                per = hits_g.groupby("subreddit_key")["row_id"].nunique()
                st.caption("Units by corpus: " + ", ".join(f"{SUBREDDIT_CONFIG.get(k, {}).get('label', k)} {n}" for k, n in per.items()))
                here_g = hits_g[(hits_g["subreddit_key"] == subreddit_key) & (hits_g["corpus_path"] == corpus_path)]
                if here_g.empty:
                    st.info("None in the corpus you are viewing; switch corpus in the sidebar to see them.")
                else:
                    ids_g = here_g["row_id"].unique().tolist()
                    if _is_thread_corpus(df) and st.radio("Show as", ["units", "threads"], horizontal=True, key=f"graph_view_{subreddit_key}") == "threads":
                        st.session_state["_model"] = model
                        st.session_state["_suggest_ctx"] = (user_tags_suggest_df, user_tag_labels, user_tag_emb, vocab_df, vocab_emb)
                        render_thread_results(df, _rows_from_ids(df, ids_g), subreddit_key, corpus_path)
                    else:
                        _show_units(df, ids_g, subreddit_key, corpus_path, limit=25)

    with st.expander("Browse controlled vocabulary & KG", expanded=False):
        if vocab_df is None or vocab_emb is None or vocab_df.empty:
            st.caption(
                "Controlled vocabulary / KG not loaded. "
                "Make sure tags_vocab_cat.csv and tags_vocab_embeddings.npy exist in faiss/tagging."
            )
        else:
            query_tag = st.text_input(
                "Search controlled tags",
                key=f"kg_tag_search_{subreddit_key}",
                placeholder="e.g. AI & Reasoning, Action Theory",
            )
            if query_tag:
                mask = vocab_df["tag_label"].str.contains(query_tag, case=False, na=False)
                subset = vocab_df[mask].head(100)
            else:
                subset = vocab_df.head(100)

            options = subset["tag_label"].tolist()
            if options:
                selected_label = st.selectbox(
                    "Choose a controlled tag",
                    options,
                    key=f"kg_tag_select_{subreddit_key}",
                )
                if selected_label:
                    st.caption(f"Selected tag: `{selected_label}`")
                    if "facet" in vocab_df.columns:
                        facet_val = vocab_df.loc[
                            vocab_df["tag_label"] == selected_label, "facet"
                        ].iloc[0]
                        st.caption(f"Facet: `{facet_val}`")
                    if "categories" in vocab_df.columns:
                        cat_val = vocab_df.loc[
                            vocab_df["tag_label"] == selected_label, "categories"
                        ].iloc[0]
                        if pd.notna(cat_val):
                            st.caption(f"Categories: `{cat_val}`")

                    if kg_edges_df is not None and not kg_edges_df.empty:
                        neighbors = get_kg_neighbors(selected_label, kg_edges_df)
                        if neighbors:
                            st.markdown("**KG neighbors**")
                            for rel, neigh_list in neighbors.items():
                                st.markdown(f"- **{rel}**: " + ", ".join(neigh_list))
                        else:
                            st.caption("No KG edges stored for this tag yet.")
                    else:
                        st.caption("KG edge file not found; only vocab browsing is available.")
            else:
                st.info("No controlled tags match your search.")

    col_main, col_opts = st.columns([3, 1])

    with col_opts:
        retrieval_mode = st.selectbox(
            "Retrieval mode",
            [
                "Dense (FAISS)",
                "Lexical (TF-IDF ranked)",
                "Lexical (Boolean AND filter)",
                "Lexical (BM25 probabilistic)",
                "Hybrid (FAISS ∩ TF-IDF)",
            ],
        )
        k_faiss = st.slider("k (FAISS neighbors)", min_value=1, max_value=50, value=10)
        k_lex = st.slider("k (lexical neighbors / max hits)", min_value=1, max_value=100, value=20)

        min_len = int(df["text_len"].min())
        max_len = int(df["text_len"].max())
        is_threads = _is_thread_corpus(df)
        prop_len_range = st.slider(
            "Text length (characters)" if is_threads else "Proposition length (characters)",
            min_value=min_len,
            max_value=max_len,
            value=(min_len, min(min_len + 1000, max_len)),
        )

        # Thread-corpus-only controls. Propositions corpora have neither units nor sim_ai.
        unit_choice = "All units"
        min_sim_ai = None
        if is_threads:
            unit_choice = st.radio(
                "Unit type", ["All units", "Submissions only", "Comments only"],
                horizontal=True, key=f"unit_type_{subreddit_key}",
            )
            if "sim_ai" in df.columns and df["sim_ai"].notna().any():
                p10 = float(np.nanpercentile(df["sim_ai"], 10))
                min_sim_ai = st.slider(
                    "Min AI-relevance (cosine to topic centroid)",
                    min_value=0.0, max_value=1.0, value=round(p10, 2), step=0.01,
                    key=f"min_sim_ai_{subreddit_key}",
                    help="0 = no filter. Default is the corpus 10th percentile, which drops conversational filler.",
                )

        # Date range - any corpus with parseable dates. Streamlit's slider takes
        # date objects; created_dt is tz-aware UTC so compare on .date().
        date_range = None
        if "created_dt" in df.columns and df["created_dt"].notna().any():
            d_min = df["created_dt"].min().date()
            d_max = df["created_dt"].max().date()
            if d_min < d_max:
                date_range = st.slider(
                    "Date range",
                    min_value=d_min, max_value=d_max, value=(d_min, d_max),
                    format="MMM YYYY", key=f"date_range_{subreddit_key}",
                )
                if date_range == (d_min, d_max):
                    date_range = None  # full span = no filter

        filters_active = bool(date_range) or (is_threads and (unit_choice != "All units" or bool(min_sim_ai)))

        def _passes(row) -> bool:
            if not (prop_len_range[0] <= row["text_len"] <= prop_len_range[1]):
                return False
            if date_range is not None:
                dt = row.get("created_dt")
                if pd.isna(dt) or not (date_range[0] <= dt.date() <= date_range[1]):
                    return False
            if is_threads:
                if row.get("is_stub", False):
                    return False
                if unit_choice == "Submissions only" and row.get("type") != "submission":
                    return False
                if unit_choice == "Comments only" and row.get("type") != "comment":
                    return False
                if min_sim_ai and not pd.isna(row.get("sim_ai")) and row["sim_ai"] < min_sim_ai:
                    return False
            return True

        show_thread_ctx = st.checkbox("Show thread context", value=False)
        show_raw = st.checkbox("Show raw similarity/ids", value=False)
        min_sim = st.slider(
            "Min similarity (FAISS score)",
            min_value=-1.0,
            max_value=1.0,
            value=-1.0,
            step=0.05,
            help="Inner-product / cosine-ish: higher = more similar. Only used for FAISS/hybrid.",
        )

        show_concept_net = st.checkbox("Show concept network for these results", value=True)

    with col_main:
        query = st.text_area("Enter your query (semantic + lexical)", height=80)
        run = st.button("Search", type="primary")

        if run:
            st.session_state["search_triggered"] = True

    if not (st.session_state["search_triggered"] and query.strip()):
        st.info("Enter a query and click **Search** to run retrieval.")
        return

    query_str = query.strip()
    rows = []

    faiss_rows = []
    if retrieval_mode in ("Dense (FAISS)", "Hybrid (FAISS ∩ TF-IDF)"):
        with st.spinner("Embedding query and searching FAISS..."):
            try:
                q_vec = embed_query(model, query_str)
                # Filters are applied after retrieval, so over-fetch when any is
                # active or a narrow date range would return almost nothing.
                fetch_k = min(max(k_faiss * 8, 100), 1000) if filters_active else k_faiss
                indices, distances = faiss_search(q_vec, k=fetch_k)
            except Exception as e:
                st.error(f"Error during FAISS search: {e}")
                return

        for rank, (idx, dist) in enumerate(zip(indices, distances), start=1):
            row = df.iloc[int(idx)]
            if not _passes(row):
                continue
            try:
                if dist < min_sim:
                    continue
            except Exception:
                pass
            faiss_rows.append((len(faiss_rows) + 1, idx, dist, row))
            if len(faiss_rows) >= k_faiss:
                break

    tfidf_rows = []
    if retrieval_mode in ("Lexical (TF-IDF ranked)", "Hybrid (FAISS ∩ TF-IDF)"):
        if tfidf_vec is None or tfidf_mat is None:
            st.warning("TF-IDF index not available (corpus too large or not built).")
        else:
            with st.spinner("Running lexical retrieval (TF-IDF)..."):
                q_vec = tfidf_vec.transform([query_str])
                sims = cosine_similarity(q_vec, tfidf_mat).ravel()
                fetch_k = min(max(k_lex * 8, 200), len(sims)) if filters_active else k_lex
                top_idx = np.argsort(sims)[::-1][:fetch_k]
                for idx in top_idx:
                    score = sims[idx]
                    row = df.iloc[int(idx)]
                    if not _passes(row):
                        continue
                    tfidf_rows.append((len(tfidf_rows) + 1, idx, score, row))
                    if len(tfidf_rows) >= k_lex:
                        break

    bool_rows = []
    if retrieval_mode == "Lexical (Boolean AND filter)":
        with st.spinner("Running Boolean AND filter over corpus..."):
            hit_indices = boolean_and_search(query_str, df, k=k_lex)
        for rank, idx in enumerate(hit_indices, start=1):
            row = df.iloc[int(idx)]
            if not _passes(row):
                continue
            bool_rows.append((rank, idx, 1.0, row))
        bool_rows = bool_rows[:k_lex]

    bm25_rows = []
    if retrieval_mode == "Lexical (BM25 probabilistic)":
        if bm25_index is None:
            st.warning("BM25 index not available (corpus too large or not built).")
        else:
            with st.spinner("Running BM25 scoring over corpus..."):
                fetch_k = min(max(k_lex * 8, 200), len(df)) if filters_active else k_lex
                ranked = bm25_search(query_str, bm25_index, k=fetch_k)
            for idx, score in ranked:
                row = df.iloc[int(idx)]
                if not _passes(row):
                    continue
                bm25_rows.append((len(bm25_rows) + 1, idx, score, row))
                if len(bm25_rows) >= k_lex:
                    break

    if retrieval_mode == "Dense (FAISS)":
        rows = faiss_rows
    elif retrieval_mode == "Lexical (TF-IDF ranked)":
        rows = tfidf_rows
    elif retrieval_mode == "Lexical (Boolean AND filter)":
        rows = bool_rows
    elif retrieval_mode == "Lexical (BM25 probabilistic)":
        rows = bm25_rows
    elif retrieval_mode == "Hybrid (FAISS ∩ TF-IDF)":
        faiss_ids = {int(r[1]) for r in faiss_rows}
        tfidf_ids = {int(r[1]) for r in tfidf_rows}
        common = faiss_ids.intersection(tfidf_ids)
        id_to_faiss = {int(r[1]): r for r in faiss_rows}
        id_to_tfidf = {int(r[1]): r for r in tfidf_rows}

        combined = []
        for idx in common:
            fr = id_to_faiss[idx]
            tr = id_to_tfidf[idx]
            dist = fr[2]
            tfidf_score = tr[2]
            combined_score = (dist + tfidf_score) / 2.0
            combined.append((idx, combined_score, fr[3]))

        combined.sort(key=lambda x: x[1], reverse=True)
        rows = []
        for rank, (idx, cscore, row) in enumerate(combined, start=1):
            rows.append((rank, idx, cscore, row))

    if not rows:
        st.warning("No results after applying filters/mode.")
        return
    st.session_state[f"_last_rows_{subreddit_key}"] = [int(r["row_id"]) for _, _, _, r in rows]

    if _is_thread_corpus(df):
        st.session_state["_model"] = model
        st.session_state["_suggest_ctx"] = (user_tags_suggest_df, user_tag_labels, user_tag_emb, vocab_df, vocab_emb)
        view_as = st.radio("Show results as", ["threads", "units"], horizontal=True, key=f"view_as_{subreddit_key}",
                           help="threads: ranked reply trees with hits marked, coded in place · units: one result per comment or submission")
        if view_as == "threads":
            render_thread_results(df, rows, subreddit_key, corpus_path)
            return

    try:
        st.session_state["last_search_ids"] = [int(r[3]["row_id"]) for r in rows]
        st.session_state["last_search_query"] = query_str
        st.session_state["last_search_mode"] = retrieval_mode
    except Exception:
        pass

    texts_for_concept_net = [r[3].get("text", "") for r in rows]
    if show_concept_net:
        fig = build_concept_network_figure(texts_for_concept_net)
        if fig is not None:
            st.markdown("### Concept Network for Current Results")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough lexical signal to build a concept network from these results.")

    gnn_df = load_gnn_predictions()

    for rank, idx, score_val, row in rows:
        st.markdown("---")
        header = f"**#{rank}** – by `{row.get('author', '[unknown]')}`"
        if _is_thread_corpus(df):
            if row.get("type") == "submission":
                header += " · 📄 **submission**"
            else:
                header += f" · 💬 comment (depth {int(row.get('depth', 0))})"
            if not pd.isna(row.get("sim_ai", np.nan)):
                header += f" · relevance {row['sim_ai']:.2f}"
            if row.get("text_source") == "stripped":
                header += " · _text recovered without punctuation_"
        if "created_dt" in row and not pd.isna(row["created_dt"]):
            header += f" · `{row['created_dt']}`"
        if "subreddit" in df.columns:
            header += f" · r/{row.get('subreddit', '')}"
        st.markdown(header)

        st.markdown(row.get("text", ""))

        current_tags = get_tags_for_doc(subreddit_key, corpus_path, row["row_id"])
        if current_tags:
            st.caption("Tags: " + ", ".join(current_tags))
        else:
            st.caption("Tags: (none yet)")

        base_key = f"{subreddit_key}_{int(row['row_id'])}"

        render_tag_entry(df, row, base_key, subreddit_key, corpus_path, model,
                         user_tags_suggest_df, user_tag_labels, user_tag_emb, vocab_df, vocab_emb, gnn_df)

        if vocab_df is not None and vocab_emb is not None and not vocab_df.empty:
            with st.expander("Suggested controlled tags (anchors)", expanded=False):
                suggestions = suggest_tags_for_text(
                    row.get("text", ""),
                    model,
                    vocab_df,
                    vocab_emb,
                    top_k=5,
                    sim_threshold=0.4,
                )
                if not suggestions:
                    st.caption("No strong controlled-vocab suggestions for this proposition.")
                else:
                    plain_labels = [s["tag_label"] for s in suggestions]
                    label_with_scores = [
                        f"{s['tag_label']} (sim={s['score']:.2f}"
                        + (f", facet={s['facet']}" if s["facet"] is not None and pd.notna(s["facet"]) else "")
                        + ")"
                        for s in suggestions
                    ]
                    selected = st.multiselect(
                        "Select controlled tags to apply",
                        options=plain_labels,
                        default=[],
                        key=f"suggested_tags_{base_key}",
                    )
                    st.caption("Top suggestions: " + "; ".join(label_with_scores))
                    if st.button("Apply selected controlled tags", key=f"apply_suggested_{base_key}"):
                        if selected:
                            ok2, msg2 = add_tags_to_doc(
                                subreddit_key,
                                corpus_path,
                                row,
                                ", ".join(selected),
                                parent_tag_text=None,
                            )
                            if ok2:
                                st.success(msg2)
                            else:
                                st.warning(msg2)
                        else:
                            st.info("No suggestions selected.")

        with st.expander("Suggested user tags (emergent / folksonomic)", expanded=False):
            user_suggestions = suggest_user_tags_for_text(
                row.get("text", ""),
                model,
                user_tags_suggest_df,
                user_tag_labels,
                user_tag_emb,
                top_k=5,
                sim_threshold=0.35,
            )

            if not user_suggestions:
                st.caption("No strong user-tag suggestions for this proposition yet.")
            else:
                plain_labels = [s["tag_label"] for s in user_suggestions]
                label_with_scores = [
                    f"{s['tag_label']} (sim={s['score']:.2f}, n={s['n_assignments']})"
                    for s in user_suggestions
                ]

                selected_user = st.multiselect(
                    "Select user tags to apply",
                    options=plain_labels,
                    default=[],
                    key=f"user_suggested_tags_{base_key}",
                )
                st.caption("Top user-tag suggestions: " + "; ".join(label_with_scores))

                if st.button("Apply selected user tags", key=f"apply_user_suggested_{base_key}"):
                    if selected_user:
                        ok3, msg3 = add_tags_to_doc(
                            subreddit_key,
                            corpus_path,
                            row,
                            ", ".join(selected_user),
                            parent_tag_text=None,
                        )
                        if ok3:
                            st.success(msg3)
                        else:
                            st.warning(msg3)
                    else:
                        st.info("No user-tag suggestions selected.")

        if show_raw and score_val is not None:
            st.caption(f"Similarity/score: {float(score_val):.4f} · row_id: {int(row['row_id'])}")

        if show_thread_ctx and "thread_id" in df.columns:
            thread_id = row.get("thread_id")
            if pd.notna(thread_id):
                ctx = get_thread_context(df, thread_id, exclude_row_id=row.get("row_id"))
                if not ctx.empty:
                    with st.expander("Thread context"):
                        for _, r2 in ctx.iterrows():
                            h2 = f"- `{r2.get('author', '[unknown]')}`"
                            if "created_dt" in r2 and not pd.isna(r2["created_dt"]):
                                h2 += f" · `{r2['created_dt']}`"
                            st.markdown(h2)
                            st.markdown(r2.get("text", ""))

    st.markdown("---")


def tab_rag(df, model):
    st.subheader("RAG-style Context Builder")

    st.markdown(
        "This tab retrieves context via FAISS and constructs a consolidated context block "
        "that you can feed into any LLM. The app stays lean and only handles retrieval + context construction."
    )

    k = st.slider("k (neighbors for context)", min_value=3, max_value=50, value=15)
    query = st.text_area("Retrieval query (for FAISS)", height=80)
    question = st.text_area("Question to ask about the retrieved context", height=80)
    max_chars = st.slider("Max context length (characters)", 1000, 8000, 4000, step=500)

    run = st.button("Build RAG Context", type="primary")

    if not (run and query.strip() and question.strip()):
        st.info("Fill both fields and click **Build RAG Context**.")
        return

    with st.spinner("Retrieving documents from FAISS..."):
        try:
            q_vec = embed_query(model, query.strip())
            indices, distances = faiss_search(q_vec, k=k)
        except Exception as e:
            st.error(f"Error during retrieval: {e}")
            return

    context_text = build_rag_context(df, indices, max_chars=max_chars)

    if len(context_text.strip()) < 50:
        st.warning("Retrieved context is too short; try increasing k or adjusting your query.")
        return

    st.markdown("### Retrieved context (copy-paste into your LLM)")
    st.code(context_text, language="markdown")

    st.markdown("### Question")
    st.write(question.strip())


def tab_analytics(df: pd.DataFrame):
    st.subheader("Analytics & Visualizations")

    (
        docs_per_year,
        docs_per_month,
        score_df,
        top_authors,
        _topic_counts_unused,
        _topic_time_unused,
    ) = get_overview_stats(df)

    nodes_df, edges_df = build_user_network(df)
    has_sentiment = "sentiment_vader" in df.columns

    topic_model_options = {}
    if "lda_topic_id" in df.columns:
        topic_model_options["LDA"] = ("lda_topic_id", "lda_topic_label")
    if "kmeans_topic_id" in df.columns:
        topic_model_options["K-Means"] = ("kmeans_topic_id", "kmeans_topic_label")
    if "bertopic_topic_id" in df.columns:
        topic_model_options["BERTopic"] = ("bertopic_topic_id", "bertopic_topic_label")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Volume over time")

        if not docs_per_month.empty:
            fig_month = px.line(docs_per_month, x="year_month", y="n_docs", title="Documents per month")
            fig_month.update_xaxes(tickangle=-45)
            st.plotly_chart(fig_month, use_container_width=True)
        elif not docs_per_year.empty:
            fig_year = px.bar(
                docs_per_year,
                x="year",
                y="n_docs",
                title="Documents per year",
                color="n_docs",
                color_continuous_scale="Blues",
            )
            st.plotly_chart(fig_year, use_container_width=True)
        else:
            st.info("No timestamp information to plot docs over time.")

        st.markdown("#### Global sentiment over time")
        if has_sentiment and df["created_dt"].notna().any():
            sent_time = (
                df.dropna(subset=["created_dt", "sentiment_vader"])
                .groupby("year_month")["sentiment_vader"]
                .mean()
                .reset_index()
            )
            if not sent_time.empty:
                fig_sent = px.line(sent_time, x="year_month", y="sentiment_vader", title="Mean sentiment_vader per month")
                fig_sent.update_xaxes(tickangle=-45)
                st.plotly_chart(fig_sent, use_container_width=True)
            else:
                st.info("Not enough sentiment/time data to plot.")
        else:
            st.info("No sentiment_vader column or timestamps; cannot plot sentiment over time.")

        st.markdown("#### Top authors")
        if not top_authors.empty:
            fig_auth = px.bar(
                top_authors,
                x="author",
                y="n_docs",
                title="Top authors by document count",
                color="n_docs",
                color_continuous_scale="Viridis",
            )
            fig_auth.update_xaxes(tickangle=-45)
            st.plotly_chart(fig_auth, use_container_width=True)
        else:
            st.info("No author data available.")

        st.markdown("#### User network (eigenvector + degree centrality)")
        if not nodes_df.empty and not edges_df.empty:
            G = nx.Graph()
            for _, row in nodes_df.iterrows():
                G.add_node(
                    row["user"],
                    eigen=row["eigenvector"],
                    degree=row["degree"],
                    wdeg=row["weighted_degree"],
                )
            for _, row in edges_df.iterrows():
                G.add_edge(row["source"], row["target"], weight=row["weight"])

            pos = nx.spring_layout(G, k=0.8, iterations=50, seed=42)

            edge_x, edge_y = [], []
            for u, v, d in G.edges(data=True):
                x0, y0 = pos[u]
                x1, y1 = pos[v]
                edge_x += [x0, x1, None]
                edge_y += [y0, y1, None]

            node_x, node_y, node_text, node_size, node_color = [], [], [], [], []
            for n, (x, y) in pos.items():
                node_x.append(x)
                node_y.append(y)
                data = G.nodes[n]
                eig = data.get("eigen", 0.0)
                deg = data.get("degree", 0.0)
                wdeg = data.get("wdeg", 0.0)
                node_text.append(f"{n}\nEigen={eig:.4f}, Degree={deg:.4f}, WDeg={wdeg:.1f}")
                node_size.append(10 + 30 * eig)
                node_color.append(wdeg)

            edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines", hoverinfo="none", line=dict(width=1))
            node_trace = go.Scatter(
                x=node_x,
                y=node_y,
                mode="markers+text",
                text=list(G.nodes()),
                hovertext=node_text,
                hoverinfo="text",
                textposition="top center",
                marker=dict(
                    size=node_size,
                    color=node_color,
                    colorscale="Viridis",
                    showscale=True,
                    colorbar=dict(title="Weighted degree"),
                ),
            )

            fig_user = go.Figure(data=[edge_trace, node_trace])
            fig_user.update_layout(
                showlegend=False,
                xaxis=dict(visible=False),
                yaxis=dict(visible=False),
                margin=dict(l=10, r=10, t=30, b=10),
                title="User co-participation network (sampled)",
            )
            st.plotly_chart(fig_user, use_container_width=True)
        else:
            st.info("User network could not be built (missing thread_id or author data).")

    with col_right:
        st.markdown("#### Topic analytics")

        if not topic_model_options:
            st.info(
                "No topic-model columns found. "
                "Once you use the *_with_topics_labeled.csv corpora, topic analytics will show up here."
            )
            topic_counts = pd.DataFrame()
            topic_time = pd.DataFrame()
            topic_graph = None
            topic_counts_full = None
            topic_labels = {}
        else:
            model_names = list(topic_model_options.keys())
            chosen_model = st.selectbox("Topic model", model_names, index=0, key="topic_model_select")
            topic_id_col, topic_label_col = topic_model_options[chosen_model]

            topic_counts, topic_time = get_topic_stats(df, topic_id_col, topic_label_col)

            st.markdown(f"**Topic distribution – {chosen_model}**")
            if not topic_counts.empty:
                fig_topic = px.bar(
                    topic_counts.sort_values("n_docs", ascending=False),
                    x=topic_label_col,
                    y="n_docs",
                    title=f"{chosen_model} topic sizes",
                    color=topic_label_col,
                )
                fig_topic.update_xaxes(tickangle=-45)
                st.plotly_chart(fig_topic, use_container_width=True)
            else:
                st.info(f"No topics found for {chosen_model}.")

            st.markdown(f"**Topics over time – {chosen_model}**")
            if not topic_time.empty:
                fig_ttime = px.line(
                    topic_time,
                    x="year_month",
                    y="n_docs",
                    color=topic_label_col,
                    title=f"{chosen_model} topic volume over time",
                )
                fig_ttime.update_xaxes(tickangle=-45)
                st.plotly_chart(fig_ttime, use_container_width=True)
            else:
                st.info("No topic-time data (missing topics and/or timestamps).")

            if has_sentiment:
                st.markdown(f"**Topic sentiment (VADER) – {chosen_model}**")

                tmp_sent = df[[topic_id_col, topic_label_col, "sentiment_vader"]].dropna(
                    subset=[topic_id_col, "sentiment_vader"]
                ).copy()

                if not topic_counts.empty:
                    top_ids = topic_counts[topic_id_col].tolist()
                    tmp_sent = tmp_sent[tmp_sent[topic_id_col].isin(top_ids)]

                topic_sent = (
                    tmp_sent.groupby(topic_label_col)["sentiment_vader"]
                    .mean()
                    .reset_index()
                )

                if not topic_sent.empty:
                    fig_sent_topics = px.bar(
                        topic_sent,
                        x=topic_label_col,
                        y="sentiment_vader",
                        title=f"Average sentiment per topic ({chosen_model})",
                        color="sentiment_vader",
                        color_continuous_scale="RdBu",
                    )
                    fig_sent_topics.update_xaxes(tickangle=-45)
                    st.plotly_chart(fig_sent_topics, use_container_width=True)
                else:
                    st.info("No sentiment data available for topics.")

                st.markdown(f"**Topic sentiment over time – {chosen_model}**")
                if df["created_dt"].notna().any() and not topic_counts.empty:
                    topic_counts_sorted = topic_counts.sort_values("n_docs", ascending=False)
                    labels = topic_counts_sorted[topic_label_col].tolist()
                    ids = topic_counts_sorted[topic_id_col].tolist()
                    selected_label = st.selectbox(
                        "Choose topic for sentiment-over-time",
                        labels,
                        index=0,
                        key="topic_sent_over_time_select",
                    )
                    selected_id = ids[labels.index(selected_label)]

                    df_topic = df[
                        (df[topic_id_col] == selected_id)
                        & df["created_dt"].notna()
                        & df["sentiment_vader"].notna()
                    ].copy()

                    if not df_topic.empty:
                        sent_topic_time = (
                            df_topic.groupby("year_month")["sentiment_vader"]
                            .mean()
                            .reset_index()
                        )
                        if not sent_topic_time.empty:
                            fig_tsent = px.line(
                                sent_topic_time,
                                x="year_month",
                                y="sentiment_vader",
                                title=f"Mean sentiment_vader for topic: {selected_label}",
                            )
                            fig_tsent.update_xaxes(tickangle=-45)
                            st.plotly_chart(fig_tsent, use_container_width=True)
                        else:
                            st.info("No sentiment/time data for this topic.")
                    else:
                        st.info("No documents with sentiment/time for this topic.")
                else:
                    st.info("Topic sentiment-over-time requires timestamps + sentiment_vader + topics.")
            else:
                st.info("No 'sentiment_vader' column found.")

            st.markdown("**Topic force graph (co-occurrence by author)**")
            topic_graph, topic_counts_full, topic_labels = build_topic_graph(
                df,
                topic_id_col=topic_id_col,
                topic_label_col=topic_label_col,
                max_topics=30,
            )

            if topic_graph is not None and topic_counts_full is not None:
                pos = nx.spring_layout(topic_graph, k=0.8, iterations=50, seed=42)

                edge_x, edge_y = [], []
                for u, v, d in topic_graph.edges(data=True):
                    x0, y0 = pos[u]
                    x1, y1 = pos[v]
                    edge_x += [x0, x1, None]
                    edge_y += [y0, y1, None]

                node_x, node_y, node_text, node_size, node_color = [], [], [], [], []
                for n, (x, y) in pos.items():
                    node_x.append(x)
                    node_y.append(y)
                    size = int(topic_graph.nodes[n].get("size", 1))
                    label = topic_labels.get(n, f"{topic_id_col}_{n}")
                    node_text.append(f"{label} (n={size})")
                    node_size.append(10 + 2 * np.log1p(size))
                    node_color.append(size)

                edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines", hoverinfo="none", line=dict(width=1))
                node_trace = go.Scatter(
                    x=node_x,
                    y=node_y,
                    mode="markers+text",
                    text=[topic_labels.get(n, f"{topic_id_col}_{n}") for n in topic_graph.nodes()],
                    hovertext=node_text,
                    hoverinfo="text",
                    textposition="top center",
                    marker=dict(
                        size=node_size,
                        color=node_color,
                        colorscale="Plasma",
                        showscale=True,
                        colorbar=dict(title="Topic size"),
                    ),
                )

                fig_topic_net = go.Figure(data=[edge_trace, node_trace])
                fig_topic_net.update_layout(
                    showlegend=False,
                    xaxis=dict(visible=False),
                    yaxis=dict(visible=False),
                    margin=dict(l=10, r=10, t=30, b=10),
                    title=f"{chosen_model} topic co-occurrence force graph",
                )
                st.plotly_chart(fig_topic_net, use_container_width=True)
            else:
                st.info("Topic graph not available yet.")

        st.markdown("#### Dynamic topics × sentiment – last semantic search")

        last_ids = st.session_state.get("last_search_ids")
        if last_ids is None:
            st.info("Run a search in the Semantic & Lexical Search tab to see a result snapshot.")
        else:
            df_sub = df[df["row_id"].isin(last_ids)].copy()
            q = st.session_state.get("last_search_query", "")
            mode = st.session_state.get("last_search_mode", "")

            st.caption(f"Last search: `{q}` (mode: {mode}) · {len(df_sub)} results")

            if topic_model_options and has_sentiment:
                if chosen_model in topic_model_options:
                    tid_col, tlabel_col = topic_model_options[chosen_model]
                else:
                    tid_col, tlabel_col = next(iter(topic_model_options.values()))

                if tid_col in df_sub.columns:
                    agg = (
                        df_sub.dropna(subset=["sentiment_vader"])
                        .groupby(tid_col)
                        .agg(
                            n_docs=("row_id", "count"),
                            mean_sent=("sentiment_vader", "mean"),
                        )
                        .reset_index()
                    )

                    if tlabel_col in df_sub.columns:
                        agg = agg.merge(
                            df_sub[[tid_col, tlabel_col]].drop_duplicates(),
                            on=tid_col,
                            how="left",
                        )
                    else:
                        agg[tlabel_col] = agg[tid_col].apply(lambda x: f"{tid_col}_{x}")

                    agg = agg[agg["n_docs"] >= 3]

                    if not agg.empty:
                        fig_dyn = px.scatter(
                            agg,
                            x="mean_sent",
                            y="n_docs",
                            size="n_docs",
                            color="mean_sent",
                            color_continuous_scale="RdBu",
                            hover_name=tlabel_col,
                            title=f"Topics in last search – sentiment vs frequency ({chosen_model})",
                            labels={"mean_sent": "mean sentiment_vader", "n_docs": "doc count"},
                        )
                        st.plotly_chart(fig_dyn, use_container_width=True)
                    else:
                        st.info("Last search results don't have enough docs per topic.")
                else:
                    st.info("Current topic model columns not present in last search subset.")
            else:
                st.info("Need topic model + sentiment_vader to build the dynamic topic × sentiment graph.")

# ============================================================
# MAIN
# ============================================================

def main():
    st.set_page_config(
        page_title="TagSynapse",
        layout="wide",
    )

    st.title("TagSynapse")
    st.caption("Structure without vocabulary homogenization - semantic + graph-mediated tagging over filtered Reddit corpora.")

    with st.sidebar:
        with st.expander(":red[**Guide**]: how to tag, what the relations mean", expanded=False):
            st.markdown(GUIDE_MD)

        st.markdown("### Who is tagging")
        st.session_state["user_id"] = st.text_input(
            "Your name (recorded as provenance on every tag and relation)",
            value=st.session_state.get("user_id", ""), placeholder="e.g. angjelin",
        ).strip() or "anonymous"

        st.markdown("### Corpus selection")

        sub_keys = list(SUBREDDIT_CONFIG.keys())
        default_key = "artificial_filtered" if "artificial_filtered" in sub_keys else sub_keys[0]
        chosen_key = st.selectbox(
            "Choose subreddit corpus",
            options=sub_keys,
            format_func=lambda k: SUBREDDIT_CONFIG[k]["label"],
            index=sub_keys.index(default_key),
            key="subreddit_select",
        )

        cfg = SUBREDDIT_CONFIG[chosen_key]
        # Index name the FAISS service should search for this corpus; None = service default.
        st.session_state["faiss_index_name"] = Path(cfg["faiss_index"]).stem.replace("_faiss", "") if cfg.get("faiss_index") else None

        try:
            corpus_path = _resolve_corpus_path(cfg["corpus_candidates"])
            st.caption(f"Using corpus file:\n`{corpus_path}`")
        except FileNotFoundError:
            st.error(
                f"Corpus files for **{cfg['label']}** not found on server.\n\n"
                f"Expected one of (under `{INDEX_DIR}`, set TAGSYNAPSE_DATA_DIR to change):\n"
                + "\n".join(f"- `{p}`" for p in cfg["corpus_candidates"])
            )
            st.stop()

        st.markdown("---")

    df = load_corpus(corpus_path)
    model = load_model()
    tfidf_vec, tfidf_mat = build_tfidf_index(df)
    bm25_index = build_bm25_index(df)

    vocab_df, vocab_emb, kg_edges_df = load_controlled_vocab_and_kg()

    st.markdown(
        f"Corpus size: **{len(df):,}** propositions · "
        f"Authors: **{df['author'].nunique():,}**"
    )

    ts_coverage = df["created_dt"].notna().mean() if "created_dt" in df.columns else 0.0
    st.caption(f"Timestamps present for ~{ts_coverage*100:.1f}% of documents.")

    tab1, tab_voc, tab2, tab3, tab4, tab5 = st.tabs(
        ["Semantic & Lexical Search", "Vocabulary", "Export context", "Analytics", "Ontology", "Coding"]
    )

    with tab_voc:
        tab_vocabulary(load_kb() if config.ONTOLOGY_NODES_PATH.exists() else None, df, chosen_key, corpus_path)

    with tab1:
        tab_semantic_search(
            df,
            model,
            tfidf_vec,
            tfidf_mat,
            bm25_index,
            chosen_key,
            corpus_path,
            vocab_df,
            vocab_emb,
            kg_edges_df,
        )

    with tab2:
        tab_rag(df, model)

    with tab3:
        tab_analytics(df)

    with tab4:
        tab_ontology(load_kb() if config.ONTOLOGY_NODES_PATH.exists() else None, st.session_state.get("user_id"))

    with tab5:
        tab_coding(df, chosen_key, corpus_path, load_kb() if config.ONTOLOGY_NODES_PATH.exists() else None)


if __name__ == "__main__":
    main()