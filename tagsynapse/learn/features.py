"""Node features and lexical pair cues shared by training and inference."""
from __future__ import annotations

import re

import numpy as np

_QUAL = re.compile(r"\s*\([^)]*\)\s*$")
_WORD = re.compile(r"[a-z0-9]+")


def _tokens(label: str) -> list[str]:
    toks = _WORD.findall(_QUAL.sub("", str(label)).lower())
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in toks]


def lexical_pair_features(src_label: str, dst_label: str) -> np.ndarray:
    """Six cheap cues the rule-based importer used, as features the head can
    weigh instead of hard-code:
      head_noun_match, dst_is_tail_of_src, token_jaccard, src_is_subdivision_of_dst,
      len_ratio, shares_any_token
    """
    s, d = _tokens(src_label), _tokens(dst_label)
    if not s or not d:
        return np.zeros(6, dtype="float32")
    head = float(s[-1] == d[-1])
    tail = float(len(s) > len(d) and s[-len(d):] == d)
    inter = len(set(s) & set(d)); union = len(set(s) | set(d))
    jac = inter / union if union else 0.0
    subdiv = float("--" in str(src_label) and str(dst_label).strip() in ["--".join(str(src_label).split("--")[:k]) for k in range(1, str(src_label).count("--") + 1)])
    ratio = min(len(s), len(d)) / max(len(s), len(d))
    return np.array([head, tail, jac, subdiv, ratio, float(inter > 0)], dtype="float32")


def encode_labels(labels: list[str], model_name: str, batch_size: int = 256) -> np.ndarray:
    """MiniLM features for node labels (L2-normalised). Imports torch lazily."""
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name)
    return m.encode(labels, batch_size=batch_size, convert_to_numpy=True, normalize_embeddings=True,
                    show_progress_bar=len(labels) > 2000).astype("float32")
