"""Inference: typed proposals for a label from saved weights. Torch is
imported lazily so the app only pays for it when a model exists."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import CLASSES
from .features import lexical_pair_features


class RelationScorer:
    """Loads relation_model.pt + node_embeddings.npy + node_index.csv and
    scores (new label) x (candidate nodes) over the relation classes."""

    def __init__(self, tag_dir: Path):
        import torch
        from .rgcn import RelationModel
        self.tag_dir = Path(tag_dir)
        state = torch.load(self.tag_dir / "relation_model.pt", map_location="cpu", weights_only=False)
        cfg = state["cfg"]
        self.model = RelationModel(cfg["in_dim"], cfg["hidden"], cfg["out"], cfg["lex_dim"])
        self.model.load_state_dict(state["state_dict"], strict=False); self.model.eval()
        if cfg.get("active_classes"):
            self.model.set_active_classes(cfg["active_classes"])
        self.active = set(cfg.get("active_classes", range(len(CLASSES))))
        self.H = torch.tensor(np.load(self.tag_dir / "node_embeddings.npy"), dtype=torch.float32)
        self.index = pd.read_csv(self.tag_dir / "node_index.csv")
        self.node_ids = self.index["node_id"].astype(str).tolist()
        self.labels = self.index["label"].astype(str).tolist()
        self.types = self.index["node_type"].astype(str).to_numpy()
        self.pos = {n: i for i, n in enumerate(self.node_ids)}
        self.text_model_name = state.get("text_model")
        self._text = None

    @classmethod
    def available(cls, tag_dir: Path) -> bool:
        p = Path(tag_dir)
        return all((p / f).exists() for f in ("relation_model.pt", "node_embeddings.npy", "node_index.csv"))

    def _embed_text(self, label: str) -> np.ndarray:
        if self._text is None:
            from sentence_transformers import SentenceTransformer
            self._text = SentenceTransformer(self.text_model_name)
        return self._text.encode([label], convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    def _encode_label(self, label: str, text_vec: np.ndarray | None):
        import torch
        node_i = next((i for i, l in enumerate(self.labels) if l.lower() == label.strip().lower()), None)
        if node_i is not None:
            return self.H[node_i:node_i + 1], node_i
        vec = text_vec.reshape(1, -1).astype("float32") if text_vec is not None else self._embed_text(label)
        with torch.no_grad():
            return self.model.encode_isolated(torch.tensor(vec)), None

    def type_pairs(self, label: str, candidate_ids: list[str], *, text_vec: np.ndarray | None = None) -> dict[str, dict]:
        """For each candidate: the most likely *relation* (renormalised over the
        active relation classes, 'none' excluded) and p_none as a separate
        'no cue' signal. {candidate_id: {relation, prob, p_none}}."""
        import torch
        h, _ = self._encode_label(label, text_vec)
        cand = np.array([self.pos[c] for c in candidate_ids if c in self.pos], dtype="int64")
        if len(cand) == 0:
            return {}
        lex = torch.tensor(np.vstack([lexical_pair_features(label, self.labels[c]) for c in cand]))
        with torch.no_grad():
            probs = torch.softmax(self.model.pair_logits(h.expand(len(cand), -1), self.H[cand], lex), dim=1).numpy()
        rel_cols = [i for i in range(1, len(CLASSES)) if i in self.active]
        out = {}
        for j, c in enumerate(cand):
            p_rel = probs[j, rel_cols]
            tot = p_rel.sum()
            if tot <= 0:
                continue
            k = int(np.argmax(p_rel))
            out[self.node_ids[c]] = {"relation": CLASSES[rel_cols[k]], "prob": float(p_rel[k] / tot), "p_none": float(probs[j, 0])}
        return out

    def propose(self, label: str, src_type: str = "class", *, candidate_ids: list[str] | None = None,
                top_k: int = 5, min_prob: float = 0.5, prefilter: int = 300, text_vec: np.ndarray | None = None) -> list[dict]:
        """Typed proposals for `label`. If the label already exists as a node,
        its graph embedding is used; otherwise it is encoded as an isolated
        node. Candidates default to the `prefilter` nearest class nodes by
        embedding, which keeps inference cheap on a small box."""
        import torch
        h, node_i = self._encode_label(label, text_vec)
        if candidate_ids:
            cand = np.array([self.pos[c] for c in candidate_ids if c in self.pos], dtype="int64")
        else:
            sims = (self.H @ h.T).squeeze(1).numpy()
            mask = self.types == "class"
            sims = np.where(mask, sims, -np.inf)
            cand = np.argpartition(-sims, min(prefilter, mask.sum() - 1))[:prefilter]
        cand = cand[cand != node_i] if node_i is not None else cand
        if len(cand) == 0:
            return []
        lex = torch.tensor(np.vstack([lexical_pair_features(label, self.labels[c]) for c in cand]))
        with torch.no_grad():
            probs = torch.softmax(self.model.pair_logits(h.expand(len(cand), -1), self.H[cand], lex), dim=1).numpy()
        probs[:, 0] = -1.0                                   # never propose "none"
        best = probs.argmax(axis=1); conf = probs[np.arange(len(cand)), best]
        order = np.argsort(-conf)
        out = []
        for j in order:
            if conf[j] < min_prob:
                break
            out.append({"target_id": self.node_ids[cand[j]], "target_label": self.labels[cand[j]],
                        "target_type": str(self.types[cand[j]]), "relation": CLASSES[best[j]],
                        "score": float(conf[j]), "source": "gnn"})
            if len(out) >= top_k:
                break
        return out
