"""The live knowledge base the app works against: the typed FAST ontology
plus everything users have asserted, with the checker in between.

    onto = load_ontology()                 # FAST (trusted) + replayed user assertions
    dec, msg = assert_user(onto, "angjelin", "agentic ai", "is_a", "Intelligent agents", "class")

User tags get node ids "user:<slug>"; FAST nodes keep their FAST URIs. A label
is resolved against preferred and alternate labels, case-insensitively, across
both. Every call to assert_user is appended to user_assertions.csv - accepted
or refused, with the violation codes - because refusals are data too.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config
from . import relations as R
from .ontology import Ontology, SHARED, Decision, overlay
from .relations import NodeType

ASSERTION_COLS = ["timestamp", "user", "src_label", "relation", "dst_label", "src_type", "dst_type",
                  "src_id", "dst_id", "accepted", "promoted", "violations"]

# Relations a user can pick in the tag form, with the words shown for each.
USER_RELATIONS = {
    "is_a": "is a kind of",
    "instance_of": "is an instance of",
    "part_of": "is part of",
    "aspect_of": "is an aspect of",
    "member_of": "is a member of",
    "associated": "is related to",
    "equivalent": "means the same as",
}

_EXPLAIN = {
    "nodes_exist": "one of the two tags does not exist yet",
    "domain": "the new tag's type does not fit this relation (e.g. a class cannot be an instance of anything)",
    "range": "the target's type does not fit this relation (e.g. nothing can be an instance of an individual)",
    "same_type": "both sides of this relation must have the same type (class–class or individual–individual)",
    "individuals_leaves": "an individual (a specific thing) cannot have kinds or instances beneath it",
    "irreflexive": "a tag cannot stand in this relation to itself",
    "antisymmetric": "the reverse of this relation already holds between these two tags",
    "acyclic": "this would create a loop in the hierarchy (the target is already beneath the new tag)",
    "facet_consistent": "these two concepts belong to different FAST facets and cannot be kinds of each other",
    "equivalent_vs_hier": "two tags cannot be both equivalent and hierarchically related",
    "part_is_not_kind": "a part of something is not a kind of it (and vice versa)",
    "navigational_never_asserted": "broader/narrower are derived, not asserted; pick a typed relation",
    "retype_requires_curator": "changing a tag's type is a curator operation",
}


def slug(label: str) -> str:
    return "user:" + re.sub(r"[^a-z0-9]+", "_", label.strip().lower()).strip("_")


def explain(violations) -> str:
    out = []
    for v in violations:
        code = v[0] if isinstance(v, tuple) else str(v)
        out.append(_EXPLAIN.get(code, f"rule '{code}' failed"))
    return "; ".join(dict.fromkeys(out))  # dedupe, keep order


def load_ontology(nodes_path: Path | None = None, edges_path: Path | None = None,
                  assertions_path: Path | None = None) -> Ontology:
    onto = Ontology()
    nodes_path = nodes_path or config.ONTOLOGY_NODES_PATH
    edges_path = edges_path or config.ONTOLOGY_EDGES_PATH
    if Path(nodes_path).exists() and Path(edges_path).exists():
        onto.load_trusted(pd.read_csv(nodes_path), pd.read_csv(edges_path))
    replay_assertions(onto, assertions_path or config.USER_ASSERTIONS_PATH)
    return onto


def replay_assertions(onto: Ontology, path: Path) -> int:
    """Re-apply accepted user assertions (nodes + edges) on top of the loaded
    graph, in order, through the checker. Returns how many were re-applied."""
    if not Path(path).exists():
        return 0
    df = pd.read_csv(path)
    n = 0
    for r in df.itertuples(index=False):
        if not bool(r.accepted):
            continue
        _ensure_node(onto, str(r.src_label), str(r.src_type or "class"), str(r.user))
        _ensure_node(onto, str(r.dst_label), str(r.dst_type or "class"), str(r.user))
        src, dst = resolve(onto, str(r.src_label)), resolve(onto, str(r.dst_label))
        if src and dst:
            dec = onto.propose(str(r.user), src, str(r.relation), dst)
            if dec and bool(r.promoted):
                onto.promote(src, str(r.relation), dst, min_users=0, provenance=f"user:{r.user}")
            n += int(bool(dec))
    return n


def resolve(onto: Ontology, label: str) -> str | None:
    """Node id for a label: exact preferred label, then alternate labels,
    case-insensitive. Identity lives in the id, so this is the only place a
    string is turned into a node."""
    key = label.strip().lower()
    if not key:
        return None
    if not hasattr(onto, "_label_index") or len(onto._label_index_n) != len(onto.nodes):
        idx: dict[str, str] = {}
        for n in onto.nodes.values():
            idx.setdefault(n.label.strip().lower(), n.id)
        for n in onto.nodes.values():
            for a in n.alt_labels:
                idx.setdefault(a.strip().lower(), n.id)
        onto._label_index = idx
        onto._label_index_n = dict.fromkeys(onto.nodes)
    return onto._label_index.get(key)


def _ensure_node(onto: Ontology, label: str, node_type: str, user: str) -> str:
    nid = resolve(onto, label)
    if nid:
        return nid
    nid = slug(label)
    onto.add_node(nid, label.strip(), NodeType(node_type), provenance=f"user:{user}")
    onto._label_index[label.strip().lower()] = nid
    onto._label_index_n[nid] = None
    return nid


def assert_user(onto: Ontology, user: str, src_label: str, relation: str, dst_label: str,
                src_type: str = "class", dst_type: str = "class", *, path: Path | None = None,
                min_users: int | None = None) -> tuple[Decision, str]:
    """Create missing nodes, propose the typed edge into the user's overlay,
    promote if enough users agree, log the outcome. Returns (Decision, message)."""
    path = path or config.USER_ASSERTIONS_PATH
    min_users = config.PROMOTE_MIN_USERS if min_users is None else min_users
    user = (user or "anonymous").strip() or "anonymous"
    if relation not in USER_RELATIONS:
        return Decision(False, None, [("unknown_relation", relation)]), f"'{relation}' is not a relation users can assert."

    src = _ensure_node(onto, src_label, src_type, user)
    dst = _ensure_node(onto, dst_label, dst_type, user)
    dec = onto.propose(user, src, relation, dst)
    promoted = False
    if dec:
        promoted = bool(onto.promote(src, relation, dst, min_users=min_users, provenance=f"user:{user}"))
        msg = (f"✓ {onto.nodes[src].label} {USER_RELATIONS[relation]} {onto.nodes[dst].label}"
               + (" — added to the shared graph." if promoted else f" — recorded in your view; shared once {min_users} users agree."))
    else:
        msg = f"Not added: {explain(dec.violations)}."

    row = {"timestamp": datetime.now(timezone.utc).isoformat(), "user": user, "src_label": onto.nodes[src].label,
           "relation": relation, "dst_label": onto.nodes[dst].label, "src_type": str(onto.nodes[src].node_type),
           "dst_type": str(onto.nodes[dst].node_type), "src_id": src, "dst_id": dst,
           "accepted": bool(dec), "promoted": promoted, "violations": "|".join(v[0] for v in dec.violations)}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=ASSERTION_COLS).to_csv(path, mode="a", header=not Path(path).exists(), index=False)
    return dec, msg


def edges_for_expansion(onto: Ontology, user: str | None = None) -> pd.DataFrame:
    """Typed edges the UI expands through: shared layer plus this user's
    overlay, as src_label/dst_label/relation/weight(=confidence)."""
    layers = {SHARED} | ({overlay(user)} if user else set())
    rows = [{"src_label": onto.nodes[e.src].label, "dst_label": onto.nodes[e.dst].label,
             "relation": e.rel, "weight": e.confidence, "layer": e.layer}
            for e in onto.edges.values() if e.layer in layers and R.RELATIONS[e.rel].layer == "ontological"]
    return pd.DataFrame(rows, columns=["src_label", "dst_label", "relation", "weight", "layer"])
