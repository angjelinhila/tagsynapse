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
from . import task_ontology as T
from . import schema as S
from .ontology import Ontology, SHARED, Decision, overlay
from .relations import NodeType
from .store import read_log, append_log

NODE_COLS = ["timestamp", "user", "node_id", "label", "node_type", "kind", "definition", "status", "method", "alt_labels", "level"]

ASSERTION_COLS = ["timestamp", "user", "src_label", "relation", "dst_label", "src_type", "dst_type",
                  "src_id", "dst_id", "accepted", "promoted", "violations", "action"]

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
        try:
            edges_df = pd.read_csv(edges_path)
        except pd.errors.EmptyDataError:
            edges_df = pd.DataFrame(columns=["src_id", "relation", "dst_id", "layer", "provenance", "confidence", "weight"])
        onto.load_trusted(pd.read_csv(nodes_path), edges_df)
    T.set_schema(S.load_schema(None if assertions_path is None else Path(assertions_path).with_name("schema.json")))
    T.ensure_task_roots(onto)
    replay_nodes(onto, config.USER_NODES_PATH if assertions_path is None else Path(assertions_path).with_name("user_nodes.csv"))
    replay_assertions(onto, assertions_path or config.USER_ASSERTIONS_PATH)
    return onto


def replay_nodes(onto: Ontology, path: Path) -> int:
    """Re-create user nodes with their type and kind (nodes that never got a
    relation would otherwise be lost on restart)."""
    if not Path(path).exists():
        return 0
    df = read_log(path, NODE_COLS)
    n = 0
    for r in df.itertuples(index=False):
        g = lambda k, default=None: (default if (not hasattr(r, k) or pd.isna(getattr(r, k))) else str(getattr(r, k)))
        nid = str(r.node_id)
        if nid not in onto.nodes:
            onto.add_node(nid, str(r.label), str(r.node_type), provenance=f"user:{r.user}", kind=g("kind"))
            n += 1
        node = onto.nodes[nid]
        node.label = str(r.label)                      # renames replay in order; the last one wins
        if g("node_type"):
            node.node_type = NodeType(g("node_type"))
        if g("kind"): node.kind = g("kind")
        if g("definition") is not None: node.definition = g("definition")
        if g("status"): node.status = g("status")
        if g("method"): node.method = g("method")
        if g("level"): node.level = int(float(g("level")))
        alts = g("alt_labels")
        if alts:
            node.alt_labels.update(a for a in alts.split("|") if a)
    if hasattr(onto, "_label_index"):
        del onto._label_index                           # labels may have changed
    return n


def replay_assertions(onto: Ontology, path: Path) -> int:
    """Re-apply accepted user assertions (nodes + edges) on top of the loaded
    graph, in order, through the checker. Returns how many were re-applied."""
    if not Path(path).exists():
        return 0
    df = read_log(path, ASSERTION_COLS)
    n = 0
    for r in df.itertuples(index=False):
        if str(r.accepted).lower() not in ("true", "1"):
            continue
        action = str(getattr(r, "action", "assert") or "assert")
        src = onto.nodes.get(str(getattr(r, "src_id", ""))) and str(r.src_id) or None
        dst = onto.nodes.get(str(getattr(r, "dst_id", ""))) and str(r.dst_id) or None
        if src is None or dst is None:
            _ensure_node(onto, str(r.src_label), str(r.src_type or "class"), str(r.user), log=False)
            _ensure_node(onto, str(r.dst_label), str(r.dst_type or "class"), str(r.user), log=False)
            src, dst = resolve(onto, str(r.src_label)), resolve(onto, str(r.dst_label))
        if not (src and dst):
            continue
        r_promoted = str(getattr(r, "promoted", "")).lower() in ("true", "1")
        if action == "retract":
            onto.retract(src, str(r.relation), dst, layer=SHARED)
            onto.retract(src, str(r.relation), dst, layer=overlay(str(r.user)))
            continue
        dec = onto.propose(str(r.user), src, str(r.relation), dst)
        if dec and r_promoted:
            onto.promote(src, str(r.relation), dst, min_users=0, provenance=f"user:{r.user}")
        n += int(bool(dec))
    return n


_QUAL = re.compile(r"\s*\([^)]*\)\s*$")
_NONWORD = re.compile(r"[^a-z0-9 ]+")


def identity_key(label: str) -> str:
    """The first identity test (docs/ONTOLOGY.md §7): lowercase, parenthetical
    qualifier removed, punctuation dropped, trailing plural -s folded, spaces
    collapsed. 'Neural Networks' and 'Neural networks (Computer science)' share
    a key; 'ethics' and 'ethic' share a key; 'models' and 'modals' do not."""
    t = _QUAL.sub("", str(label)).lower()
    t = _NONWORD.sub(" ", t)
    toks = [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in t.split()]
    return " ".join(toks)


def _build_index(onto: Ontology) -> None:
    exact: dict[str, str] = {}
    norm: dict[str, str] = {}
    for n in onto.nodes.values():
        exact.setdefault(n.label.strip().lower(), n.id)
        norm.setdefault(identity_key(n.label), n.id)
    for n in onto.nodes.values():
        for a in n.alt_labels:
            exact.setdefault(a.strip().lower(), n.id)
            norm.setdefault(identity_key(a), n.id)
    onto._label_index = exact
    onto._norm_index = norm
    onto._label_index_n = dict.fromkeys(onto.nodes)


def resolve(onto: Ontology, label: str, *, normalized: bool = True) -> str | None:
    """Node id for a label: exact preferred/alternate label (case-insensitive),
    then, if `normalized`, the identity key. Identity lives in the id, so this
    is the only place a string is turned into a node."""
    key = label.strip().lower()
    if not key:
        return None
    if not hasattr(onto, "_label_index") or len(onto._label_index_n) != len(onto.nodes):
        _build_index(onto)
    nid = onto._label_index.get(key)
    if nid is None and normalized:
        nid = onto._norm_index.get(identity_key(label))
    return nid


def identity_match(onto: Ontology, label: str) -> tuple[str | None, str]:
    """(node_id, how) where how is 'exact' | 'normalized' | 'none'. Used by the
    Guided tab to say 'this already exists as X' before creating anything."""
    nid = resolve(onto, label, normalized=False)
    if nid:
        return nid, "exact"
    nid = resolve(onto, label, normalized=True)
    return (nid, "normalized") if nid else (None, "none")


def _log_node(onto: Ontology, nid: str, user: str, path: Path | None = None) -> None:
    path = path or config.USER_NODES_PATH
    n = onto.nodes[nid]
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), "user": user, "node_id": nid,
           "label": n.label, "node_type": str(n.node_type), "kind": n.kind, "definition": n.definition,
           "status": n.status, "method": n.method, "alt_labels": "|".join(sorted(n.alt_labels)) or None, "level": n.level}
    append_log(path, [row], NODE_COLS)


def _ensure_node(onto: Ontology, label: str, node_type: str, user: str, kind: str | None = None,
                 *, log: bool = True, normalized: bool = True) -> str:
    nid = resolve(onto, label, normalized=normalized)
    if nid:
        if kind and not onto.nodes[nid].kind and nid.startswith("user:"):
            onto.nodes[nid].kind = kind
            if log:
                _log_node(onto, nid, user)
        return nid
    nid = slug(label)
    onto.add_node(nid, label.strip(), NodeType(node_type), provenance=f"user:{user}", kind=kind)
    onto._label_index[label.strip().lower()] = nid
    onto._norm_index.setdefault(identity_key(label), nid)
    onto._label_index_n[nid] = None
    if log:
        _log_node(onto, nid, user)
    return nid


def create_tag(onto: Ontology, user: str, label: str, kind: str | None = None,
               *, force_new: bool = False, method: str = "bottom_up", definition: str | None = None) -> tuple[str, bool, list[str]]:
    """Create (or resolve) a tag node of the given task kind, with the kind's
    automatic structural edge (stance -> is_a Stance, event -> instance_of
    Event...). `force_new` skips normalized identity (the user said this is a
    different concept despite the matching label); exact matches still resolve.
    Returns (node_id, created, messages)."""
    existed = resolve(onto, label, normalized=not force_new) is not None
    spec = T.spec(kind)
    if not existed and method == "bottom_up" and spec is not None and spec.admission == "closed":
        raise PermissionError(f"'{spec.label}' is a closed kind: new {spec.label.lower()} tags are defined in the Vocabulary tab, not while tagging.")
    nid = _ensure_node(onto, label, T.node_type_for_kind(kind), user, kind, normalized=not force_new, log=False)
    node = onto.nodes[nid]
    if nid.startswith("user:"):
        if not existed:
            node.method = method
        if definition:
            node.definition = definition
        _log_node(onto, nid, user)
    msgs = []
    auto = T.relation_for_kind(kind)
    if auto and not onto.has_edge(nid, auto[0], auto[1]):
        dec = onto.assert_edge(nid, auto[0], auto[1], layer=SHARED, provenance=f"user:{user}", confidence=1.0)
        if dec:
            msgs.append(f"{onto.nodes[nid].label} {USER_RELATIONS[auto[0]]} {onto.nodes[auto[1]].label}")
        else:
            msgs.append(f"could not file under {onto.nodes[auto[1]].label}: {explain(dec.violations)}")
    return nid, not existed, msgs


def set_kind(onto: Ontology, user: str, label: str, new_kind: str | None, new_type: str | None = None) -> tuple[bool, str]:
    """Re-file a tag: retract the old kind's automatic root relation, change
    kind (and node type, if the new kind requires another type or one is
    given), assert the new root relation. Every other relation and every
    assignment stays. A type change is re-validated against all the tag's
    edges and refused, with reasons, if any would break."""
    nid = resolve(onto, label)
    if not nid or not nid.startswith("user:"):
        return False, "Only user-created tags can be re-filed."
    node = onto.nodes[nid]
    new_spec = T.spec(new_kind)
    if new_kind and new_spec is None:
        return False, f"Unknown kind '{new_kind}'."
    target_type = new_spec.node_type if new_spec else (new_type or str(node.node_type))
    old_kind, old_type = node.kind, str(node.node_type)
    old_auto = T.relation_for_kind(old_kind)
    had_auto = bool(old_auto and onto.has_edge(nid, old_auto[0], old_auto[1]))
    if had_auto:
        onto.retract(nid, old_auto[0], old_auto[1], layer=SHARED)
    if target_type != old_type:
        dec = onto.retype(nid, target_type, provenance=f"curator:{user}")
        if not dec:
            if had_auto:
                onto.assert_edge(nid, old_auto[0], old_auto[1], layer=SHARED, provenance=f"user:{user}")
            bad = "; ".join(f"{v[0]} {v[1]} {v[2]}" for v in dec.violations[:3])
            return False, f"Cannot make '{node.label}' a {target_type}: these relations would break ({bad}). Remove them first."
    if had_auto:
        _log_action(onto, user, nid, old_auto[0], old_auto[1], "retract")
    node.kind = new_kind
    msgs = []
    new_auto = T.relation_for_kind(new_kind)
    if new_auto:
        dec = onto.assert_edge(nid, new_auto[0], new_auto[1], layer=SHARED, provenance=f"user:{user}")
        if dec:
            _log_action(onto, user, nid, new_auto[0], new_auto[1], "assert")
            msgs.append(f"{USER_RELATIONS[new_auto[0]]} {onto.nodes[new_auto[1]].label}")
    _log_node(onto, nid, user)
    what = new_spec.label if new_spec else "tag with no kind"
    return True, f"'{node.label}' is now a {what} ({target_type})" + (f", {'; '.join(msgs)}" if msgs else "") + "."


def set_level(onto: Ontology, user: str, label: str, level: int) -> tuple[bool, str]:
    """Move a tag between abstraction levels within its kind (code -> category -> theme)."""
    nid = resolve(onto, label)
    if not nid or not nid.startswith("user:"):
        return False, "Only user-created tags have levels."
    node = onto.nodes[nid]
    spec = T.spec(node.kind)
    top = spec.levels if spec else 5
    if not 1 <= level <= top:
        return False, f"Level must be between 1 and {top} for this kind."
    node.level = level
    _log_node(onto, nid, user)
    return True, f"'{node.label}' is now level {level}."


def check_assignment(onto: Ontology, labels: list[str], existing: list[str]) -> tuple[list[str], list[str]]:
    """Enforce the schema at assignment time: a tag's level must be in its
    kind's attach_levels, and an exclusive kind admits one tag per carrier.
    Returns (labels that may be applied, messages for the ones that may not)."""
    ok, msgs = [], []
    held: dict[str, list[str]] = {}          # dimension id -> labels already on the carrier
    def dim(nid):
        n = onto.nodes[nid]
        return T.dimension_of(onto, nid, n.kind)
    for lab in existing:
        nid = resolve(onto, lab)
        if nid and onto.nodes[nid].kind and T.spec(onto.nodes[nid].kind) and T.spec(onto.nodes[nid].kind).exclusive:
            held.setdefault(dim(nid), []).append(onto.nodes[nid].label)
    for lab in labels:
        nid = resolve(onto, lab)
        if not nid:
            ok.append(lab); continue
        node = onto.nodes[nid]
        spec = T.spec(node.kind)
        if node.status == "retired":
            msgs.append(f"'{node.label}' is retired; restore it in the Vocabulary tab to use it."); continue
        if spec and node.level not in spec.attach_levels:
            msgs.append(f"'{node.label}' is a level-{node.level} {spec.label.lower()} category; apply one of its values instead."); continue
        if spec and spec.exclusive:
            d = dim(nid)
            already = [h for h in held.get(d, []) if h != node.label]
            if already:
                scope = onto.nodes[d].label if d in onto.nodes else spec.label
                msgs.append(f"'{node.label}': one {scope.lower()} value per unit, and this one already has '{already[0]}'. Remove it first."); continue
            held.setdefault(d, []).append(node.label)
        ok.append(lab)
    return ok, msgs


def saturation(nodes_log_path: Path | None = None, assignments_path: Path | None = None, window: int | None = None) -> pd.DataFrame:
    """New bottom-up codes per `window` assignments, per kind, in order of coding.
    Open coding has saturated when the last windows are near zero."""
    np_ = nodes_log_path or config.USER_NODES_PATH
    ap = assignments_path or config.TAG_ASSIGN_PATH
    window = window or T.SCHEMA.saturation_window
    if not Path(np_).exists() or not Path(ap).exists():
        return pd.DataFrame(columns=["window", "kind", "new_codes", "assignments"])
    nodes = pd.read_csv(np_); asg = pd.read_csv(ap)
    if "timestamp" not in asg.columns or asg.empty:
        return pd.DataFrame(columns=["window", "kind", "new_codes", "assignments"])
    nodes = nodes.sort_values("timestamp").drop_duplicates("node_id", keep="first")
    nodes = nodes[nodes.get("method", pd.Series(dtype=str)).fillna("") != "top_down"] if "method" in nodes.columns else nodes
    asg = asg[asg["timestamp"].astype(str) != ""].sort_values("timestamp").reset_index(drop=True)
    if asg.empty:
        return pd.DataFrame(columns=["window", "kind", "new_codes", "assignments"])
    asg["window"] = asg.index // window
    bounds = asg.groupby("window")["timestamp"].agg(["min", "max"])
    rows = []
    for w, b in bounds.iterrows():
        created = nodes[(nodes["timestamp"] >= b["min"]) & (nodes["timestamp"] <= b["max"])]
        for kind, grp in created.groupby(created["kind"].fillna("(no kind)")):
            rows.append({"window": int(w), "kind": kind, "new_codes": int(len(grp)), "assignments": int((asg["window"] == w).sum())})
        if created.empty:
            rows.append({"window": int(w), "kind": "(all)", "new_codes": 0, "assignments": int((asg["window"] == w).sum())})
    return pd.DataFrame(rows, columns=["window", "kind", "new_codes", "assignments"])


def default_relation(src_type: str, dst_type: str) -> str:
    """The relation the Guided mode pre-fills for a proposal."""
    if src_type == "individual" and dst_type == "class":
        return "instance_of"
    if src_type == "event" and dst_type == "class":
        return "instance_of"
    if src_type == "class" and dst_type == "class":
        return "is_a"
    return "associated"


def proposals(onto: Ontology, label: str, src_type: str, anchors: list[tuple[str, float, str]]) -> list[dict]:
    """Turn semantic anchors (label, score, source) into typed proposals the
    user can accept with one click. Anchors that resolve to the tag itself
    are dropped; each gets a default relation from the two node types."""
    out, seen = [], set()
    self_id = resolve(onto, label)
    for lab, score, source in anchors:
        nid = resolve(onto, lab)
        if nid is None or nid == self_id or nid in seen:
            continue
        seen.add(nid)
        dst_type = str(onto.nodes[nid].node_type)
        out.append({"target_label": onto.nodes[nid].label, "target_id": nid, "target_type": dst_type,
                    "relation": default_relation(src_type, dst_type), "score": float(score), "source": source})
    return sorted(out, key=lambda d: -d["score"])


def merge_proposals(base: list[dict], typed: list[dict]) -> list[dict]:
    """Semantic/user/GNN-preview anchors (default relation by type) merged with
    typed model proposals: the model's relation wins for a shared target, the
    higher score is kept, sources are joined."""
    by_id = {p["target_id"]: dict(p) for p in base}
    for t in typed:
        if t["target_id"] in by_id:
            cur = by_id[t["target_id"]]
            cur["relation"] = t["relation"]
            cur["score"] = max(cur["score"], t["score"])
            cur["source"] = f"{cur['source']}+{t['source']}"
        else:
            by_id[t["target_id"]] = dict(t)
    return sorted(by_id.values(), key=lambda d: -d["score"])


PROPOSAL_COLS = ["timestamp", "user", "label", "src_type", "kind", "target_label", "target_id", "relation",
                 "score", "source", "accepted", "accepted_as"]


def log_proposals(user: str, label: str, src_type: str, kind: str | None, shown: list[dict],
                  accepted: list[tuple[str, str]], path: Path | None = None) -> None:
    """Record every proposal shown for a label and what became of it. The
    denominator for acceptance rate per source (EVALUATION.md Tier 2)."""
    if not shown:
        return
    path = path or config.PROPOSAL_LOG_PATH
    acc = {tgt: rel for rel, tgt in accepted}
    rows = [{"timestamp": datetime.now(timezone.utc).isoformat(), "user": user, "label": label, "src_type": src_type,
             "kind": kind, "target_label": p["target_label"], "target_id": p["target_id"], "relation": p["relation"],
             "score": round(float(p["score"]), 4), "source": p["source"],
             "accepted": p["target_label"] in acc, "accepted_as": acc.get(p["target_label"], "")} for p in shown]
    append_log(path, rows, PROPOSAL_COLS)


def apply_typing(props: list[dict], typed: dict[str, dict], *, min_prob: float = 0.5, max_none: float = 0.8) -> list[dict]:
    """Let the relation model decide *how* for the candidates the anchors said
    *where*: replace the default relation when the model is confident among
    relations and not shouting 'no cue'. Records p_none on each proposal."""
    out = []
    for p in props:
        q = dict(p)
        t = typed.get(p["target_id"])
        if t:
            q["p_none"] = round(t["p_none"], 3)
            if t["prob"] >= min_prob and t["p_none"] <= max_none:
                q["relation"] = t["relation"]
                q["source"] = f"{p['source']}+gnn"
                q["score"] = round(max(p["score"], t["prob"]), 3)
        out.append(q)
    return sorted(out, key=lambda d: -d["score"])


def assert_user(onto: Ontology, user: str, src_label: str, relation: str, dst_label: str,
                src_type: str = "class", dst_type: str = "class", *, path: Path | None = None,
                min_users: int | None = None) -> tuple[Decision, str]:
    """Create missing nodes, propose the typed edge into the user's overlay,
    promote if enough users agree, log the outcome. Returns (Decision, message)."""
    path = path or config.USER_ASSERTIONS_PATH
    min_users = T.SCHEMA.promote_k if min_users is None else min_users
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
               + (". Added to the shared graph." if promoted else f". Recorded in your view; shared once {min_users} users agree."))
    else:
        msg = f"Not added: {explain(dec.violations)}."
        hint = suggest_relation(onto.nodes[src].node_type, onto.nodes[dst].node_type, relation)
        if hint:
            msg += " " + hint

    row = {"timestamp": datetime.now(timezone.utc).isoformat(), "user": user, "src_label": onto.nodes[src].label,
           "relation": relation, "dst_label": onto.nodes[dst].label, "src_type": str(onto.nodes[src].node_type),
           "dst_type": str(onto.nodes[dst].node_type), "src_id": src, "dst_id": dst,
           "accepted": bool(dec), "promoted": promoted, "violations": "|".join(v[0] for v in dec.violations),
           "action": "assert"}
    append_log(path, [row], ASSERTION_COLS)
    return dec, msg


# ---------------------------------------------------------------- revision
def _log_action(onto, user, src, rel, dst, action, path=None):
    path = path or config.USER_ASSERTIONS_PATH
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), "user": user, "src_label": onto.nodes[src].label,
           "relation": rel, "dst_label": onto.nodes[dst].label, "src_type": str(onto.nodes[src].node_type),
           "dst_type": str(onto.nodes[dst].node_type), "src_id": src, "dst_id": dst, "accepted": True,
           "promoted": True, "violations": "", "action": action}
    append_log(path, [row], ASSERTION_COLS)


def retract_relation(onto: Ontology, user: str, src_label: str, relation: str, dst_label: str) -> tuple[bool, str]:
    """Remove a typed edge (from the shared graph and the user's overlay) and
    log the retraction so it survives a restart. Revisable, not append-only."""
    src, dst = resolve(onto, src_label), resolve(onto, dst_label)
    if not (src and dst):
        return False, "One of the two tags does not exist."
    removed = onto.retract(src, relation, dst, layer=SHARED) | onto.retract(src, relation, dst, layer=overlay(user))
    if not removed:
        return False, "No such relation to remove."
    _log_action(onto, user, src, relation, dst, "retract")
    return True, f"Removed: {onto.nodes[src].label} {USER_RELATIONS.get(relation, relation)} {onto.nodes[dst].label}."


def relations_of(onto: Ontology, label: str) -> list[dict]:
    """Typed relations a tag participates in (shared + any overlay), for the revision view."""
    nid = resolve(onto, label)
    if not nid:
        return []
    out = []
    for e in onto.edges.values():
        if (e.src == nid or e.dst == nid) and R.RELATIONS[e.rel].layer == "ontological":
            out.append({"src": onto.nodes[e.src].label, "relation": e.rel, "dst": onto.nodes[e.dst].label,
                        "layer": e.layer, "provenance": e.provenance, "confidence": e.confidence})
    return out


def rename_tag(onto: Ontology, user: str, label: str, new_label: str) -> tuple[bool, str]:
    """Change the preferred label; the old one becomes an alternate. Identity
    (the node id) and every assignment and relation are untouched."""
    nid = resolve(onto, label)
    if not nid or not nid.startswith("user:"):
        return False, "Only user-created tags can be renamed."
    other = resolve(onto, new_label)
    if other and other != nid:
        return False, f"'{new_label}' already names another concept ({onto.nodes[other].label}). Merge instead."
    node = onto.nodes[nid]
    node.alt_labels.add(node.label)
    node.label = new_label.strip()
    _log_node(onto, nid, user)
    if hasattr(onto, "_label_index"):
        del onto._label_index
    return True, f"Renamed to '{node.label}'; '{label}' kept as an alternate label."


def set_definition(onto: Ontology, user: str, label: str, definition: str) -> tuple[bool, str]:
    nid = resolve(onto, label)
    if not nid or not nid.startswith("user:"):
        return False, "Only user-created tags can be defined here."
    onto.nodes[nid].definition = definition.strip() or None
    _log_node(onto, nid, user)
    return True, "Definition saved."


def retire_tag(onto: Ontology, user: str, label: str, restore: bool = False) -> tuple[bool, str]:
    """Hide a tag from pickers without deleting it: assignments, relations and
    history stay. Restore reverses it."""
    nid = resolve(onto, label)
    if not nid or not nid.startswith("user:"):
        return False, "Only user-created tags can be retired."
    onto.nodes[nid].status = "active" if restore else "retired"
    _log_node(onto, nid, user)
    return True, ("Restored" if restore else "Retired") + f" '{onto.nodes[nid].label}'."


def merge_tags(onto: Ontology, user: str, label: str, into_label: str) -> tuple[bool, str]:
    """Declare two tags the same concept: an equivalent edge, the merged tag's
    labels become alternates of the surviving one, and the merged tag is
    retired. Assignments on either label still collocate through equivalence."""
    a, b = resolve(onto, label), resolve(onto, into_label)
    if not (a and b) or a == b:
        return False, "Pick two different existing tags."
    if not a.startswith("user:"):
        return False, "Only a user-created tag can be merged into another."
    dec = onto.assert_edge(a, "equivalent", b, layer=SHARED, provenance=f"user:{user}")
    if not dec:
        return False, f"Cannot merge: {explain(dec.violations)}"
    _log_action(onto, user, a, "equivalent", b, "assert")
    na, nb = onto.nodes[a], onto.nodes[b]
    nb.alt_labels.update({na.label} | na.alt_labels)
    na.status = "retired"
    _log_node(onto, a, user); _log_node(onto, b, user) if b.startswith("user:") else None
    if hasattr(onto, "_label_index"):
        del onto._label_index
    return True, f"'{na.label}' merged into '{nb.label}'."


def suggest_relation(src_type, dst_type, tried: str) -> str:
    """A one-line hint when a relation was refused on type grounds: which
    relations fit these two node types."""
    st, dt = str(src_type), str(dst_type)
    fits = []
    for rel in ("is_a", "instance_of", "part_of", "aspect_of", "member_of", "associated", "equivalent"):
        sp = R.RELATIONS[rel]
        if NodeType(st) in sp.domain and NodeType(dt) in sp.range and (not sp.same_type or st == dt) and rel != tried:
            if rel in ("is_a", "has_subclass") and (st != "class" or dt != "class"):
                continue
            fits.append(USER_RELATIONS[rel])
    if not fits:
        return ""
    return f"Between a {st} and a {dt} you can say: " + ", ".join(fits) + "."


def vocabulary(onto: Ontology, include_retired: bool = False) -> pd.DataFrame:
    """The task vocabulary a coder applies: every user-created and task node,
    with kind, type, definition and method, sorted for a picker. FAST concepts
    are proposed in Guided, not listed here (there are 50,000 of them)."""
    rows = [{"node_id": n.id, "label": n.label, "kind": n.kind or "", "node_type": str(n.node_type),
             "provenance": n.provenance, "definition": n.definition or "", "status": n.status,
             "method": n.method or ("task" if n.id.startswith("task:") else ""), "level": n.level}
            for n in onto.nodes.values()
            if (n.id.startswith("user:") or (n.id.startswith("task:") and n.id.count(":") == 2))
            and (include_retired or n.status == "active")]
    df = pd.DataFrame(rows, columns=["node_id", "label", "kind", "node_type", "provenance", "definition", "status", "method", "level"])
    return df.sort_values(["kind", "label"], key=lambda c: c.str.lower()).reset_index(drop=True)


def search_fast(onto: Ontology, query: str, limit: int = 20) -> list[str]:
    """Case-insensitive substring search over FAST preferred and alternate labels."""
    q = query.strip().lower()
    if len(q) < 2:
        return []
    hits = []
    for n in onto.nodes.values():
        if n.provenance != "fast":
            continue
        if q in n.label.lower() or any(q in a.lower() for a in n.alt_labels):
            hits.append(n.label)
            if len(hits) >= limit * 3:
                break
    hits.sort(key=lambda l: (not l.lower().startswith(q), len(l)))
    return hits[:limit]


def edges_for_expansion(onto: Ontology, user: str | None = None) -> pd.DataFrame:
    """Typed edges the UI expands through: shared layer plus this user's
    overlay, as src_label/dst_label/relation/weight(=confidence)."""
    layers = {SHARED} | ({overlay(user)} if user else set())
    rows = [{"src_label": onto.nodes[e.src].label, "dst_label": onto.nodes[e.dst].label,
             "relation": e.rel, "weight": e.confidence, "layer": e.layer}
            for e in onto.edges.values() if e.layer in layers and R.RELATIONS[e.rel].layer == "ontological"]
    return pd.DataFrame(rows, columns=["src_label", "dst_label", "relation", "weight", "layer"])
