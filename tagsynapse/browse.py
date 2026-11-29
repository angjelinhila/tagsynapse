"""Top-down retrieval: navigate the structure and let the units come to you.

Two entry points over the same machinery:
  by kind  - a task kind's categories and values (stance dimensions, roles...)
  by FAST  - breadcrumbs down the controlled vocabulary

Every node carries a count of the units reachable through it: units tagged
with the node itself or with anything filed beneath it (subclasses,
instances, aspects, parts, members, untyped FAST narrower links, equivalents).
That reachability is the collocation the basic-level problem lacked: a query
at Machine learning reaches units tagged neural nets without anyone typing
either. No Streamlit here.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import relations as R
from .ontology import SHARED

# relations that make the subject NARROWER than the object (navigational broader family)
BROADER_RELS = ["is_a", "instance_of", "aspect_of", "part_of", "member_of", "version_of", "broader_unclassified"]
# their inverses: object -> children
NARROWER_RELS = [R.RELATIONS[r].inverse for r in BROADER_RELS if R.RELATIONS[r].inverse]


class Browser:
    """Counts and navigation over one corpus' assignments. Build once per
    (ontology, assignment table); cheap to query afterwards."""

    def __init__(self, onto, assign_df: pd.DataFrame, resolve, *, layers=(SHARED,)):
        self.onto = onto
        self.layers = layers
        self.resolve = resolve
        # label -> node id, node id -> row ids (direct assignments only)
        self.direct: dict[str, set[int]] = {}
        self.unresolved: dict[str, set[int]] = {}
        if assign_df is not None and not assign_df.empty:
            for lab, grp in assign_df.groupby("tag_label"):
                nid = resolve(onto, str(lab))
                rows = set(int(x) for x in grp["row_id"])
                if nid:
                    self.direct.setdefault(nid, set()).update(rows)
                else:
                    self.unresolved.setdefault(str(lab), set()).update(rows)
        # ancestors of every tagged node, once
        self._anc: dict[str, set[str]] = {nid: self._ancestors(nid) for nid in self.direct}

    # ---------------------------------------------------------------- structure
    def _ancestors(self, nid: str) -> set[str]:
        seen, frontier = set(), {nid}
        while frontier:
            nxt = set()
            for n in frontier:
                for rel in BROADER_RELS:
                    for p in self.onto.out(n, rel, layers=self.layers):
                        if p not in seen:
                            nxt.add(p)
                for q in self.onto.out(n, "equivalent", layers=self.layers):
                    if q not in seen:
                        nxt.add(q)
            seen |= nxt
            frontier = nxt
        return seen

    def children(self, nid: str) -> list[str]:
        out: set[str] = set()
        for rel in NARROWER_RELS:
            out |= self.onto.out(nid, rel, layers=self.layers)
        out.discard(nid)
        return sorted(out, key=lambda n: self.onto.nodes[n].label.lower())

    def parents(self, nid: str) -> list[str]:
        out: set[str] = set()
        for rel in BROADER_RELS:
            out |= self.onto.out(nid, rel, layers=self.layers)
        out.discard(nid)
        return sorted(out, key=lambda n: self.onto.nodes[n].label.lower())

    # ---------------------------------------------------------------- counts
    def rows_beneath(self, nid: str) -> set[int]:
        """Units tagged with nid or with anything that has nid among its ancestors."""
        rows = set(self.direct.get(nid, set()))
        for t, anc in self._anc.items():
            if nid in anc:
                rows |= self.direct[t]
        return rows

    def count(self, nid: str) -> int:
        return len(self.rows_beneath(nid))

    def tagged_nodes(self) -> list[str]:
        return sorted(self.direct, key=lambda n: -len(self.direct[n]))

    # ---------------------------------------------------------------- by kind
    def kind_tree(self, kind: str, root_id: str | None, *, include_empty: bool = True) -> list[dict]:
        """Rows (node_id, label, level, parent_id, count, direct) for a kind:
        the root's children recursively, plus user tags of the kind that are
        not under the root (Topic, Actor) grouped flat."""
        nodes = self.onto.nodes
        out, seen = [], set()
        def walk(nid, depth, parent):
            if nid in seen:
                return
            seen.add(nid)
            n = nodes[nid]
            if n.status != "active":
                return
            c = self.count(nid)
            if include_empty or c:
                out.append({"node_id": nid, "label": n.label, "depth": depth, "parent_id": parent, "count": c,
                            "direct": len(self.direct.get(nid, ())), "level": n.level, "definition": n.definition or ""})
            for ch in self.children(nid):
                if nodes[ch].kind == kind or ch.startswith(f"task:{kind}:") or ch.startswith("user:"):
                    walk(ch, depth + 1, nid)
        if root_id and root_id in nodes:
            for ch in self.children(root_id):
                walk(ch, 0, root_id)
        for nid, n in nodes.items():
            if n.kind == kind and nid not in seen and nid.startswith("user:") and n.status == "active":
                c = self.count(nid)
                if include_empty or c:
                    out.append({"node_id": nid, "label": n.label, "depth": 0, "parent_id": None, "count": c,
                                "direct": len(self.direct.get(nid, ())), "level": n.level, "definition": n.definition or ""})
                seen.add(nid)
        return out

    # ---------------------------------------------------------------- by FAST
    def fast_entry_points(self, limit: int = 30) -> list[dict]:
        """FAST headings that have units beneath them, most first: where to start."""
        hits = {}
        for t in self.direct:
            for a in {t} | self._anc.get(t, set()):
                if a in self.onto.nodes and self.onto.nodes[a].provenance == "fast":
                    hits.setdefault(a, set()).update(self.rows_beneath(a) if a == t else self.direct[t])
        rows = [{"node_id": a, "label": self.onto.nodes[a].label, "count": self.count(a)} for a in hits]
        return sorted(rows, key=lambda r: (-r["count"], r["label"]))[:limit]

    def fast_children(self, nid: str, *, only_with_units: bool = True) -> list[dict]:
        rows = []
        for ch in self.children(nid):
            n = self.onto.nodes[ch]
            if n.status != "active":
                continue
            c = self.count(ch)
            if only_with_units and not c:
                continue
            rows.append({"node_id": ch, "label": n.label, "count": c, "provenance": n.provenance,
                         "kind": n.kind or "", "n_children": len(self.children(ch))})
        return rows

    def breadcrumbs(self, nid: str, max_depth: int = 6) -> list[list[str]]:
        """Paths of ancestors (nearest first), for a breadcrumb bar."""
        paths, frontier = [], [[nid]]
        for _ in range(max_depth):
            nxt = []
            for path in frontier:
                ps = self.parents(path[-1])
                if not ps:
                    paths.append(path)
                for p in ps[:2]:
                    nxt.append(path + [p])
            if not nxt:
                break
            frontier = nxt
        paths += frontier
        return [list(reversed(p)) for p in paths[:3]]


def combine(selections: list[set[int]], mode: str = "and") -> set[int]:
    if not selections:
        return set()
    if mode == "or":
        out = set()
        for s in selections:
            out |= s
        return out
    out = set(selections[0])
    for s in selections[1:]:
        out &= s
    return out
