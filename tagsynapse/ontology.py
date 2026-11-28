"""The Tag Knowledge Graph as a typed ontology (docs/ONTOLOGY.md).

Nodes carry a type (class / individual / event), a preferred label and any
number of alternate labels; identity lives in the node id, never in a string.
Edges are typed relations from tagsynapse.relations, each with provenance
(fast / system / user:<id> / curator), a confidence, and a layer:

    shared          the ontology everyone sees
    overlay:<user>  that user's own assertions; effective for them immediately,
                    promoted to shared when they clear the bar (see propose/promote)

Every assertion passes the constraint checker (tagsynapse.constraints) before
it is stored; a rejected assertion is returned as a Decision, never raised,
because the caller is usually a UI that needs to explain the refusal.

Reasoning here is deliberately small and explicit:
    closure()      transitive / composed relations, following COMPOSITION only
    inherits()     the classes a node is (instance_of -> is_a chain, through equivalents)
    reachable()    everything a class reaches downward: subclasses, their instances...
    broader_nav()  the derived navigational hierarchy with hop-decayed weights
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from . import relations as R
from .relations import NodeType

SHARED = "shared"
_COMPOSITION_HEADS = frozenset(k[0] for k in R.COMPOSITION)


def overlay(user_id: str) -> str:
    return f"overlay:{user_id}"


@dataclass
class Node:
    id: str
    label: str
    node_type: NodeType
    facet: str | None = None             # FAST facet when imported from FAST
    alt_labels: set[str] = field(default_factory=set)
    provenance: str = "system"
    kind: str | None = None              # task-relative kind: topic / actor / stance / frame / discursive_role / event
    definition: str | None = None        # scope note: what the tag means and when to apply it
    status: str = "active"               # active | retired (kept for history and assignments, hidden from pickers)
    method: str | None = None            # top_down (authored in the Vocabulary tab) | bottom_up (created while tagging)
    level: int = 1                       # abstraction level within its kind: 1 code, 2 category, 3 theme...

    def __post_init__(self):
        self.node_type = NodeType(self.node_type)


@dataclass(frozen=True)
class Edge:
    src: str
    rel: str
    dst: str
    layer: str = SHARED
    provenance: str = "system"
    confidence: float = 1.0
    weight: float | None = None          # empirical weight (Jaccard, cosine...) when applicable

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.src, self.rel, self.dst, self.layer)


@dataclass
class Decision:
    accepted: bool
    edge: Edge | None
    violations: list = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.accepted


class Ontology:
    def __init__(self):
        self.nodes: dict[str, Node] = {}
        self.edges: dict[tuple, Edge] = {}
        self._out: dict[tuple[str, str], dict[str, set[str]]] = {}  # (layer, src) -> rel -> {dst}

    # ------------------------------------------------------------------ nodes
    def add_node(self, id: str, label: str, node_type: NodeType | str, *, facet: str | None = None,
                 alt_labels=(), provenance: str = "system", kind: str | None = None) -> Node:
        if id in self.nodes:
            n = self.nodes[id]
            n.alt_labels.update(alt_labels)
            if kind and not n.kind:
                n.kind = kind
            return n
        n = Node(id, label, NodeType(node_type), facet=facet, alt_labels=set(alt_labels), provenance=provenance, kind=kind)
        self.nodes[id] = n
        return n

    def node(self, id: str) -> Node:
        try:
            return self.nodes[id]
        except KeyError:
            raise KeyError(f"unknown node {id!r}") from None

    def retype(self, id: str, node_type: NodeType | str, *, provenance: str = "curator") -> Decision:
        """Changing a node's type cascades through every inheritance chain, so it
        is a backbone operation: curator-only, and re-validated against every
        edge the node participates in."""
        from .constraints import check_retype
        if not provenance.startswith("curator"):
            return Decision(False, None, [("retype_requires_curator", id)])
        violations = check_retype(self, id, NodeType(node_type))
        if violations:
            return Decision(False, None, violations)
        self.nodes[id].node_type = NodeType(node_type)
        return Decision(True, None)

    # ------------------------------------------------------------------ edges
    def _index(self, e: Edge, add: bool = True):
        d = self._out.setdefault((e.layer, e.src), {}).setdefault(e.rel, set())
        (d.add if add else d.discard)(e.dst)
        spec = R.spec(e.rel)
        if spec.symmetric:
            d2 = self._out.setdefault((e.layer, e.dst), {}).setdefault(e.rel, set())
            (d2.add if add else d2.discard)(e.src)
        elif spec.inverse and spec.inverse != e.rel:
            d2 = self._out.setdefault((e.layer, e.dst), {}).setdefault(spec.inverse, set())
            (d2.add if add else d2.discard)(e.src)

    def assert_edge(self, src: str, rel: str, dst: str, *, layer: str = SHARED, provenance: str = "system",
                    confidence: float = 1.0, weight: float | None = None) -> Decision:
        """Validate and store. Empirical relations skip the ontological checks
        (they are observations), but still need both nodes to exist."""
        from .constraints import check_edge
        edge = Edge(src, rel, dst, layer, provenance, confidence, weight)
        violations = check_edge(self, edge)
        if violations:
            return Decision(False, edge, violations)
        self.edges[edge.key] = edge
        self._index(edge)
        return Decision(True, edge)

    def retract(self, src: str, rel: str, dst: str, layer: str = SHARED) -> bool:
        e = self.edges.pop((src, rel, dst, layer), None)
        if e is None:
            return False
        self._index(e, add=False)
        return True

    def has_edge(self, src: str, rel: str, dst: str, layer: str = SHARED) -> bool:
        return (src, rel, dst, layer) in self.edges

    def out(self, src: str, rel: str, *, layers=(SHARED,)) -> set[str]:
        """Direct objects of `src rel ?` across the given layers (no closure)."""
        found: set[str] = set()
        for layer in layers:
            found |= self._out.get((layer, src), {}).get(rel, set())
        return found

    def edges_of(self, node: str, *, layers=(SHARED,)) -> list[Edge]:
        return [e for e in self.edges.values() if e.layer in layers and (e.src == node or e.dst == node)]

    # ------------------------------------------------------------- reasoning
    def closure(self, src: str, rel: str, *, layers=(SHARED,), max_hops: int = 50) -> dict[str, int]:
        """Objects reachable from src by `rel`, following the relation's own
        transitivity and the sanctioned COMPOSITION rules only. Returns
        {node: hops}. A path is a chain of edges whose relations compose,
        step by step, into a single held relation; nodes are reported where
        the held relation equals `rel`.

        Equivalents of the source are folded in first (x ≡ y, y is_a z => x is_a z).
        """
        start = {src} | self._equivalents(src, layers)
        seen: dict[str, int] = {}
        # state = (node, relation held so far); None = nothing stepped yet
        frontier: deque[tuple[str, str | None, int]] = deque((s, None, 0) for s in start)
        visited: set[tuple[str, str | None]] = {(s, None) for s in start}
        while frontier:
            node, held, hops = frontier.popleft()
            if hops >= max_hops:
                continue
            for layer in layers:
                for step_rel, dsts in self._out.get((layer, node), {}).items():
                    if held is None:
                        # first step: the target relation itself, or anything that can start a composition chain
                        new_held = step_rel if (step_rel == rel or step_rel in _COMPOSITION_HEADS) else None
                    else:
                        new_held = R.COMPOSITION.get((held, step_rel))
                        # a transitive relation composes with itself even if not listed
                        if new_held is None and held == step_rel and R.RELATIONS[step_rel].transitive:
                            new_held = step_rel
                    if new_held is None:
                        continue
                    for d in dsts:
                        if d in start:
                            continue
                        if new_held == rel and (d not in seen or hops + 1 < seen[d]):
                            seen[d] = hops + 1
                        if (d, new_held) not in visited:
                            visited.add((d, new_held))
                            frontier.append((d, new_held, hops + 1))
        return seen

    def _equivalents(self, node: str, layers=(SHARED,)) -> set[str]:
        out: set[str] = set()
        q = deque([node])
        while q:
            n = q.popleft()
            for layer in layers:
                for e in self._out.get((layer, n), {}).get("equivalent", set()):
                    if e != node and e not in out:
                        out.add(e)
                        q.append(e)
        return out

    def inherits(self, node: str, *, layers=(SHARED,)) -> set[str]:
        """The classes `node` is, for property inheritance: its is_a ancestors
        if it is a class; the classes it is an instance of and all their
        is_a ancestors if it is an individual or event. Through equivalents."""
        n = self.node(node)
        if n.node_type == NodeType.CLASS:
            return set(self.closure(node, "is_a", layers=layers))
        classes = set(self.closure(node, "instance_of", layers=layers))
        # a version inherits through the thing it is a version of
        for base in self.out(node, "version_of", layers=layers):
            classes |= self.inherits(base, layers=layers)
        return classes

    def reachable(self, cls: str, *, layers=(SHARED,)) -> dict[str, str]:
        """Everything hierarchically beneath a class: subclasses (transitively),
        their instances, and the versions of those instances. Returns
        {node: how} where how is 'subclass' | 'instance' | 'version'.
        Nothing is reachable *through* an individual except its versions."""
        found: dict[str, str] = {}
        roots = {cls} | self._equivalents(cls, layers)
        q = deque(roots)
        subs: set[str] = set()
        while q:
            n = q.popleft()
            for d in self.out(n, "has_subclass", layers=layers) | self._equivalents(n, layers):
                if d not in roots and d not in subs:
                    subs.add(d)
                    q.append(d)
        for s in subs:
            found[s] = "subclass"
        for s in roots | subs:
            for inst in self.out(s, "has_instance", layers=layers):
                found[inst] = "instance"
                for v in self.out(inst, "has_version", layers=layers):
                    found[v] = "version"
        return found

    def broader_nav(self, node: str, *, layers=(SHARED,), decay: float = 0.8, max_hops: int = 6) -> dict[str, float]:
        """Derived navigational 'broader' with weights: each ontological
        relation contributes its nav_weight, multiplied by decay per hop.
        This is the SKOS-style hierarchy the UI shows and retrieval expands
        through; it is never stored."""
        weights: dict[str, float] = {}
        frontier: deque[tuple[str, float, int]] = deque([(node, 1.0, 0)])
        seen = {node}
        while frontier:
            n, w, hops = frontier.popleft()
            if hops >= max_hops:
                continue
            for rel, nav_w in R.NAVIGATIONAL_BROADER.items():
                for d in self.out(n, rel, layers=layers):
                    nw = w * nav_w * (decay if hops else 1.0)
                    if d not in weights or nw > weights[d]:
                        weights[d] = nw
                    if d not in seen:
                        seen.add(d)
                        frontier.append((d, nw, hops + 1))
        return weights

    # --------------------------------------------------------- overlay/promote
    def propose(self, user_id: str, src: str, rel: str, dst: str, *, confidence: float = 1.0) -> Decision:
        """A user's assertion: validated against the shared graph plus their own
        overlay, stored in their overlay. Effective for them immediately."""
        return self.assert_edge(src, rel, dst, layer=overlay(user_id), provenance=f"user:{user_id}",
                                confidence=confidence)

    def support(self, src: str, rel: str, dst: str) -> list[Edge]:
        """Every overlay edge asserting the same triple - the evidence for promotion."""
        return [e for e in self.edges.values() if e.layer.startswith("overlay:") and (e.src, e.rel, e.dst) == (src, rel, dst)]

    def promote(self, src: str, rel: str, dst: str, *, min_users: int = 2, provenance: str = "system:promoted") -> Decision:
        """Move a triple into the shared layer when enough independent users
        assert it (or when a curator calls this with min_users=0)."""
        sup = self.support(src, rel, dst)
        users = {e.provenance for e in sup}
        if len(users) < min_users:
            return Decision(False, None, [("insufficient_support", len(users), min_users)])
        conf = max((e.confidence for e in sup), default=1.0)
        return self.assert_edge(src, rel, dst, layer=SHARED, provenance=provenance, confidence=conf)

    # ---------------------------------------------------------------- import
    def load_trusted(self, nodes_df, edges_df) -> None:
        """Bulk-load an already-validated graph (the CSVs the importer wrote)
        without re-running the checker on every edge. Anything asserted after
        this goes through assert_edge as usual."""
        for r in nodes_df.itertuples(index=False):
            alts = [a for a in str(getattr(r, "alt_labels", "") or "").split("|") if a and a != "nan"]
            facet = getattr(r, "facet", None)
            kind = getattr(r, "kind", None)
            self.add_node(str(r.node_id), str(r.label), r.node_type, facet=None if facet != facet else facet,
                          alt_labels=alts, provenance=str(getattr(r, "provenance", "system")),
                          kind=None if kind is None or kind != kind or not kind else str(kind))
        for r in edges_df.itertuples(index=False):
            w = getattr(r, "weight", None)
            e = Edge(str(r.src_id), str(r.relation), str(r.dst_id), str(getattr(r, "layer", SHARED)),
                     str(getattr(r, "provenance", "system")), float(getattr(r, "confidence", 1.0)),
                     None if w is None or w != w else float(w))
            if e.rel in R.RELATIONS and e.src in self.nodes and e.dst in self.nodes:
                self.edges[e.key] = e
                self._index(e)

    # ---------------------------------------------------------------- export
    def edges_df(self):
        import pandas as pd
        cols = ["src_id", "src_label", "relation", "dst_id", "dst_label", "layer", "provenance", "confidence", "weight", "bucket"]
        if not self.edges:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([{
            "src_id": e.src, "src_label": self.nodes[e.src].label, "relation": e.rel,
            "dst_id": e.dst, "dst_label": self.nodes[e.dst].label, "layer": e.layer,
            "provenance": e.provenance, "confidence": e.confidence, "weight": e.weight,
            "bucket": R.relation_bucket(e.rel),
        } for e in self.edges.values()])

    def nodes_df(self):
        import pandas as pd
        return pd.DataFrame([{
            "node_id": n.id, "label": n.label, "node_type": str(n.node_type), "facet": n.facet,
            "alt_labels": "|".join(sorted(n.alt_labels)), "provenance": n.provenance, "kind": n.kind,
            "definition": n.definition, "status": n.status, "method": n.method, "level": n.level,
        } for n in self.nodes.values()])
