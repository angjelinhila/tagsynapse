"""Structural constraints - the checker Q(f, r, c) of TAG_MODEL §13, made real.

Every rule here is one the ontology doc (docs/ONTOLOGY.md §4) claims. If a
rule is not enforced here, the doc must not claim it. Each check returns a
list of violations as tuples (code, ...details); an empty list means the
assertion is admissible.

Rules (ontological relations only; empirical relations are observations and
skip everything except node existence):

  nodes_exist          both endpoints are known nodes
  domain / range       subject and object types allowed by the relation
  same_type            relations that require matching node types (is_a, part_of, equivalent)
  individuals_leaves   an individual/event has no subclasses and no instances
  irreflexive          x R x for antisymmetric relations
  acyclic              the derived navigational hierarchy never cycles, across relation
                       types: x is_a y and y part_of x is a cycle even though neither
                       relation alone sees it
  antisymmetric        y R x already holds, so x R y would contradict it
  facet_consistent     is_a never crosses FAST facets (no cross-facet subclassing)
  equivalent_vs_hier   x ≡ y together with x is_a y (or part_of) is inconsistent
  part_is_not_kind     part_of and is_a asserted between the same pair is a confusion
  instance_once        an individual can be instance_of many classes, but not of
                       a class and that class's ancestor redundantly? - allowed (OWL allows it);
                       what is refused is instance_of an *individual*
"""
from __future__ import annotations

from . import relations as R
from .relations import NodeType


def _type(onto, node_id):
    return onto.nodes[node_id].node_type


def check_edge(onto, edge) -> list:
    v: list = []
    spec = R.RELATIONS.get(edge.rel)
    if spec is None:
        return [("unknown_relation", edge.rel)]
    if edge.src not in onto.nodes or edge.dst not in onto.nodes:
        return [("nodes_exist", edge.src if edge.src not in onto.nodes else edge.dst)]
    if spec.layer == "navigational":
        return [("navigational_never_asserted", edge.rel)]
    if spec.layer == "empirical":
        return v  # observations: no ontological constraints

    s_t, d_t = _type(onto, edge.src), _type(onto, edge.dst)
    # an overlay assertion is checked against the shared graph plus that overlay
    layers = ("shared",) if edge.layer == "shared" else ("shared", edge.layer)

    if s_t not in spec.domain:
        v.append(("domain", edge.rel, str(s_t)))
    if d_t not in spec.range:
        v.append(("range", edge.rel, str(d_t)))
    if spec.same_type and s_t != d_t:
        v.append(("same_type", edge.rel, str(s_t), str(d_t)))

    # individuals and events are leaves for the taxonomy
    if edge.rel in ("is_a", "has_subclass") and (s_t != NodeType.CLASS or d_t != NodeType.CLASS):
        v.append(("individuals_leaves", edge.rel))
    if edge.rel == "instance_of" and d_t != NodeType.CLASS:
        v.append(("individuals_leaves", "instance_of_individual"))

    if spec.antisymmetric and edge.src == edge.dst:
        v.append(("irreflexive", edge.rel))

    if spec.antisymmetric and spec.inverse and spec.inverse != edge.rel:
        # would x R y contradict an existing y R x (directly or through closure)?
        if edge.src in onto.out(edge.dst, edge.rel, layers=layers):
            v.append(("antisymmetric", edge.rel, edge.dst, edge.src))
        elif spec.transitive and edge.src in onto.closure(edge.dst, edge.rel, layers=layers):
            v.append(("acyclic", edge.rel, edge.dst, edge.src))
        # ...and across the whole broader family: if src is already navigationally
        # broader than dst by *any* chain, asserting src-below-dst closes a cycle
        elif spec.nav_weight is not None and edge.src in onto.broader_nav(edge.dst, layers=layers, max_hops=50):
            v.append(("acyclic", "navigational", edge.dst, edge.src))

    if edge.rel == "is_a":
        sf, df = onto.nodes[edge.src].facet, onto.nodes[edge.dst].facet
        if sf and df and sf != df:
            v.append(("facet_consistent", sf, df))

    # equivalence vs hierarchy
    if edge.rel == "equivalent":
        for rel in ("is_a", "part_of", "instance_of", "aspect_of"):
            if edge.dst in onto.out(edge.src, rel, layers=layers) or edge.src in onto.out(edge.dst, rel, layers=layers):
                v.append(("equivalent_vs_hier", rel))
    elif edge.rel in ("is_a", "part_of", "instance_of", "aspect_of"):
        if edge.dst in onto.out(edge.src, "equivalent", layers=layers):
            v.append(("equivalent_vs_hier", edge.rel))

    # a part of an X is not a kind of X, and vice versa, for the same pair
    if edge.rel == "is_a" and edge.dst in onto.out(edge.src, "part_of", layers=layers):
        v.append(("part_is_not_kind", "part_of_already"))
    if edge.rel == "part_of" and edge.dst in onto.out(edge.src, "is_a", layers=layers):
        v.append(("part_is_not_kind", "is_a_already"))

    return v


def check_retype(onto, node_id: str, new_type: NodeType) -> list:
    """Re-validate every edge the node participates in as if the node already
    had the new type. The cheapest honest way to answer 'what breaks?'."""
    old = onto.nodes[node_id].node_type
    onto.nodes[node_id].node_type = new_type
    try:
        violations = []
        for e in onto.edges.values():
            if e.src == node_id or e.dst == node_id:
                # presence-based rules (antisymmetric/acyclic) would trivially fire
                # on an edge that is already stored, so only type rules count here
                for code in check_edge(onto, e):
                    if code[0] not in ("antisymmetric", "acyclic", "equivalent_vs_hier", "part_is_not_kind"):
                        violations.append((e.rel, e.src, e.dst) + tuple(code))
        return violations
    finally:
        onto.nodes[node_id].node_type = old
