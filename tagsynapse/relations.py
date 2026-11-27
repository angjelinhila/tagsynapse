"""Relation vocabulary for the Tag Knowledge Graph (docs/ONTOLOGY.md).

Two layers over the same nodes, and they are not the same thing:

  Ontological layer - typed relations with formal properties (transitivity,
      symmetry, antisymmetry, domain/range by node type). This is what the
      reasoner, the inheritance rules and the constraint checker operate on.
      Modelled on OWL/RDFS (is_a vs instance_of), the Relation Ontology
      (part_of / has_part), WordNet (part vs member meronymy), and OntoClean.

  Navigational layer - what the UI shows as "broader / narrower / related".
      Derived from the ontological layer by NAVIGATIONAL_BROADER, never
      asserted directly. SKOS broader is this layer: it deliberately
      conflates subclass, instance, part and aspect, which is fine for
      browsing and wrong for inference.

  Empirical layer - observed from use (coUsedWith, semantic_neighbor). Evidence,
      never assertion. Weighted, never crisp.

`relation_bucket` is kept for the existing UI and edge files: it collapses any
raw relation string (FAST codes, typed names, legacy "user_parent"...) into the
five navigational buckets.
"""
from dataclasses import dataclass
from enum import Enum


class NodeType(str, Enum):
    CLASS = "class"            # a kind: there can be many of these, and kinds beneath it
    INDIVIDUAL = "individual"  # one thing: a named model, a person, an organisation
    EVENT = "event"            # one happening: a release, a crisis

    def __str__(self) -> str:
        return self.value


# FAST facets -> node types (docs/ONTOLOGY.md §5). Chronological is a property, not a node.
FAST_FACET_TYPE = {
    "Topical": NodeType.CLASS,
    "Form/Genre": NodeType.CLASS,
    "FormGenre": NodeType.CLASS,
    "Personal": NodeType.INDIVIDUAL,
    "Corporate": NodeType.INDIVIDUAL,
    "Geographic": NodeType.INDIVIDUAL,
    "Title": NodeType.INDIVIDUAL,
    "Event": NodeType.EVENT,
    "Meeting": NodeType.EVENT,
}

ANY = frozenset(NodeType)
CLS = frozenset({NodeType.CLASS})
IND = frozenset({NodeType.INDIVIDUAL})
IND_EVT = frozenset({NodeType.INDIVIDUAL, NodeType.EVENT})


@dataclass(frozen=True)
class RelationSpec:
    name: str
    layer: str                       # "ontological" | "navigational" | "empirical"
    inverse: str | None = None
    transitive: bool = False
    symmetric: bool = False
    antisymmetric: bool = False
    reflexive: bool = False
    domain: frozenset = ANY          # allowed node types of the subject
    range: frozenset = ANY           # allowed node types of the object
    same_type: bool = False          # subject and object must share a node type
    inherits_properties: bool = False  # does the subject inherit class-level properties from the object?
    nav_weight: float | None = None  # weight when derived into navigational "broader"; None = not a broader relation
    doc: str = ""


RELATIONS: dict[str, RelationSpec] = {}


def _r(spec: RelationSpec) -> RelationSpec:
    RELATIONS[spec.name] = spec
    return spec


# --- Ontological ----------------------------------------------------------
IS_A = _r(RelationSpec(
    "is_a", "ontological", inverse="has_subclass", transitive=True, antisymmetric=True,
    domain=CLS, range=CLS, same_type=True, inherits_properties=True, nav_weight=1.0,
    doc="Subclass. rdfs:subClassOf. agentic AI is_a intelligent agents."))
_r(RelationSpec("has_subclass", "ontological", inverse="is_a", domain=CLS, range=CLS, same_type=True))

INSTANCE_OF = _r(RelationSpec(
    "instance_of", "ontological", inverse="has_instance", transitive=False, antisymmetric=True,
    domain=IND_EVT, range=CLS, inherits_properties=True, nav_weight=1.0,
    doc="Membership. rdf:type. One step only; an instance has no instances. GPT-4 instance_of LLMs."))
_r(RelationSpec("has_instance", "ontological", inverse="instance_of", domain=CLS, range=IND_EVT))

PART_OF = _r(RelationSpec(
    "part_of", "ontological", inverse="has_part", transitive=True, antisymmetric=True,
    same_type=True, nav_weight=0.6,
    doc="Mereology (RO part_of). attention head part_of transformer. Does NOT compose into is_a: a part of an X is not a kind of X."))
_r(RelationSpec("has_part", "ontological", inverse="part_of", transitive=True, antisymmetric=True, same_type=True))

MEMBER_OF = _r(RelationSpec(
    "member_of", "ontological", inverse="has_member", transitive=False, antisymmetric=True,
    domain=IND, range=IND, nav_weight=0.7,
    doc="WordNet member meronymy between individuals. Sam Altman member_of OpenAI."))
_r(RelationSpec("has_member", "ontological", inverse="member_of", domain=IND, range=IND))

ASPECT_OF = _r(RelationSpec(
    "aspect_of", "ontological", inverse="has_aspect", transitive=False, antisymmetric=True,
    domain=CLS, range=CLS, nav_weight=0.8,
    doc="FAST's '--Moral and ethical aspects' subdivisions: a facet of a topic, not a kind, part or instance of it."))
_r(RelationSpec("has_aspect", "ontological", inverse="aspect_of", domain=CLS, range=CLS))

HAS_VERSION = _r(RelationSpec(
    "has_version", "ontological", inverse="version_of", transitive=False, antisymmetric=True,
    domain=IND, range=IND, nav_weight=None,
    doc="SWO-style versioning between individuals. GPT-4 has_version gpt-4-0613. Versions are not kinds."))
_r(RelationSpec("version_of", "ontological", inverse="has_version", domain=IND, range=IND, nav_weight=1.0))

BROADER_UNCLASSIFIED = _r(RelationSpec(
    "broader_unclassified", "ontological", inverse="narrower_unclassified", transitive=True, antisymmetric=True,
    domain=CLS, range=CLS, same_type=True, inherits_properties=False, nav_weight=0.9,
    doc="FAST/SKOS broader whose ontological type (is_a / part_of / aspect_of) has not been determined. "
        "Navigable, carries no inheritance; typed by rule or by a human, then replaced."))
_r(RelationSpec("narrower_unclassified", "ontological", inverse="broader_unclassified", transitive=True,
                antisymmetric=True, domain=CLS, range=CLS, same_type=True))

EQUIVALENT = _r(RelationSpec(
    "equivalent", "ontological", inverse="equivalent", transitive=True, symmetric=True, reflexive=True,
    same_type=True, inherits_properties=True,
    doc="Same concept, different label. owl:equivalentClass / owl:sameAs. Never asserted automatically."))

ASSOCIATED = _r(RelationSpec(
    "associated", "ontological", inverse="associated", symmetric=True,
    doc="skos:related. Asserted or validated associative link; weight = similarity when system-proposed."))

# --- Navigational (derived) -----------------------------------------------
_r(RelationSpec("broader", "navigational", inverse="narrower", transitive=True, nav_weight=1.0,
                doc="Derived: union of the nav_weight relations, each weighted. Never asserted."))
_r(RelationSpec("narrower", "navigational", inverse="broader", transitive=True))
_r(RelationSpec("related", "navigational", inverse="related", symmetric=True))

# --- Empirical --------------------------------------------------------------
_r(RelationSpec("coUsedWith", "empirical", inverse="coUsedWith", symmetric=True,
                doc="Observed co-assignment (TAG_MODEL §7). Weights: Jaccard, PMI, B(x,y)."))
_r(RelationSpec("semantic_neighbor", "empirical", inverse="semantic_neighbor", symmetric=True,
                doc="Embedding cosine above a threshold. Candidate generation only."))
_r(RelationSpec("usedFor", "empirical"))
_r(RelationSpec("createdBy", "empirical"))

ONTOLOGICAL_RELATIONS = frozenset(n for n, s in RELATIONS.items() if s.layer == "ontological")
EMPIRICAL_RELATIONS = frozenset(n for n, s in RELATIONS.items() if s.layer == "empirical")

# Relations whose assertion x R y makes y "broader" than x for navigation, with their weights.
NAVIGATIONAL_BROADER: dict[str, float] = {
    n: s.nav_weight for n, s in RELATIONS.items()
    if s.layer == "ontological" and s.nav_weight is not None
}

# Which chains of two relations yield a third (RO-style composition). Anything
# not listed does not compose: in particular part_of∘is_a is NOT is_a, and
# instance_of∘instance_of is nothing at all.
COMPOSITION: dict[tuple[str, str], str] = {
    ("is_a", "is_a"): "is_a",
    ("instance_of", "is_a"): "instance_of",       # GPT-4 instance_of LLM, LLM is_a NN  =>  GPT-4 instance_of NN
    ("part_of", "part_of"): "part_of",
    ("is_a", "part_of"): "part_of",               # every attention head is a transformer-part => part_of transformer
    ("version_of", "instance_of"): "instance_of", # gpt-4-0613 version_of GPT-4, GPT-4 instance_of LLM => it's an LLM
    ("equivalent", "is_a"): "is_a",
    ("is_a", "equivalent"): "is_a",
    ("equivalent", "instance_of"): "instance_of",
    ("instance_of", "equivalent"): "instance_of",
    ("equivalent", "equivalent"): "equivalent",
    ("broader_unclassified", "broader_unclassified"): "broader_unclassified",
}

# Relations through which class-level properties (node type, facet, constraints) flow downward.
INHERITANCE_RELATIONS = frozenset(n for n, s in RELATIONS.items() if s.inherits_properties)

# --- Legacy navigational buckets (the UI and old edge files) ---------------
BUCKETS = ("equivalence", "broader", "narrower", "cooccurs_with", "related")
INVERSE = {"broader": "narrower", "narrower": "broader", "equivalence": "equivalence"}

_BROADER_NAMES = frozenset(NAVIGATIONAL_BROADER) | {"broader"}
_NARROWER_NAMES = frozenset(RELATIONS[n].inverse for n in NAVIGATIONAL_BROADER if RELATIONS[n].inverse) | {"narrower"}


def relation_bucket(rel) -> str:
    """Map any raw relation string onto one of BUCKETS.

    Typed ontological names map exactly; legacy and FAST strings fall back to
    deliberately loose substring rules. Anything unrecognised is "related",
    never a hierarchy bucket: a mis-bucketed hierarchy edge is worse than a
    missed one, because it would flow into expansion as a parent link.
    """
    r = str(rel)
    if r in _BROADER_NAMES:
        return "broader"
    if r in _NARROWER_NAMES:
        return "narrower"
    if r == "equivalent":
        return "equivalence"
    if r in ("coUsedWith", "cooccurs_with"):
        return "cooccurs_with"
    rl = r.lower()
    if "equiv" in rl or "canon" in rl or "alias" in rl or "same" in rl:
        return "equivalence"
    if "broad" in rl or "parent" in rl or "super" in rl:
        return "broader"
    if "narrow" in rl or "child" in rl or "sub" in rl:
        return "narrower"
    if "cooccur" in rl or "coused" in rl or "co_used" in rl:
        return "cooccurs_with"
    return "related"


def is_hierarchical(bucket: str) -> bool:
    return bucket in ("broader", "narrower")


def is_empirical(bucket: str) -> bool:
    return bucket == "cooccurs_with"


def spec(name: str) -> RelationSpec:
    try:
        return RELATIONS[name]
    except KeyError:
        raise KeyError(f"unknown relation {name!r}; known: {sorted(RELATIONS)}") from None
