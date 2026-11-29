"""Task-relative categories for qualitative coding of threaded discourse.

These are not in FAST and are not meant to be: they are the kinds of code a
researcher applies to Reddit units, and they live in the user layer with
provenance "task". Each kind says what node type its tags get and whether
there is a root class the tags hang under.

  topic            what the unit is about       -> class, anchors to FAST concepts
  actor            who or what is implicated     -> individual (OpenAI, GPT-4, Hinton)
  stance           how the speaker leans         -> class, is_a Stance
  frame            through what lens             -> class, is_a Frame
  discursive_role  what kind of move this is     -> class, is_a Discursive role
  event            anchored to what happening    -> event, instance_of Event

Discursive roles come seeded, because they are the one kind where thread
structure matters most (a counter-claim replies to a claim). Stances and
frames start empty on purpose: those are the researcher's to define.
"""
from __future__ import annotations

from .ontology import Ontology, SHARED

PROVENANCE = "task"

from . import schema as S

# KINDS is derived from the current schema (docs/TASK_SCHEMA.md §7). It is
# refreshed by set_schema(), which kb.load_ontology calls after loading
# TAG_DATA_DIR/schema.json; the module-level default is the shipped schema.
KINDS: dict[str, dict] = {}
SCHEMA: S.Schema = S.default_schema()


def set_schema(schema: S.Schema) -> None:
    global KINDS, SCHEMA
    SCHEMA = schema
    KINDS = {name: {"label": k.label, "node_type": k.node_type, "root": k.root_relation != "none",
                    "seeds": [lab for lab, _, _ in S.seed_items(k)], "help": k.help, "spec": k} for name, k in schema.kinds.items()}


set_schema(SCHEMA)


def spec(kind: str | None) -> S.KindSpec | None:
    return SCHEMA.kinds.get(kind or "")


def root_id(kind: str) -> str:
    return f"task:{kind}"


def seed_id(kind: str, label: str) -> str:
    import re
    return f"task:{kind}:" + re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def node_type_for_kind(kind: str | None) -> str:
    return KINDS.get(kind or "", {}).get("node_type", "class")


def relation_for_kind(kind: str | None) -> tuple[str, str] | None:
    """The structural edge a tag of this kind gets automatically, if any."""
    k = spec(kind)
    if not k or k.root_relation == "none":
        return None
    return (k.root_relation, root_id(kind))


def ensure_task_roots(onto: Ontology) -> int:
    """Idempotently add each kind's root and seeds (with definitions) to the
    shared layer. A seed with a parent is filed under it; a seed that is a
    parent is a level-2 category. Seeds no longer in the schema are retired."""
    created = 0
    for kind, k in SCHEMA.kinds.items():
        if k.root_relation == "none":
            continue
        rid = root_id(kind)
        if rid not in onto.nodes:
            onto.add_node(rid, k.label, "class", provenance=PROVENANCE, kind=kind)
            created += 1
        items = S.seed_items(k)
        parents = {p for _, _, p in items if p}
        current = set()
        for label, definition, parent in items:
            sid = seed_id(kind, label); current.add(sid)
            if sid not in onto.nodes:
                onto.add_node(sid, label, k.node_type, provenance=PROVENANCE, kind=kind)
                created += 1
            n = onto.nodes[sid]
            n.status = "active"; n.method = "top_down"; n.level = 2 if label in parents else 1
            if definition:
                n.definition = definition
        for label, _, parent in items:
            sid = seed_id(kind, label)
            target = seed_id(kind, parent) if parent else rid
            rel = k.root_relation if not parent else ("is_a" if k.node_type == "class" else k.root_relation)
            if target in onto.nodes and not onto.has_edge(sid, rel, target):
                onto.assert_edge(sid, rel, target, layer=SHARED, provenance=PROVENANCE)
        for nid, n in onto.nodes.items():
            if nid.startswith(f"task:{kind}:") and nid not in current:
                n.status = "retired"
    return created


def dimension_of(onto: Ontology, nid: str, kind: str | None) -> str | None:
    """The level-2 seed category a tag falls under within its kind (the stance
    dimension), or the kind's root if none. Exclusivity is scoped to this."""
    if not kind:
        return None
    for anc in onto.closure(nid, "is_a"):
        if anc.startswith(f"task:{kind}:") and onto.nodes[anc].level >= 2:
            return anc
    return root_id(kind)
