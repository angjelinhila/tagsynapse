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
                    "seeds": list(k.seeds), "help": k.help, "spec": k} for name, k in schema.kinds.items()}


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
    """Idempotently add the root classes and seeds to the shared layer. Returns
    how many nodes were created."""
    created = 0
    for kind, k in KINDS.items():
        if not k["root"]:
            continue
        rid = root_id(kind)
        if rid not in onto.nodes:
            onto.add_node(rid, k["label"], "class", provenance=PROVENANCE, kind=kind)
            created += 1
        for seed in k.get("seeds", []):
            sid = seed_id(kind, seed)
            if sid not in onto.nodes:
                onto.add_node(sid, seed, "class", provenance=PROVENANCE, kind=kind)
                created += 1
            if not onto.has_edge(sid, "is_a", rid):
                onto.assert_edge(sid, "is_a", rid, layer=SHARED, provenance=PROVENANCE)
    return created
