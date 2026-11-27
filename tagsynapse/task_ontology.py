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

KINDS: dict[str, dict] = {
    "topic": {"label": "Topic", "node_type": "class", "root": False,
              "help": "What the unit is about. Anchors to FAST concepts (agentic AI is a kind of Intelligent agents)."},
    "actor": {"label": "Actor", "node_type": "individual", "root": False,
              "help": "A specific person, organisation or system that is implicated (OpenAI, GPT-4, Geoffrey Hinton)."},
    "stance": {"label": "Stance", "node_type": "class", "root": True, "seeds": [],
               "help": "How the speaker leans toward the topic (optimistic, skeptical, hype-critical…). Yours to define."},
    "frame": {"label": "Frame", "node_type": "class", "root": True, "seeds": [],
              "help": "The lens the unit uses (existential risk, labour displacement, capability, regulation…). Yours to define."},
    "discursive_role": {"label": "Discursive role", "node_type": "class", "root": True,
                        "seeds": ["claim", "counter-claim", "question", "anecdote", "evidence-citing",
                                  "clarification", "joke or irony", "meta-comment"],
                        "help": "What kind of move the unit makes in the thread. Reply structure matters here: a counter-claim answers a claim."},
    "event": {"label": "Event", "node_type": "event", "root": True, "seeds": [],
              "help": "A datable happening the unit is anchored to (GPT-4 release, OpenAI board crisis)."},
}


def root_id(kind: str) -> str:
    return f"task:{kind}"


def seed_id(kind: str, label: str) -> str:
    import re
    return f"task:{kind}:" + re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def node_type_for_kind(kind: str | None) -> str:
    return KINDS.get(kind or "", {}).get("node_type", "class")


def relation_for_kind(kind: str | None) -> tuple[str, str] | None:
    """The structural edge a tag of this kind gets automatically, if any."""
    k = KINDS.get(kind or "")
    if not k or not k["root"]:
        return None
    return ("instance_of" if kind == "event" else "is_a", root_id(kind))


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
