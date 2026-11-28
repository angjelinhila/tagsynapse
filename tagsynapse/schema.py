"""The task schema: the researcher's controls (docs/TASK_SCHEMA.md).

A schema is a small JSON document, versioned, kept in TAG_DATA_DIR/schema.json.
It declares the kinds of tag a study uses and, per kind, the hyperparameters
that shape the vocabulary: levels, exclusivity, carriers, admission policy,
automation policy. Everything here is data; the meta-ontology (relations,
checker) is code.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path

from . import config

ADMISSION = ("closed", "open", "gated")
AUTOMATION = ("none", "propose", "bulk")
CARRIERS = ("unit", "span", "subtree", "thread", "pair")
NODE_TYPES = ("class", "individual", "event")
ROOT_RELATIONS = ("is_a", "instance_of", "none")
DEFAULT_DISCOURSE_RELATIONS = ["disputes", "supports", "elaborates", "asks", "restates", "concedes"]


@dataclass
class KindSpec:
    label: str
    node_type: str = "class"
    levels: int = 3
    attach_levels: list[int] = field(default_factory=lambda: [1])
    exclusive: bool = False
    carriers: list[str] = field(default_factory=lambda: ["unit"])
    admission: str = "gated"
    root_relation: str = "is_a"
    width_warn: int = 12
    definition_required: bool = True
    automation: str = "propose"
    seeds: list[str] = field(default_factory=list)
    help: str = ""

    def validate(self, name: str) -> list[str]:
        errs = []
        if self.node_type not in NODE_TYPES: errs.append(f"{name}: node_type {self.node_type!r}")
        if not 1 <= self.levels <= 5: errs.append(f"{name}: levels must be 1..5")
        if not self.attach_levels or any(l < 1 or l > self.levels for l in self.attach_levels):
            errs.append(f"{name}: attach_levels must be within 1..levels")
        if self.admission not in ADMISSION: errs.append(f"{name}: admission {self.admission!r}")
        if self.automation not in AUTOMATION: errs.append(f"{name}: automation {self.automation!r}")
        if self.root_relation not in ROOT_RELATIONS: errs.append(f"{name}: root_relation {self.root_relation!r}")
        if any(c not in CARRIERS for c in self.carriers): errs.append(f"{name}: carriers {self.carriers}")
        if self.node_type != "class" and self.root_relation == "is_a":
            errs.append(f"{name}: an individual or event cannot be is_a a root; use instance_of or none")
        return errs


@dataclass
class Schema:
    version: int = 1
    updated: str = ""
    promote_k: int = 2
    saturation_window: int = 100
    agency_mode_default: str = "Guided"
    kinds: dict[str, KindSpec] = field(default_factory=dict)
    relations: list[str] = field(default_factory=lambda: ["is_a", "instance_of", "part_of", "member_of", "aspect_of",
                                                          "has_version", "equivalent", "associated"])
    discourse_relations: list[str] = field(default_factory=lambda: list(DEFAULT_DISCOURSE_RELATIONS))

    def validate(self) -> list[str]:
        errs = []
        if self.promote_k < 1: errs.append("promote_k must be >= 1")
        for name, k in self.kinds.items():
            errs += k.validate(name)
        return errs

    def to_dict(self) -> dict:
        d = asdict(self); d["kinds"] = {n: asdict(k) for n, k in self.kinds.items()}; return d

    @classmethod
    def from_dict(cls, d: dict) -> "Schema":
        kinds = {n: KindSpec(**{k: v for k, v in spec.items() if k in KindSpec.__dataclass_fields__})
                 for n, spec in d.get("kinds", {}).items()}
        return cls(version=int(d.get("version", 1)), updated=d.get("updated", ""), promote_k=int(d.get("promote_k", 2)),
                   saturation_window=int(d.get("saturation_window", 100)),
                   agency_mode_default=d.get("agency_mode_default", "Guided"), kinds=kinds,
                   relations=list(d.get("relations", cls().relations)),
                   discourse_relations=list(d.get("discourse_relations", DEFAULT_DISCOURSE_RELATIONS)))


def default_schema() -> Schema:
    """The six kinds of the AI-discourse study, as the shipped default."""
    s = Schema()
    s.kinds = {
        "topic": KindSpec("Topic", "class", levels=3, attach_levels=[1, 2], exclusive=False, carriers=["unit", "thread"],
                          admission="gated", root_relation="none", automation="bulk",
                          help="What the unit is about. Anchors to FAST concepts."),
        "actor": KindSpec("Actor", "individual", levels=1, attach_levels=[1], exclusive=False, carriers=["unit"],
                          admission="open", root_relation="none", automation="bulk", definition_required=False,
                          help="A specific person, organisation or system that is implicated."),
        "stance": KindSpec("Stance", "class", levels=2, attach_levels=[1], exclusive=True, carriers=["unit"],
                           admission="gated", root_relation="is_a", automation="propose",
                           help="How the speaker leans toward the topic. One per unit."),
        "frame": KindSpec("Frame", "class", levels=2, attach_levels=[1, 2], exclusive=False, carriers=["unit", "subtree"],
                          admission="gated", root_relation="is_a", automation="none",
                          help="The lens the unit uses. Coded by hand."),
        "discursive_role": KindSpec("Discursive role", "class", levels=1, attach_levels=[1], exclusive=False, carriers=["unit"],
                                    admission="closed", root_relation="is_a", automation="propose",
                                    seeds=["claim", "anecdote", "evidence-citing", "question", "joke or irony", "meta-comment"],
                                    help="What kind of move the unit makes. Relational roles (counter-claim) are discourse relations, not tags."),
        "event": KindSpec("Event", "event", levels=1, attach_levels=[1], exclusive=False, carriers=["unit", "thread"],
                          admission="open", root_relation="instance_of", automation="propose", definition_required=False,
                          help="A datable happening the unit is anchored to."),
    }
    return s


def schema_path() -> Path:
    return config.TAG_DATA_DIR / "schema.json"


def load_schema(path: Path | None = None) -> Schema:
    p = path or schema_path()
    if p.exists():
        try:
            return Schema.from_dict(json.loads(p.read_text()))
        except Exception:
            pass
    return default_schema()


def save_schema(s: Schema, path: Path | None = None) -> Schema:
    errs = s.validate()
    if errs:
        raise ValueError("; ".join(errs))
    p = path or schema_path()
    s.version += 1
    s.updated = datetime.now(timezone.utc).isoformat()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(s.to_dict(), indent=2))
    return s
