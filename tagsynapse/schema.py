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


SCHEMA_FORMAT = 2

DEFAULT_DISCOURSE_RELATIONS = ["supports", "contradicts", "challenges", "elaborates", "answers", "restates",
                               "redirects", "concedes", "accepts", "maintains"]
# relations coded before format 2, mapped onto the current names when read
RELATION_ALIASES = {"disputes": "contradicts", "asks": "challenges"}

# Seeds are [label, definition] or [label, definition, parent-label]. A seed that
# is another seed's parent is a level-2 category (a dimension); the rest are values.
# Stance follows Du Bois (2007) and Mohammad et al. (2016): four dimensions, one
# value per dimension per unit. Absence of a stance is no tag, never "neutral".
STANCE_SEEDS = [
    ["evaluative", "Orientation toward a target: favourable or not."],
    ["supportive", "Favours the target.", "evaluative"],
    ["opposed", "Disfavours the target.", "evaluative"],
    ["neutral (evaluative)", "Explicitly takes neither side toward the target.", "evaluative"],
    ["ambivalent", "Expresses both favour and disfavour toward the target.", "evaluative"],
    ["epistemic", "Commitment to the truth of a proposition."],
    ["accepting", "Treats the proposition as true.", "epistemic"],
    ["skeptical", "Doubts the proposition without rejecting it.", "epistemic"],
    ["rejecting", "Treats the proposition as false.", "epistemic"],
    ["uncertain", "Expresses not knowing whether the proposition holds.", "epistemic"],
    ["anticipatory", "Expectation about future outcomes."],
    ["optimistic", "Expects good outcomes.", "anticipatory"],
    ["pessimistic", "Expects bad outcomes.", "anticipatory"],
    ["neutral (anticipatory)", "Expects no notable change for better or worse.", "anticipatory"],
    ["mixed", "Expects both good and bad outcomes.", "anticipatory"],
    ["deontic", "Orientation toward what ought to be done."],
    ["obligatory", "Holds that it must be done.", "deontic"],
    ["permissible", "Holds that it may be done.", "deontic"],
    ["inadvisable", "Holds that it should not be done.", "deontic"],
    ["prohibited", "Holds that it must not be done.", "deontic"],
]
# Communicative functions (speech acts; ISO 24617-2), node level.
ROLE_SEEDS = [
    ["assertion", "Presents a proposition as holding. A claim."],
    ["question", "Solicits information or action from others."],
    ["explanation", "Accounts for why or how something is so, including defining a term."],
    ["prediction", "Presents an expectation about a future outcome."],
    ["recommendation", "Advocates a course of action."],
    ["testimony", "Reports personal experience or observation."],
    ["social expression", "Performs an interpersonal act: thanks, greeting, acknowledgment, humour."],
]
# Exchange outcomes, on a branch (subtree) or a thread; one per carrier.
OUTCOME_SEEDS = [
    ["persuasion", "A participant changes position in response to another (the ChangeMyView 'delta')."],
    ["partial persuasion", "A participant concedes part of another's position while keeping their own."],
    ["consensus", "Participants converge on a shared position."],
    ["dissensus", "Participants end in explicit, persistent disagreement."],
    ["unresolved", "The exchange stops without convergence or explicit disagreement."],
]


def default_schema() -> Schema:
    """Version 1 of the AI-discourse study schema."""
    s = Schema()
    s.kinds = {
        "topic": KindSpec("Topic", "class", levels=3, attach_levels=[1, 2], exclusive=False, carriers=["unit", "thread"],
                          admission="gated", root_relation="none",
                          help="What is being discussed. Anchors to FAST concepts."),
        "actor": KindSpec("Actor", "individual", levels=1, attach_levels=[1], exclusive=False, carriers=["unit"],
                          admission="open", root_relation="none", definition_required=False,
                          help="Who or what is implicated: a specific person, organisation or system."),
        "stance": KindSpec("Stance", "class", levels=2, attach_levels=[1], exclusive=True, carriers=["unit"],
                           admission="gated", root_relation="is_a", seeds=[list(x) for x in STANCE_SEEDS],
                           help="The position the speaker takes toward something (Du Bois 2007). Four dimensions; "
                                "one value per dimension per unit."),
        "frame": KindSpec("Frame", "class", levels=2, attach_levels=[1, 2], exclusive=False, carriers=["unit", "subtree"],
                          admission="gated", root_relation="is_a",
                          help="In what terms the subject is understood: problem, cause, evaluation, remedy (Entman 1993). Not predefined."),
        "discursive_role": KindSpec("Discursive role", "class", levels=1, attach_levels=[1], exclusive=False, carriers=["unit"],
                                    admission="gated", root_relation="is_a", seeds=[list(x) for x in ROLE_SEEDS],
                                    help="What the unit does in the discourse (Searle 1969; ISO 24617-2). Relations to other "
                                         "units, such as contradicts or accepts, are coded between units in the thread view."),
        "outcome": KindSpec("Outcome", "class", levels=1, attach_levels=[1], exclusive=True, carriers=["subtree", "thread"],
                            admission="gated", root_relation="is_a", definition_required=True, seeds=[list(x) for x in OUTCOME_SEEDS],
                            help="How an exchange ended, on a branch or a thread (Tan et al. 2016; deliberation research). One per carrier."),
        "event": KindSpec("Event", "event", levels=1, attach_levels=[1], exclusive=False, carriers=["unit", "thread"],
                          admission="open", root_relation="instance_of", definition_required=False,
                          help="A datable happening the unit is anchored to."),
    }
    return s


def seed_items(spec) -> list[tuple[str, str | None, str | None]]:
    """Seeds as (label, definition, parent_label); accepts lists, dicts or plain strings."""
    return [(r["label"], r["definition"], r["parent"]) for r in seed_records(spec)]


def seed_records(spec) -> list[dict]:
    """Seeds as dicts: label, definition, parent (label or None), id (or None:
    derived from the label), alt_labels (earlier labels kept after a rename)."""
    out = []
    for x in spec.seeds:
        if isinstance(x, dict):
            out.append({"label": str(x.get("label", "")).strip(), "definition": x.get("definition") or None,
                        "parent": x.get("parent") or None, "id": x.get("id") or None,
                        "alt_labels": list(x.get("alt_labels") or [])})
        elif isinstance(x, (list, tuple)):
            out.append({"label": str(x[0]), "definition": (str(x[1]) if len(x) > 1 and x[1] else None),
                        "parent": (str(x[2]) if len(x) > 2 and x[2] else None), "id": None, "alt_labels": []})
        else:
            out.append({"label": str(x), "definition": None, "parent": None, "id": None, "alt_labels": []})
    return [r for r in out if r["label"]]


def edit_seeds(kind: str, old: list[dict], categories: list[dict], values: list[dict], *, seed_id) -> tuple[list[dict], list[str]]:
    """Build a kind's new seed list from edited tables.

    categories: rows {id?, label, definition}            (level 2, parent None)
    values:     rows {id?, label, definition, category}  (category = a category label as shown when editing,
                                                          or None for a one-level kind)
    Rows keep their id across renames, so identity survives; a renamed seed's
    previous label is added to its alt_labels. Rows absent from the tables are
    dropped from the schema (their nodes are retired, not deleted). Returns
    (records, errors); on errors the caller must not save."""
    errors: list[str] = []
    by_id = {(r["id"] or seed_id(kind, r["label"])): r for r in old}
    cat_rename: dict[str, str] = {}
    out: list[dict] = []

    def carry(row, parent):
        label = str(row.get("label") or "").strip()
        if not label:
            return None
        rid = row.get("id") or None
        prev = by_id.get(rid) if rid else None
        alts = list(prev["alt_labels"]) if prev else []
        if prev and prev["label"] != label and prev["label"] not in alts:
            alts.append(prev["label"])
        defin = row.get("definition")
        defin = None if defin is None or (isinstance(defin, float)) or not str(defin).strip() else str(defin).strip()
        return {"label": label, "definition": defin, "parent": parent, "id": rid or seed_id(kind, label), "alt_labels": alts}

    for row in categories:
        rec = carry(row, None)
        if rec:
            prev = by_id.get(row.get("id")) if row.get("id") else None
            if prev:
                cat_rename[prev["label"]] = rec["label"]
            cat_rename.setdefault(rec["label"], rec["label"])
            out.append(rec)
    cat_labels = {r["label"] for r in out}
    two_level = bool(categories)
    for row in values:
        cat = row.get("category")
        cat = None if cat is None or (isinstance(cat, float)) or not str(cat).strip() else str(cat).strip()
        parent = cat_rename.get(cat, cat) if cat else None
        rec = carry(row, parent)
        if not rec:
            continue
        if two_level and parent is None:
            errors.append(f"'{rec['label']}' has no category; choose one.")
        elif parent is not None and parent not in cat_labels:
            errors.append(f"'{rec['label']}' is in category '{cat}', which was removed; move or delete it.")
        out.append(rec)
    labels = [r["label"].lower() for r in out]
    dups = sorted({l for l in labels if labels.count(l) > 1})
    if dups:
        errors.append("Labels must be unique within a kind: " + ", ".join(dups) + ". Add a qualifier, e.g. 'neutral (evaluative)'.")
    ids = [r["id"] for r in out]
    if len(ids) != len(set(ids)):
        errors.append("Two rows share an identity; a new value cannot reuse a deleted value's exact label in the same save.")
    return out, errors


def migrate(s: Schema, raw: dict) -> Schema:
    """Bring a schema saved before SCHEMA_FORMAT up to date: the canonical
    stance, discursive-role and outcome vocabularies and the discourse
    relations replace the earlier placeholders; researcher-added kinds,
    levels, admission and exclusivity choices are kept."""
    if int(raw.get("schema_format", 1)) >= SCHEMA_FORMAT:
        return s
    d = default_schema()
    for name in ("stance", "discursive_role", "outcome"):
        if name in s.kinds:
            s.kinds[name].seeds = d.kinds[name].seeds
            s.kinds[name].help = d.kinds[name].help
            if s.kinds[name].admission == "closed":
                s.kinds[name].admission = "gated"
        else:
            s.kinds[name] = d.kinds[name]
    s.kinds["stance"].exclusive = True
    if "frame" in s.kinds:
        s.kinds["frame"].help = d.kinds["frame"].help
    s.discourse_relations = list(DEFAULT_DISCOURSE_RELATIONS)
    return s


def schema_path() -> Path:
    return config.TAG_DATA_DIR / "schema.json"


def load_schema(path: Path | None = None) -> Schema:
    p = path or schema_path()
    if p.exists():
        try:
            raw = json.loads(p.read_text())
            return migrate(Schema.from_dict(raw), raw)
        except Exception:
            pass
    return default_schema()


def save_schema(s: Schema, path: Path | None = None) -> Schema:
    errs = s.validate()
    if errs:
        raise ValueError("; ".join(errs))
    p = path or schema_path()
    if p.exists():                                   # keep every earlier version: a save is always reversible
        try:
            prev_v = int(json.loads(p.read_text()).get("version", 0))
        except Exception:
            prev_v = 0
        p.with_name(f"schema.v{prev_v}.json").write_text(p.read_text())
    s.version += 1
    s.updated = datetime.now(timezone.utc).isoformat()
    p.parent.mkdir(parents=True, exist_ok=True)
    d = s.to_dict(); d["schema_format"] = SCHEMA_FORMAT
    p.write_text(json.dumps(d, indent=2))
    return s
