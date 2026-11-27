"""Import the FAST subset into the typed ontology (docs/ONTOLOGY.md §5).

FAST is SKOS: one `broader` relation that conflates subclass, aspect, and
whatever else a cataloguer meant. Here each FAST broader triple is typed by
rule where a rule applies and kept as `broader_unclassified` otherwise - still
navigable, carrying no inheritance - so nothing stops working while precision
is added where it can be justified. Every edge goes through the checker.

Typing rules for `src broader dst`, in order (first match wins):

  aspect_of      src is a FAST subdivision of dst: "Ability--Testing" broader "Ability".
                 Also fires when dst is a shorter prefix of the subdivision chain.
  associated     src is a subdivision "X--Y" and dst is the subdivision topic Y itself
                 ("Ability--Testing" broader "Testing"): about Y, not a kind of Y.
  associated     dst is src's parenthetical qualifier
                 ("Neural networks (Computer science)" broader "Computer science").
  is_a           head-noun inclusion, qualifiers stripped and inverted headings
                 ("Names, Geographical" = "Geographical names") un-inverted: dst's
                 label is the tail of src's ("Recurrent neural networks" broader
                 "Neural networks"). Confidence 0.85.
  is_a           shared head noun, different modifier ("Sheaf catalogs" broader
                 "Library catalogs"): FAST already asserts broader, and a common
                 head makes a kind the likely reading. Confidence 0.7.
  unclassified   anything else -> the human / classifier queue.

FAST `related` becomes `associated`.

Label-derived aspect_of: FAST's edge file rarely points a subdivision at its
own base ("Ability--Testing" has no broader edge to "Ability"), but the label
says it. For every subdivision heading whose base - or a shorter prefix of its
chain - exists as a node, an aspect_of edge is asserted with provenance
"fast:label".
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

import pandas as pd

from .ontology import Ontology, SHARED
from .relations import NodeType, FAST_FACET_TYPE

_WORD = re.compile(r"[a-z0-9]+")
_QUALIFIER = re.compile(r"\s*\(([^)]*)\)\s*$")
_INVERTED = re.compile(r"^([^,]+),\s*([A-Za-z][A-Za-z -]*)$")   # "Names, Geographical" -> "Geographical Names"


def _uninvert(label: str) -> str:
    m = _INVERTED.match(label)
    return f"{m.group(2)} {m.group(1)}" if m else label


def _tokens(label: str) -> list[str]:
    toks = _WORD.findall(str(label).lower())
    # crude singularisation of the head noun so "networks" matches "network"
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in toks]


def _facet_type(facet) -> NodeType:
    f = str(facet or "").replace("fast_", "").replace("_", "/").lower()
    for k, v in FAST_FACET_TYPE.items():
        if k.lower().replace("/", "") == f.replace("/", ""):
            return v
    return NodeType.CLASS


def classify_broader(src_label: str, dst_label: str) -> tuple[str, float, str]:
    """-> (relation, confidence, rule). Pure function of the two labels."""
    s, d = str(src_label).strip(), str(dst_label).strip()
    if "--" in s:
        parts = [p.strip() for p in s.split("--")]
        chain = ["--".join(parts[:k]) for k in range(1, len(parts))]
        if d in chain:
            return "aspect_of", 0.95 if d == chain[-1] else 0.8, "subdivision_of"
        if d.lower() == parts[-1].lower():
            return "associated", 0.9, "subdivision_topic"
    q = _QUALIFIER.search(s)
    if q and q.group(1).strip().lower() == d.lower():
        return "associated", 0.8, "qualifier_topic"
    st = _tokens(_uninvert(_QUALIFIER.sub("", s)))
    dt = _tokens(_uninvert(_QUALIFIER.sub("", d)))
    if dt and len(st) > len(dt) and st[-len(dt):] == dt:
        return "is_a", 0.85, "head_noun"
    if st and dt and st[-1] == dt[-1] and len(st) > 1 and len(dt) > 1:
        return "is_a", 0.7, "shared_head"
    return "broader_unclassified", 0.5, "none"


def derive_aspects(labels: dict[str, str]) -> list[tuple[str, str, float, str]]:
    """(src_id, dst_id, confidence, rule) for every subdivision heading whose
    base or a shorter prefix exists. Immediate base 0.9, shorter prefix 0.75."""
    by_label = {l: i for i, l in labels.items()}
    out = []
    for sid, label in labels.items():
        if "--" not in label:
            continue
        parts = [p.strip() for p in label.split("--")]
        for k in range(len(parts) - 1, 0, -1):          # longest prefix first
            base = "--".join(parts[:k])
            if base in by_label and by_label[base] != sid:
                conf = 0.9 if k == len(parts) - 1 else 0.75
                out.append((sid, by_label[base], conf, "label_subdivision" if conf == 0.9 else "label_prefix"))
                break
    return out


@dataclass
class ImportReport:
    nodes: int = 0
    edges_in: int = 0
    typed: Counter = field(default_factory=Counter)
    rules: Counter = field(default_factory=Counter)
    rejected: Counter = field(default_factory=Counter)
    rejected_examples: list = field(default_factory=list)
    queue: list = field(default_factory=list)      # unclassified (src_id, dst_id, src_label, dst_label)

    def summary(self) -> str:
        lines = [f"nodes: {self.nodes:,}   edges in: {self.edges_in:,}",
                 "typed:    " + ", ".join(f"{k}={v:,}" for k, v in self.typed.most_common()),
                 "by rule:  " + ", ".join(f"{k}={v:,}" for k, v in self.rules.most_common()),
                 "rejected: " + (", ".join(f"{k}={v:,}" for k, v in self.rejected.most_common()) or "none")]
        for ex in self.rejected_examples[:8]:
            lines.append(f"   e.g. {ex}")
        return "\n".join(lines)


def import_fast(vocab: pd.DataFrame, edges: pd.DataFrame, *, label_col="tag_label", id_col="tag_id",
                derive_label_aspects: bool = True) -> tuple[Ontology, ImportReport]:
    onto = Ontology()
    rep = ImportReport()
    labels: dict[str, str] = {}
    for r in vocab.itertuples(index=False):
        rid, label = str(getattr(r, id_col)), str(getattr(r, label_col))
        alts = [a.strip() for a in str(getattr(r, "alt_labels", "") or "").split("|") if a.strip() and a.strip() != "nan"]
        onto.add_node(rid, label, _facet_type(getattr(r, "facet", None)), facet=str(getattr(r, "facet", "") or "") or None,
                      alt_labels=alts, provenance="fast")
        labels[rid] = label
    rep.nodes = len(onto.nodes)

    for r in edges.itertuples(index=False):
        rep.edges_in += 1
        s, d, rel = str(r.src_tag_id), str(r.dst_tag_id), str(r.relation).lower()
        if s not in labels or d not in labels:
            rep.rejected["nodes_exist"] += 1
            continue
        if rel == "broader":
            typed, conf, rule = classify_broader(labels[s], labels[d])
        elif rel == "related":
            typed, conf, rule = "associated", 0.9, "fast_related"
        else:
            rep.rejected[f"unknown_relation:{rel}"] += 1
            continue
        dec = onto.assert_edge(s, typed, d, layer=SHARED, provenance="fast", confidence=conf)
        if dec:
            rep.typed[typed] += 1
            rep.rules[rule] += 1
            if typed == "broader_unclassified":
                rep.queue.append((s, d, labels[s], labels[d]))
        else:
            code = dec.violations[0][0]
            rep.rejected[code] += 1
            if len(rep.rejected_examples) < 20:
                rep.rejected_examples.append(f"{labels[s]!r} {typed} {labels[d]!r}: {dec.violations[0]}")

    if derive_label_aspects:
        for s, d, conf, rule in derive_aspects(labels):
            if onto.has_edge(s, "aspect_of", d):
                continue
            dec = onto.assert_edge(s, "aspect_of", d, layer=SHARED, provenance="fast:label", confidence=conf)
            if dec:
                rep.typed["aspect_of"] += 1
                rep.rules[rule] += 1
            else:
                rep.rejected[dec.violations[0][0]] += 1
                if len(rep.rejected_examples) < 20:
                    rep.rejected_examples.append(f"{labels[s]!r} aspect_of {labels[d]!r}: {dec.violations[0]}")
    return onto, rep
