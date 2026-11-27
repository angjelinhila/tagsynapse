# TagSynapse Ontology

**Status:** Normative for `tagsynapse/relations.py`, `ontology.py`, `constraints.py` — every rule stated here is enforced there and tested in `tests/test_ontology_unit.py`. Where this document and the code disagree, the code is wrong or the document must be weakened.
**Last updated:** November 2026
**Amends:** `TAG_MODEL.md` §2–3 (the relation model), §13 (structural constraints), §18 (graph update).

---

## 1. Why a second layer

`TAG_MODEL.md` §2 defines the ontological relations as *broader / narrower / equivalent / associated* — the SKOS vocabulary. SKOS `broader` is a **navigational** relation: it is defined to be useful for browsing and deliberately agnostic about *why* one concept is broader than another. FAST, being SKOS, inherits this: in FAST, *Artificial intelligence—Moral and ethical aspects* is `narrower` than *Artificial intelligence*, which is right for a catalogue and wrong as logic — it is not a subclass, an instance, or a part of AI. It is an aspect.

The classic statement of the problem is Brachman (1983), "What IS-A Is and Isn't": a single hierarchical link gets used for subclass, instance, part, and role, and inheritance breaks the moment they are mixed. The remedy, taken from OWL/RDFS, the Relation Ontology, WordNet and OntoClean, is to keep **two layers over the same nodes**:

| Layer | Relations | Who uses it | Asserted? |
|---|---|---|---|
| **Ontological** | `is_a`, `instance_of`, `part_of`, `member_of`, `aspect_of`, `has_version`, `equivalent`, `associated` | the reasoner, inheritance, the constraint checker, the GNN's edge types | yes — with provenance |
| **Navigational** | `broader`, `narrower`, `related` | the UI, query expansion, the user's mental model | **never** — derived from the ontological layer |
| **Empirical** | `coUsedWith`, `semantic_neighbor` | candidate generation, evidence for proposals | observed — weighted, never crisp |

The user plays with the navigational layer and with *proposals*; their acts become ontological assertions with provenance. They never edit an axiom.

<p align="center"><img src="assets/relations.svg" alt="Ontological vs empirical relation classes" width="88%"></p>

---

## 2. Node types

Every node is exactly one of:

| Type | Test (after OntoClean) | Examples |
|---|---|---|
| **class** | there can be many of these, and "a kind of X" makes sense beneath it | *Artificial intelligence*, *Transformers*, *BERT (architecture)*, *agentic AI* |
| **individual** | one thing; "a kind of X" is nonsense beneath it | *GPT-4*, *all-mpnet-base-v2*, *Sam Altman*, *OpenAI* |
| **event** | one happening, located in time | *OpenAI board crisis*, *GPT-4 release* |

Reddit tags named things more often than library subject headings do, so the class/individual decision will come up constantly. The conventions we adopt, from the ontologies that already settled them:

- **Architectures and product families are classes; named releases and artefacts are individuals** (Software Ontology; Wikidata practice for AI systems). *Transformer* → class. *BERT* has BERT-base, BERT-large, mBERT beneath it → class, `is_a` transformer. *all-mpnet-base-v2* → individual. *GPT-4* → individual, `instance_of` LLM, even though it has versions —
- **Versions are not kinds.** `gpt-4-0613 version_of GPT-4`, never `is_a` or `instance_of` it.
- **Punning** (OWL 2): the same label may name a class and an individual — *BERT (architecture)* and *BERT (2018 model)*. They are two nodes; the qualifier convention (§7) keeps the labels distinct.
- **FAST facets decide type on import** (§5).

---

## 3. Relations and their formal properties

| Relation | Inverse | Transitive | Symmetric | Antisymmetric | Domain → Range | Same type | nav weight | Source |
|---|---|---|---|---|---|---|---|---|
| `is_a` | `has_subclass` | ✓ | | ✓ | class → class | ✓ | 1.0 | `rdfs:subClassOf` |
| `instance_of` | `has_instance` | | | ✓ | individual/event → class | | 1.0 | `rdf:type` |
| `part_of` | `has_part` | ✓ | | ✓ | any → any | ✓ | 0.6 | RO `part_of` |
| `member_of` | `has_member` | | | ✓ | individual → individual | | 0.7 | WordNet member meronymy |
| `aspect_of` | `has_aspect` | | | ✓ | class → class | | 0.8 | FAST subdivisions |
| `has_version` | `version_of` | | | ✓ | individual → individual | | (`version_of` 1.0) | SWO |
| `equivalent` | self | ✓ | ✓ | | any → any | ✓ | — | `owl:equivalentClass` / `sameAs` |
| `associated` | self | | ✓ | | any → any | | — | `skos:related` |
| `broader_unclassified` | `narrower_unclassified` | ✓ | | ✓ | class → class | ✓ | 0.9 | FAST `broader` pending typing (§5); carries **no** inheritance |

*nav weight* is the relation's contribution when derived into navigational `broader` (§6). Part–whole is deliberately weaker than subclass: a post about attention heads is weaker evidence of being about transformers than a post about LLMs is of being about transformers.

### Composition

Chains of two relations yield a third only where sanctioned (`relations.COMPOSITION`). Everything else does **not** compose:

| x R₁ y, y R₂ z | ⇒ x R₃ z | Example |
|---|---|---|
| is_a ∘ is_a | is_a | LLM is_a transformer is_a NN ⇒ LLM is_a NN |
| instance_of ∘ is_a | instance_of | GPT-4 instance_of LLM is_a NN ⇒ GPT-4 instance_of NN |
| part_of ∘ part_of | part_of | |
| is_a ∘ part_of | part_of | sparse attention head is_a attention head part_of transformer ⇒ part_of transformer |
| version_of ∘ instance_of | instance_of | gpt-4-0613 is an LLM |
| equivalent ∘ R, R ∘ equivalent | R | ML ≡ machine learning is_a AI ⇒ ML is_a AI |
| **part_of ∘ is_a** | **nothing** | a part of a transformer is **not** a kind of neural network |
| **instance_of ∘ instance_of** | **nothing** | an instance has no instances |

---

## 4. Constraints (the checker Q)

An assertion is refused if any rule fails. Codes are what `constraints.check_edge` returns.

| Code | Rule |
|---|---|
| `nodes_exist` | both endpoints are nodes |
| `domain`, `range` | subject/object types allowed by the relation (table above) |
| `same_type` | `is_a`, `part_of`, `equivalent` require matching node types |
| `individuals_leaves` | an individual or event has no subclasses and no instances; nothing is `instance_of` an individual |
| `irreflexive` | no x R x for antisymmetric relations |
| `antisymmetric` | y R x already holds |
| `acyclic` | the derived navigational hierarchy never cycles, **across relation types**: `x is_a y` plus `y part_of x` is refused even though neither relation alone sees the cycle |
| `facet_consistent` | `is_a` never crosses FAST facets |
| `equivalent_vs_hier` | x ≡ y together with x is_a / part_of / instance_of / aspect_of y is inconsistent |
| `part_is_not_kind` | `part_of` and `is_a` on the same pair is the Brachman confusion |
| `navigational_never_asserted` | `broader` / `narrower` / `related` are derived, never stored |

Empirical relations skip everything but `nodes_exist`: they are observations, not claims.

**Retyping a node** (class ↔ individual) re-validates every edge it participates in against the new type and is refused if anything would break. It is curator-only (§8): it cascades through every inheritance chain.

---

## 5. Inheritance and reachability

1. **Class-level properties inherit along `is_a` only**, and from a class to its instances along `instance_of` (one step), and through `equivalent`. `inherits(GPT-4)` = {LLM, transformer, NN, AI}; `inherits(gpt-4-0613)` is the same, via `version_of`. Nothing inherits along `part_of`: an attention head is not a neural network.
2. **Instances are hierarchically reachable from every class above them.** `reachable(neural networks)` returns transformers and LLMs (subclasses), GPT-4 and mpnet (instances), gpt-4-0613 (version). Nothing is reachable *through* an individual except its versions.
3. **No downward inheritance.** A document about AI is not about agentic AI. This is a rule the learned components must be prevented from violating, not just the symbolic ones.
4. **Document relevance expands upward with decay** through the navigational layer (§6): a unit tagged *agentic AI* is retrievable via *intelligent agents* at weight 1.0, via *AI* at 1.0 × 0.8, via *transformer* from a unit tagged *attention head* at 0.6.

### FAST import

FAST facets map to node types: Topical, Form/Genre → class; Personal, Corporate, Geographic, Title → individual; Event, Meeting → event; Chronological is a property, not a node. FAST `broader` triples are typed by rule where a rule applies (`tagsynapse/fast_import.py`) and enter as `broader_unclassified` otherwise — navigable at weight 0.9, carrying no inheritance, queued for human classification. Rules, first match wins: a subdivision *X--Y* is `aspect_of` *X* (and `associated` with *Y* if FAST also points there); a parenthetical qualifier *X (Y)* → *Y* is `associated`; head-noun inclusion (*Recurrent neural networks* → *Neural networks*) is `is_a`. FAST `related` is `associated`. Nothing already working stops working; precision is added where it can be justified.

---

## 6. The navigational layer, derived

`broader(x) = ⋃ { y : x R y, R ∈ {is_a, instance_of, part_of, member_of, aspect_of, version_of} }`, each contribution weighted by the relation's nav weight and decayed by 0.8 per hop. This is what the UI shows as the hierarchy, what `relation_bucket` collapses legacy edge files into, and what retrieval expands through. It is computed, never stored, so the ontological layer can be refined (an unclassified `broader` becomes a typed `part_of`) without the user seeing anything move.

---

## 7. Identity, labels, and polysemy

Identity lives in the **node id**, never in a string. Labels are freely changeable: a preferred label and any number of alternates, per node. Everything a user types is kept as an alternate label on the node it resolves to, so nothing is lost when a variant is collapsed.

Polysemy is resolved the way FAST does it: parenthetical **qualifiers**. *alignment (AI safety)* and *alignment (RLHF)* are two nodes; the bare label *alignment* survives as an alternate on the dominant sense, or as a `has_aspect`-parent of both if the senses are related. Detection of polysemy is a usage phenomenon (bimodal document contexts, divergent co-tags, divergence from a FAST anchor) and is specified with the identity module, not here.

---

## 8. Three strata, three permissions

| Stratum | Contents | Who changes it |
|---|---|---|
| **Axioms** | relation definitions and properties, node-type system, inheritance and constraint rules | code change, with tests |
| **Assertions** | typed edges and node types, each with `provenance` ∈ {fast, system, user:*id*, curator} and a confidence | users propose into their **overlay**; the **shared** graph changes by promotion (≥ *k* independent users, a curator, or a high-confidence system proposal that passes Q); node retyping is curator-only |
| **Labels** | preferred and alternate labels | anyone; changing a label never changes the graph |

The overlay/shared split is what lets users disagree with the system — or with FAST — without editing the ontology: a user's placement is effective for them at once, becomes evidence for everyone, and moves into the shared graph only when enough independent people agree. FAST's own assertions enter the shared layer with `provenance=fast`; accumulated dissent in overlays is a signal for a curator, not an edit.

**Upward integration** — a user tag `is_a`-broader than a FAST concept — is permitted (FAST is not a fundamental ontology; its only genuinely fundamental partition is the facet, hence `facet_consistent`), but it is the heaviest assertion in the system: curator-confirmed only, never promoted automatically.

---

## 9. Setting-invariant vs. task-relative

The method has two parts, and it matters for the presentation (and the paper) which claims belong to which.

**Setting-invariant.** These hold for any corpus and any coding task; they are the contribution of the method itself:

- the relation vocabulary and its formal properties (§3), the composition rules, and the checker `Q` (§4);
- identity in node ids rather than strings; labels free, alternates preserved (§7);
- the import of a SKOS vocabulary into typed relations by rule, with the untyped remainder kept navigable (§5);
- the three strata and the overlay → shared promotion by independent agreement (§8);
- proposals from evidence (semantic neighbours, usage, learned relation scores) that a user accepts or overrules, and the logging of both as training signal.

**Task-relative.** These are supplied by the researcher for a particular study and are expected to differ between studies:

- the *kinds* of tag a coding task needs (`tagsynapse/task_ontology.py`): here Topic, Actor, Stance, Frame, Discursive role, Event, chosen for qualitative coding of threaded AI discourse;
- the seeds under each kind (the discursive roles ship seeded; stances and frames are the researcher's);
- the tagging pathways (which conjunctions of kinds answer the study's questions) and the topics of interest.

The two meet at one point: a task-relative kind is just a root **class** in the user layer, so its tags obey the same invariant relations, inheritance and checks as everything else. Swapping the task means swapping `KINDS`, not the method.

---

## 10. Worked examples

| Tag | Type | Assertions | Reasoning |
|---|---|---|---|
| *agentic AI* | class | `is_a` intelligent agents (proposed; head noun *AI* also suggests `is_a` AI) · `associated` intelligent agents (guaranteed, weight 0.6) | many agentic systems, kinds beneath it → class |
| *transformer* | class | `is_a` neural networks | an architecture |
| *BERT (architecture)* | class | `is_a` transformer | BERT-base, mBERT… are kinds of BERT |
| *BERT (2018 model)* | individual | `instance_of` BERT (architecture) | the specific release; punned |
| *all-mpnet-base-v2* | individual | `instance_of` sentence-embedding models | one artefact, no kinds beneath |
| *GPT-4* | individual | `instance_of` LLM · `has_version` gpt-4-0613 | Wikidata convention; versions are not kinds |
| *attention head* | class | `part_of` transformer | mereology; inherits nothing from transformer |
| *Sam Altman* | individual | `member_of` OpenAI | WordNet member meronymy |
| *AI ethics* | class | `aspect_of` AI | FAST's "—Moral and ethical aspects" |
| *ML* / *machine learning* | class | `equivalent` | identity, not hierarchy |

---

## 11. Sources

- Brachman, R. J. (1983). What IS-A is and isn't: An analysis of taxonomic links in semantic networks. *IEEE Computer*, 16(10).
- W3C (2012). OWL 2 Web Ontology Language Primer — `rdfs:subClassOf`, `rdf:type`, `owl:equivalentClass`, punning.
- Smith, B., et al. (2005). Relations in biomedical ontologies. *Genome Biology*, 6(5) — the Relation Ontology: `part_of`, `is_a`, their formal properties and composition.
- Arp, R., Smith, B., & Spear, A. D. (2015). *Building Ontologies with Basic Formal Ontology*. MIT Press — continuant/occurrent; parts vs kinds.
- Miller, G. A. (1995). WordNet: A lexical database for English. *CACM*, 38(11) — hypernymy, and part/member/substance meronymy.
- Guarino, N., & Welty, C. (2009). An overview of OntoClean. In *Handbook on Ontologies* — rigidity, identity, unity as tests for `is_a` and class vs instance.
- Malone, J., et al. (2014). The Software Ontology (SWO). *J. Biomed. Semantics*, 5(25) — software product vs version.
- W3C (2009). SKOS Simple Knowledge Organization System Reference — `broader` as a navigational relation; qualifiers via `skos:prefLabel` conventions.
- OCLC. FAST (Faceted Application of Subject Terminology) — facets; parenthetical qualifiers for homographs.
