import pandas as pd

from tagsynapse.fast_import import classify_broader, derive_aspects, import_fast


def test_subdivision_rules():
    assert classify_broader("Ability--Testing", "Ability")[0] == "aspect_of"
    assert classify_broader("Ability--Testing--Computer programs", "Ability--Testing")[0] == "aspect_of"
    assert classify_broader("Ability--Testing--Computer programs", "Ability") == ("aspect_of", 0.8, "subdivision_of")
    assert classify_broader("Ability--Testing", "Testing")[0] == "associated"


def test_head_noun_rule_and_fallback():
    assert classify_broader("Recurrent neural networks", "Neural networks")[0] == "is_a"
    assert classify_broader("Neural networks (Computer science)", "Computer science")[0] == "associated"
    assert classify_broader("Networks (Computer science)", "Computer networks") == ("broader_unclassified", 0.5, "none")
    assert classify_broader("Robots", "Machinery")[0] == "broader_unclassified"


def test_inverted_heading_and_shared_head():
    assert classify_broader("Names, Geographical", "Names") == ("is_a", 0.85, "head_noun")
    assert classify_broader("Devotional literature, French", "French literature") == ("is_a", 0.7, "shared_head")
    assert classify_broader("Sheaf catalogs", "Library catalogs") == ("is_a", 0.7, "shared_head")
    assert classify_broader("Hot dogs", "Dogs")[0] == "is_a"          # FAST would never assert this; the rule trusts FAST's broader
    assert classify_broader("Retromaxillary space", "Head")[0] == "broader_unclassified"


def test_derive_aspects_prefers_longest_existing_prefix():
    labels = {"1": "Ability", "2": "Ability--Testing", "3": "Ability--Testing--Computer programs", "4": "Zebras--Food"}
    got = {(s, d): (c, r) for s, d, c, r in derive_aspects(labels)}
    assert got[("2", "1")] == (0.9, "label_subdivision")
    assert got[("3", "2")] == (0.9, "label_subdivision")
    assert ("4", "1") not in got and not any(s == "4" for s, _ in got)   # no base present
    labels.pop("2")
    got = {(s, d): (c, r) for s, d, c, r in derive_aspects(labels)}
    assert got[("3", "1")] == (0.75, "label_prefix")


def test_import_types_edges_and_reports():
    vocab = pd.DataFrame({
        "tag_id": ["a", "b", "c", "d", "e"],
        "tag_label": ["Neural networks", "Recurrent neural networks", "Ability", "Ability--Testing", "Testing"],
        "alt_labels": ["NNs|Neural nets", None, None, None, None],
        "facet": ["fast_topical"] * 5, "categories": [None] * 5,
    })
    edges = pd.DataFrame([
        ("b", "a", "broader"), ("d", "c", "broader"), ("d", "e", "broader"), ("a", "e", "related"),
        ("a", "b", "broader"),      # would cycle against b is_a a -> rejected
        ("zz", "a", "broader"),     # unknown node
    ], columns=["src_tag_id", "dst_tag_id", "relation"])
    onto, rep = import_fast(vocab, edges)
    assert rep.nodes == 5 and rep.edges_in == 6
    assert rep.typed == {"is_a": 1, "aspect_of": 1, "associated": 2}   # label-derived aspect_of d->c already asserted by rule; not double-counted
    assert len(rep.queue) == 0
    # "Neural networks" broader "Recurrent neural networks" shares a head -> is_a 0.7, which the
    # checker refuses because b is_a a already holds (antisymmetric)
    assert rep.rejected["nodes_exist"] == 1 and rep.rejected["antisymmetric"] == 1
    assert onto.nodes["a"].alt_labels == {"NNs", "Neural nets"}
    assert set(onto.closure("b", "is_a")) == {"a"}
    assert onto.broader_nav("d")["c"] == 0.8     # aspect_of weight
