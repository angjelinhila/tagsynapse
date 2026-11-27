import pandas as pd

from tagsynapse.fast_import import classify_broader, import_fast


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
    assert rep.typed == {"is_a": 1, "aspect_of": 1, "associated": 2}
    assert rep.rejected["nodes_exist"] == 1 and rep.rejected["acyclic"] == 1   # a broader_unclassified b vs b is_a a
    assert onto.nodes["a"].alt_labels == {"NNs", "Neural nets"}
    assert set(onto.closure("b", "is_a")) == {"a"}
    assert onto.broader_nav("d")["c"] == 0.8     # aspect_of weight
