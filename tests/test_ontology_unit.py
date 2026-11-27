"""Every formal property docs/ONTOLOGY.md claims, exercised."""
import pytest

from tagsynapse import relations as R
from tagsynapse.ontology import Ontology, SHARED, overlay
from tagsynapse.relations import NodeType


@pytest.fixture
def ai():
    o = Ontology()
    C, I, E = NodeType.CLASS, NodeType.INDIVIDUAL, NodeType.EVENT
    for nid, label, t in [
        ("ai", "Artificial intelligence", C), ("nn", "Neural networks", C), ("transformer", "Transformers", C),
        ("llm", "Large language models", C), ("agents", "Intelligent agents", C), ("agentic", "agentic AI", C),
        ("attn", "attention head", C), ("ethics", "AI ethics", C), ("ml", "Machine learning", C), ("ml2", "ML", C),
        ("gpt4", "GPT-4", I), ("gpt4_0613", "gpt-4-0613", I), ("mpnet", "all-mpnet-base-v2", I),
        ("altman", "Sam Altman", I), ("openai", "OpenAI", I), ("board", "OpenAI board crisis", E),
    ]:
        o.add_node(nid, label, t)
    for s, r, d in [
        ("nn", "is_a", "ai"), ("transformer", "is_a", "nn"), ("llm", "is_a", "transformer"),
        ("agents", "is_a", "ai"), ("agentic", "is_a", "agents"),
        ("attn", "part_of", "transformer"), ("ethics", "aspect_of", "ai"),
        ("gpt4", "instance_of", "llm"), ("gpt4", "has_version", "gpt4_0613"), ("mpnet", "instance_of", "transformer"),
        ("altman", "member_of", "openai"), ("ml2", "equivalent", "ml"), ("ml", "is_a", "ai"),
    ]:
        assert o.assert_edge(s, r, d), (s, r, d)
    return o


def test_is_a_is_transitive(ai):
    assert set(ai.closure("llm", "is_a")) == {"transformer", "nn", "ai"}
    assert ai.closure("llm", "is_a")["ai"] == 3


def test_instance_of_composes_with_is_a_but_not_with_itself(ai):
    assert set(ai.closure("gpt4", "instance_of")) == {"llm", "transformer", "nn", "ai"}
    assert not ai.assert_edge("gpt4_0613", "instance_of", "gpt4")


def test_part_of_does_not_become_is_a(ai):
    assert set(ai.closure("attn", "part_of")) == {"transformer"}
    assert ai.closure("attn", "is_a") == {}


def test_is_a_then_part_of_composes(ai):
    ai.add_node("sub_attn", "sparse attention head", NodeType.CLASS)
    assert ai.assert_edge("sub_attn", "is_a", "attn")
    assert set(ai.closure("sub_attn", "part_of")) == {"transformer"}


def test_inheritance_down_to_instances_and_versions(ai):
    assert ai.inherits("gpt4") == {"llm", "transformer", "nn", "ai"}
    assert ai.inherits("gpt4_0613") == {"llm", "transformer", "nn", "ai"}
    assert ai.inherits("agentic") == {"agents", "ai"}
    assert "transformer" not in ai.inherits("attn")


def test_equivalents_share_ancestry(ai):
    assert set(ai.closure("ml2", "is_a")) == {"ai"}
    assert ai.inherits("ml2") == {"ai"}


def test_reachability_from_a_class(ai):
    r = ai.reachable("nn")
    assert r["transformer"] == "subclass" and r["llm"] == "subclass"
    assert r["gpt4"] == "instance" and r["mpnet"] == "instance"
    assert r["gpt4_0613"] == "version"
    assert "attn" not in r
    assert "agentic" not in r


def test_navigational_broader_is_derived_and_weighted(ai):
    nav = ai.broader_nav("attn")
    assert nav["transformer"] == pytest.approx(0.6)
    assert nav["nn"] == pytest.approx(0.6 * 1.0 * 0.8)
    nav_e = ai.broader_nav("ethics")
    assert nav_e["ai"] == pytest.approx(0.8)
    assert not ai.assert_edge("attn", "broader", "transformer")


def test_individuals_are_leaves(ai):
    assert ("individuals_leaves", "is_a") in ai.assert_edge("gpt4", "is_a", "llm").violations
    ai.add_node("thing", "thing", NodeType.CLASS)
    assert not ai.assert_edge("thing", "is_a", "gpt4")


def test_domain_range_and_same_type(ai):
    assert ("domain", "member_of", "class") in ai.assert_edge("llm", "member_of", "openai").violations
    assert ("range", "instance_of", "individual") in ai.assert_edge("altman", "instance_of", "openai").violations
    assert not ai.assert_edge("gpt4", "part_of", "transformer")


def test_acyclic_and_antisymmetric(ai):
    assert ("acyclic", "is_a", "llm", "ai") in ai.assert_edge("ai", "is_a", "llm").violations
    assert ("antisymmetric", "is_a", "nn", "ai") in ai.assert_edge("ai", "is_a", "nn").violations
    assert ("irreflexive", "is_a") in ai.assert_edge("ai", "is_a", "ai").violations


def test_acyclic_across_relation_types(ai):
    assert ("acyclic", "navigational", "transformer", "nn") in ai.assert_edge("nn", "part_of", "transformer").violations
    assert ("acyclic", "navigational", "llm", "ai") in ai.assert_edge("ai", "aspect_of", "llm").violations


def test_equivalent_vs_hierarchy_conflict(ai):
    assert not ai.assert_edge("agentic", "equivalent", "agents")
    ai.add_node("x", "x", NodeType.CLASS); ai.add_node("y", "y", NodeType.CLASS)
    assert ai.assert_edge("x", "equivalent", "y")
    assert not ai.assert_edge("x", "is_a", "y")


def test_part_is_not_kind(ai):
    assert ("part_is_not_kind", "part_of_already") in ai.assert_edge("attn", "is_a", "transformer").violations


def test_no_cross_facet_is_a():
    o = Ontology()
    o.add_node("topic", "Robotics", NodeType.CLASS, facet="Topical")
    o.add_node("genre", "Science fiction films", NodeType.CLASS, facet="Form/Genre")
    assert ("facet_consistent", "Form/Genre", "Topical") in o.assert_edge("genre", "is_a", "topic").violations


def test_retype_is_curator_only_and_cascades(ai):
    assert not ai.retype("llm", NodeType.INDIVIDUAL, provenance="user:bob")
    d = ai.retype("llm", NodeType.INDIVIDUAL, provenance="curator:ah")
    assert not d and any(v[0] == "is_a" for v in d.violations)
    assert ai.retype("mpnet", NodeType.INDIVIDUAL, provenance="curator:ah")


def test_overlay_effective_for_user_only_and_promotes_at_k(ai):
    ai.add_node("auto", "autonomous systems", NodeType.CLASS)
    assert ai.propose("alice", "agentic", "is_a", "auto")
    assert "auto" in ai.closure("agentic", "is_a", layers=(SHARED, overlay("alice")))
    assert "auto" not in ai.closure("agentic", "is_a")
    assert not ai.promote("agentic", "is_a", "auto", min_users=2)
    assert ai.propose("bob", "agentic", "is_a", "auto")
    assert ai.promote("agentic", "is_a", "auto", min_users=2)
    assert "auto" in ai.closure("agentic", "is_a")


def test_overlay_assertions_are_still_constrained(ai):
    assert not ai.propose("alice", "ai", "is_a", "llm")


def test_empirical_edges_skip_ontological_rules(ai):
    assert ai.assert_edge("gpt4", "coUsedWith", "ethics", weight=0.41)
    assert ai.assert_edge("attn", "semantic_neighbor", "altman", weight=0.3)


def test_bucket_maps_typed_and_legacy_names():
    assert R.relation_bucket("is_a") == "broader" and R.relation_bucket("has_subclass") == "narrower"
    assert R.relation_bucket("instance_of") == "broader" and R.relation_bucket("part_of") == "broader"
    assert R.relation_bucket("aspect_of") == "broader" and R.relation_bucket("has_part") == "narrower"
    assert R.relation_bucket("equivalent") == "equivalence"
    assert R.relation_bucket("user_parent") == "broader" and R.relation_bucket("FAST_REL_42") == "related"
    assert set(R.NAVIGATIONAL_BROADER) == {"is_a", "instance_of", "part_of", "member_of", "aspect_of", "version_of", "broader_unclassified"}
