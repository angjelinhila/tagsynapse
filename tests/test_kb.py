import pandas as pd

from tagsynapse import kb
from tagsynapse.fast_import import import_fast


def _onto(tmp_path):
    vocab = pd.DataFrame({"tag_id": ["f1", "f2", "f3"], "tag_label": ["Artificial intelligence", "Intelligent agents", "Neural networks"],
                          "alt_labels": ["AI", "Software agents|Agents (Software)", None], "facet": ["fast_topical"] * 3, "categories": [None] * 3})
    edges = pd.DataFrame([("f2", "f1", "broader"), ("f3", "f1", "broader")], columns=["src_tag_id", "dst_tag_id", "relation"])
    onto, _ = import_fast(vocab, edges)
    nodes, e = onto.nodes_df(), onto.edges_df()
    nodes.to_csv(tmp_path / "n.csv", index=False); e.to_csv(tmp_path / "e.csv", index=False)
    return kb.load_ontology(tmp_path / "n.csv", tmp_path / "e.csv", tmp_path / "a.csv")


def test_resolve_by_label_and_alt_label_case_insensitive(tmp_path):
    o = _onto(tmp_path)
    assert kb.resolve(o, "artificial intelligence") == "f1"
    assert kb.resolve(o, "AI") == "f1" and kb.resolve(o, "software AGENTS") == "f2"
    assert kb.resolve(o, "agentic ai") is None


def test_assert_user_creates_node_and_typed_edge_logged_and_promoted(tmp_path):
    o = _onto(tmp_path); p = tmp_path / "a.csv"
    dec, msg = kb.assert_user(o, "angjelin", "agentic AI", "is_a", "Intelligent agents", path=p, min_users=1)
    assert dec and msg.startswith("✓") and "shared" in msg
    # strict closure stops at the typed edge; Intelligent agents -> AI is FAST broader_unclassified,
    # which is navigable but carries no inheritance (ONTOLOGY.md §5)
    assert set(o.closure("user:agentic_ai", "is_a")) == {"f2"}
    assert "f1" in o.broader_nav("user:agentic_ai")
    log = pd.read_csv(p)
    assert log.iloc[0][["accepted", "promoted", "relation", "src_id"]].tolist() == [True, True, "is_a", "user:agentic_ai"]


def test_refusal_is_explained_and_logged(tmp_path):
    o = _onto(tmp_path); p = tmp_path / "a.csv"
    kb.assert_user(o, "a", "GPT-4", "instance_of", "Neural networks", src_type="individual", path=p)
    dec, msg = kb.assert_user(o, "a", "my model", "is_a", "GPT-4", path=p)
    assert not dec and "individual" in msg and msg.startswith("Not added")
    log = pd.read_csv(p)
    assert log.iloc[-1]["accepted"] == False and "individuals_leaves" in log.iloc[-1]["violations"]


def test_overlay_until_k_users(tmp_path):
    o = _onto(tmp_path); p = tmp_path / "a.csv"
    dec, msg = kb.assert_user(o, "alice", "robot ethics", "aspect_of", "AI", path=p, min_users=2)
    assert dec and "once 2 users" in msg
    assert "f1" not in o.closure("user:robot_ethics", "aspect_of")
    assert "f1" in o.closure("user:robot_ethics", "aspect_of", layers=("shared", "overlay:alice"))
    kb.assert_user(o, "bob", "robot ethics", "aspect_of", "AI", path=p, min_users=2)
    assert "f1" in o.closure("user:robot_ethics", "aspect_of")


def test_replay_restores_user_assertions(tmp_path):
    o = _onto(tmp_path); p = tmp_path / "a.csv"
    kb.assert_user(o, "a", "agentic AI", "is_a", "Intelligent agents", path=p, min_users=1)
    o2 = kb.load_ontology(tmp_path / "n.csv", tmp_path / "e.csv", p)
    assert "f2" in o2.closure("user:agentic_ai", "is_a")
    ex = kb.edges_for_expansion(o2, "a")
    assert ((ex.src_label == "agentic AI") & (ex.relation == "is_a")).any()
