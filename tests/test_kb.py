import pandas as pd
import pytest

from tagsynapse import kb
from tagsynapse import config as _config
from tagsynapse.fast_import import import_fast


@pytest.fixture(autouse=True)
def _isolate_logs(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "USER_NODES_PATH", tmp_path / "user_nodes.csv")
    monkeypatch.setattr(_config, "USER_ASSERTIONS_PATH", tmp_path / "a.csv")
    monkeypatch.setattr(_config, "TAG_DATA_DIR", tmp_path)
    from tagsynapse import task_ontology as T, schema as S
    T.set_schema(S.default_schema())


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


def test_task_roots_seeded_and_create_tag_files_under_kind(tmp_path):
    o = _onto(tmp_path)
    assert "task:discursive_role" in o.nodes and "task:discursive_role:claim" in o.nodes
    assert "task:discursive_role" in o.closure("task:discursive_role:claim", "is_a")
    nid, created, msgs = kb.create_tag(o, "a", "skeptical", "stance")
    assert created and o.nodes[nid].kind == "stance" and "task:stance" in o.closure(nid, "is_a")
    nid2, created2, _ = kb.create_tag(o, "a", "GPT-4 release", "event")
    assert str(o.nodes[nid2].node_type) == "event" and "task:event" in o.closure(nid2, "instance_of")
    nid3, _, msgs3 = kb.create_tag(o, "a", "OpenAI", "actor")
    assert str(o.nodes[nid3].node_type) == "individual" and msgs3 == []


def test_proposals_default_relation_by_types(tmp_path):
    o = _onto(tmp_path)
    kb.create_tag(o, "a", "GPT-4", "actor")
    props = kb.proposals(o, "agentic AI", "class", [("Intelligent agents", 0.61, "controlled"), ("GPT-4", 0.4, "user"), ("nope", 0.9, "x")])
    assert [p["relation"] for p in props] == ["is_a", "associated"]
    props_ind = kb.proposals(o, "Claude 3", "individual", [("Neural networks", 0.5, "controlled")])
    assert props_ind[0]["relation"] == "instance_of"


def test_user_nodes_survive_reload(tmp_path):
    o = _onto(tmp_path)
    kb.create_tag(o, "a", "hype-critical", "stance")
    o2 = kb.load_ontology(tmp_path / "n.csv", tmp_path / "e.csv", tmp_path / "a.csv")
    nid = kb.resolve(o2, "hype-critical")
    assert nid and o2.nodes[nid].kind == "stance"


def test_identity_key_and_normalized_resolution(tmp_path):
    o = _onto(tmp_path)
    o.add_node("f9", "Reinforcement learning (Machine learning)", "class", provenance="fast")
    assert kb.identity_key("Reinforcement Learning") == kb.identity_key("Reinforcement learning (Machine learning)") == "reinforcement learning"
    assert kb.identity_key("Neural Networks") == kb.identity_key("Neural networks (Computer science)") == "neural network"
    assert kb.identity_key("models") != kb.identity_key("modals")
    assert kb.resolve(o, "Reinforcement Learning") == "f9"
    assert kb.identity_match(o, "reinforcement learning") == ("f9", "normalized")
    assert kb.identity_match(o, "AI") == ("f1", "exact")
    assert kb.identity_match(o, "agentic ai") == (None, "none")
    nid, created, _ = kb.create_tag(o, "a", "Reinforcement Learning", "topic")
    assert nid == "f9" and not created


def test_merge_and_log_proposals(tmp_path, monkeypatch):
    monkeypatch.setattr(_config, "PROPOSAL_LOG_PATH", tmp_path / "proposal_log.csv")
    base = [{"target_id": "f2", "target_label": "Intelligent agents", "target_type": "class", "relation": "is_a", "score": 0.6, "source": "controlled"},
            {"target_id": "f1", "target_label": "AI", "target_type": "class", "relation": "is_a", "score": 0.5, "source": "controlled"}]
    typed = [{"target_id": "f1", "target_label": "AI", "target_type": "class", "relation": "aspect_of", "score": 0.9, "source": "gnn"},
             {"target_id": "f9", "target_label": "Robotics", "target_type": "class", "relation": "associated", "score": 0.7, "source": "gnn"}]
    m = kb.merge_proposals(base, typed)
    assert [p["target_id"] for p in m] == ["f1", "f9", "f2"]
    assert m[0]["relation"] == "aspect_of" and m[0]["source"] == "controlled+gnn"
    kb.log_proposals("u", "agentic AI", "class", "topic", m, [("aspect_of", "AI")])
    log = pd.read_csv(tmp_path / "proposal_log.csv")
    assert len(log) == 3 and log.loc[log.target_label == "AI", "accepted"].iloc[0] == True
    assert log.loc[log.target_label == "Robotics", "accepted"].iloc[0] == False


def test_apply_typing_replaces_relation_only_when_confident():
    props = [{"target_id": "f1", "target_label": "AI", "target_type": "class", "relation": "is_a", "score": 0.5, "source": "controlled"},
             {"target_id": "f2", "target_label": "Agents", "target_type": "class", "relation": "is_a", "score": 0.6, "source": "controlled"}]
    typed = {"f1": {"relation": "aspect_of", "prob": 0.9, "p_none": 0.1},
             "f2": {"relation": "associated", "prob": 0.9, "p_none": 0.95}}
    out = {p["target_id"]: p for p in kb.apply_typing(props, typed)}
    assert out["f1"]["relation"] == "aspect_of" and out["f1"]["source"] == "controlled+gnn"
    assert out["f2"]["relation"] == "is_a" and out["f2"]["source"] == "controlled" and out["f2"]["p_none"] == 0.95


def test_vocabulary_search_and_hint(tmp_path):
    o = _onto(tmp_path)
    kb.create_tag(o, "a", "AI Replacement of Human Relationships", "topic")
    kb.create_tag(o, "a", "doomer", "stance")
    v = kb.vocabulary(o)
    assert set(v["label"]) >= {"AI Replacement of Human Relationships", "doomer", "claim"}
    assert "Artificial intelligence" not in set(v["label"])
    assert set(kb.search_fast(o, "intellig")) == {"Artificial intelligence", "Intelligent agents"}
    assert kb.search_fast(o, "software agents") == ["Intelligent agents"]
    hint = kb.suggest_relation("class", "class", "member_of")
    assert "is a kind of" in hint and "is a member of" not in hint
    dec, msg = kb.assert_user(o, "a", "AI Replacement of Human Relationships", "member_of", "Artificial intelligence")
    assert not dec and "you can say" in msg


def test_top_down_definition_rename_retire_merge_and_replay(tmp_path):
    o = _onto(tmp_path); p = tmp_path / "a.csv"
    nid, created, _ = kb.create_tag(o, "a", "techno-optimism", "stance", method="top_down", definition="Speaker expects AI to improve outcomes.")
    assert created and o.nodes[nid].method == "top_down" and o.nodes[nid].definition.startswith("Speaker")
    ok, _ = kb.rename_tag(o, "a", "techno-optimism", "optimistic")
    assert ok and o.nodes[nid].label == "optimistic" and "techno-optimism" in o.nodes[nid].alt_labels
    assert kb.resolve(o, "techno-optimism") == nid
    kb.create_tag(o, "a", "hopeful", None)
    ok, msg = kb.merge_tags(o, "a", "hopeful", "optimistic")
    assert ok and o.nodes[kb.resolve(o, "hopeful")].status == "retired"
    assert "hopeful" in o.nodes[nid].alt_labels
    assert "hopeful" not in set(kb.vocabulary(o)["label"]) and "hopeful" in set(kb.vocabulary(o, include_retired=True)["label"])
    dec, _ = kb.assert_user(o, "a", "optimistic", "is_a", "Stance", path=p)
    assert dec and "task:stance" in o.closure(nid, "is_a")
    ok, _ = kb.retract_relation(o, "a", "optimistic", "is_a", "Stance")
    assert ok and "task:stance" not in o.closure(nid, "is_a")
    o2 = kb.load_ontology(tmp_path / "n.csv", tmp_path / "e.csv", p)
    n2 = kb.resolve(o2, "optimistic")
    assert n2 == nid and o2.nodes[n2].label == "optimistic" and o2.nodes[n2].method == "top_down"
    assert o2.nodes[n2].definition.startswith("Speaker")
    assert o2.nodes[kb.resolve(o2, "hopeful")].status == "retired"
    assert "task:stance" not in o2.closure(n2, "is_a")
    assert any(r["relation"] == "equivalent" for r in kb.relations_of(o2, "optimistic"))
