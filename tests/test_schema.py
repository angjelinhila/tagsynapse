import pandas as pd
import pytest

from tagsynapse import schema as S, kb, coding
from tagsynapse import task_ontology as T


def test_default_schema_valid_and_roundtrip(tmp_path):
    s = S.default_schema()
    assert s.validate() == []
    assert set(s.kinds) == {"topic", "actor", "stance", "frame", "discursive_role", "event"}
    assert s.kinds["stance"].exclusive and s.kinds["discursive_role"].admission == "closed"
    assert "counter-claim" not in s.kinds["discursive_role"].seeds and "disputes" in s.discourse_relations
    p = tmp_path / "schema.json"
    saved = S.save_schema(s, p)
    assert saved.version == 2 and p.exists()
    back = S.load_schema(p)
    assert back.version == 2 and back.kinds["frame"].automation == "none" and back.kinds["topic"].attach_levels == [1, 2]


def test_schema_validation_catches_bad_values():
    s = S.default_schema()
    s.kinds["stance"].admission = "sometimes"
    s.kinds["actor"].root_relation = "is_a"
    s.kinds["topic"].attach_levels = [4]
    errs = s.validate()
    assert any("admission" in e for e in errs) and any("individual" in e for e in errs) and any("attach_levels" in e for e in errs)


def _onto(tmp_path):
    from tagsynapse.fast_import import import_fast
    vocab = pd.DataFrame({"tag_id": ["f1"], "tag_label": ["Artificial intelligence"], "alt_labels": ["AI"], "facet": ["fast_topical"], "categories": [None]})
    edges = pd.DataFrame(columns=["src_tag_id", "dst_tag_id", "relation"])
    onto, _ = import_fast(vocab, edges)
    onto.nodes_df().to_csv(tmp_path / "n.csv", index=False); onto.edges_df().to_csv(tmp_path / "e.csv", index=False)
    return kb.load_ontology(tmp_path / "n.csv", tmp_path / "e.csv", tmp_path / "a.csv")


def test_closed_kind_refuses_bottom_up_but_allows_top_down(tmp_path, monkeypatch):
    from tagsynapse import config
    monkeypatch.setattr(config, "USER_NODES_PATH", tmp_path / "user_nodes.csv")
    o = _onto(tmp_path)
    with pytest.raises(PermissionError):
        kb.create_tag(o, "a", "sarcasm", "discursive_role")
    nid, created, _ = kb.create_tag(o, "a", "sarcasm", "discursive_role", method="top_down")
    assert created and o.nodes[nid].kind == "discursive_role"


def test_exclusive_and_attach_level_checks(tmp_path, monkeypatch):
    from tagsynapse import config
    monkeypatch.setattr(config, "USER_NODES_PATH", tmp_path / "user_nodes.csv")
    o = _onto(tmp_path)
    kb.create_tag(o, "a", "optimistic", "stance", method="top_down"); kb.create_tag(o, "a", "skeptical", "stance", method="top_down")
    kb.create_tag(o, "a", "labour", "frame", method="top_down")
    ok, msgs = kb.check_assignment(o, ["skeptical", "labour"], existing=["optimistic"])
    assert ok == ["labour"] and "one per unit" in msgs[0]
    ok, _ = kb.check_assignment(o, ["skeptical"], existing=[])
    assert ok == ["skeptical"]
    kb.create_tag(o, "a", "economic lens", "frame", method="top_down")
    kb.set_level(o, "a", "economic lens", 2)
    assert kb.check_assignment(o, ["economic lens"], [])[0] == ["economic lens"]
    kb.set_level(o, "a", "optimistic", 2)
    ok, msgs = kb.check_assignment(o, ["optimistic"], [])
    assert ok == [] and "level" in msgs[0]


def test_agreement_alpha_and_jaccard():
    t = pd.DataFrame([
        (0, "optimistic", "u1", "stance"), (0, "optimistic", "u2", "stance"),
        (1, "skeptical", "u1", "stance"), (1, "skeptical", "u2", "stance"),
        (2, "skeptical", "u1", "stance"), (2, "optimistic", "u2", "stance"),
        (0, "labour", "u1", "frame"), (0, "labour", "u2", "frame"), (0, "risk", "u2", "frame"),
        (5, "x", "u1", "frame"),
    ], columns=["row_id", "tag_label", "user", "kind"])
    a = coding.agreement(t, {"stance": True, "frame": False})
    st = a[a.kind == "stance"].iloc[0]; fr = a[a.kind == "frame"].iloc[0]
    assert st.measure == "alpha" and 0 < st.value < 1 and st.n_units == 3
    assert fr.measure == "jaccard" and fr.value == 0.5 and fr.n_units == 1
    assert coding._alpha_nominal([["a", "a"], ["b", "b"], ["a", "a"]]) == 1.0
