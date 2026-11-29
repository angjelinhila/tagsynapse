import json

import pandas as pd
import pytest

from tagsynapse import schema as S, kb, coding
from tagsynapse import task_ontology as T


def _onto(tmp_path):
    from tagsynapse.fast_import import import_fast
    vocab = pd.DataFrame({"tag_id": ["f1"], "tag_label": ["Artificial intelligence"], "alt_labels": ["AI"], "facet": ["fast_topical"], "categories": [None]})
    edges = pd.DataFrame(columns=["src_tag_id", "dst_tag_id", "relation"])
    onto, _ = import_fast(vocab, edges)
    onto.nodes_df().to_csv(tmp_path / "n.csv", index=False); onto.edges_df().to_csv(tmp_path / "e.csv", index=False)
    return kb.load_ontology(tmp_path / "n.csv", tmp_path / "e.csv", tmp_path / "a.csv")


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    from tagsynapse import config
    monkeypatch.setattr(config, "USER_NODES_PATH", tmp_path / "user_nodes.csv")
    monkeypatch.setattr(config, "USER_ASSERTIONS_PATH", tmp_path / "a.csv")
    monkeypatch.setattr(config, "TAG_DATA_DIR", tmp_path)
    T.set_schema(S.default_schema())


def test_default_schema_valid_and_roundtrip(tmp_path):
    s = S.default_schema()
    assert s.validate() == []
    assert set(s.kinds) == {"topic", "actor", "stance", "frame", "discursive_role", "outcome", "event"}
    assert s.kinds["stance"].exclusive and s.kinds["discursive_role"].admission == "gated" and not s.kinds["frame"].seeds
    p = tmp_path / "schema.json"
    saved = S.save_schema(s, p)
    back = S.load_schema(p)
    assert saved.version == 2 and back.version == 2 and back.kinds["topic"].attach_levels == [1, 2]
    assert json.loads(p.read_text())["schema_format"] == S.SCHEMA_FORMAT


def test_canonical_vocabularies():
    s = S.default_schema()
    stance = S.seed_items(s.kinds["stance"])
    dims = [l for l, _, p in stance if p is None]
    assert dims == ["evaluative", "epistemic", "anticipatory", "deontic"]
    assert {l for l, _, p in stance if p == "deontic"} == {"obligatory", "permissible", "inadvisable", "prohibited"}
    assert all(d for _, d, _ in stance)
    assert [l for l, _, _ in S.seed_items(s.kinds["discursive_role"])] == [
        "assertion", "question", "explanation", "prediction", "recommendation", "testimony", "social expression"]
    assert [l for l, _, _ in S.seed_items(s.kinds["outcome"])] == ["persuasion", "partial persuasion", "consensus", "dissensus", "unresolved"]
    assert {"contradicts", "challenges", "accepts", "maintains", "concedes"} <= set(s.discourse_relations)
    assert "disputes" not in s.discourse_relations


def test_stance_seeds_form_dimensions(tmp_path):
    o = _onto(tmp_path)
    sk = T.seed_id("stance", "skeptical"); ep = T.seed_id("stance", "epistemic")
    assert o.nodes[ep].level == 2 and o.nodes[sk].level == 1
    assert ep in o.closure(sk, "is_a") and "task:stance" in o.closure(sk, "is_a")
    assert T.dimension_of(o, sk, "stance") == ep


def test_exclusivity_is_per_dimension(tmp_path):
    o = _onto(tmp_path)
    ok, msgs = kb.check_assignment(o, ["skeptical", "supportive", "obligatory"], existing=[])
    assert ok == ["skeptical", "supportive", "obligatory"] and not msgs          # different dimensions: fine
    ok, msgs = kb.check_assignment(o, ["rejecting"], existing=["skeptical"])
    assert ok == [] and "epistemic" in msgs[0]                                  # same dimension: refused
    ok, msgs = kb.check_assignment(o, ["epistemic"], existing=[])
    assert ok == [] and "category" in msgs[0]                                   # a dimension is not applied
    ok, msgs = kb.check_assignment(o, ["dissensus"], existing=["consensus"])
    assert ok == [] and msgs                                                    # one outcome per carrier


def test_closed_kind_refuses_bottom_up_but_allows_top_down(tmp_path):
    o = _onto(tmp_path)
    T.SCHEMA.kinds["discursive_role"].admission = "closed"
    with pytest.raises(PermissionError):
        kb.create_tag(o, "a", "sarcasm", "discursive_role")
    nid, created, _ = kb.create_tag(o, "a", "sarcasm", "discursive_role", method="top_down")
    assert created and o.nodes[nid].kind == "discursive_role"


def test_attach_level_check_for_user_tags(tmp_path):
    o = _onto(tmp_path)
    kb.create_tag(o, "a", "economic lens", "frame", method="top_down")
    kb.set_level(o, "a", "economic lens", 2)
    assert kb.check_assignment(o, ["economic lens"], [])[0] == ["economic lens"]      # frame attaches at 1 and 2
    kb.create_tag(o, "a", "techno-solutionist", "stance", method="top_down")
    kb.set_level(o, "a", "techno-solutionist", 2)
    ok, msgs = kb.check_assignment(o, ["techno-solutionist"], [])
    assert ok == [] and "level" in msgs[0]


def test_set_kind_refiles_and_retypes_with_checks(tmp_path):
    o = _onto(tmp_path)
    lab = "Normative consequences of AI social use"
    nid, _, _ = kb.create_tag(o, "a", lab, "discursive_role", method="top_down")
    assert "task:discursive_role" in o.closure(nid, "is_a")
    ok, msg = kb.set_kind(o, "a", lab, "frame")
    assert ok and o.nodes[nid].kind == "frame"
    assert "task:frame" in o.closure(nid, "is_a") and "task:discursive_role" not in o.closure(nid, "is_a")
    kb.assert_user(o, "a", lab, "is_a", "Artificial intelligence")
    ok, msg = kb.set_kind(o, "a", lab, "actor")                    # class -> individual: is_a would break
    assert not ok and "would break" in msg and o.nodes[nid].kind == "frame" and str(o.nodes[nid].node_type) == "class"
    assert "task:frame" in o.closure(nid, "is_a")
    o2 = kb.load_ontology(tmp_path / "n.csv", tmp_path / "e.csv", tmp_path / "a.csv")
    n2 = kb.resolve(o2, lab)
    assert o2.nodes[n2].kind == "frame" and "task:discursive_role" not in o2.closure(n2, "is_a")


def test_migration_from_format_1(tmp_path):
    old = S.default_schema().to_dict()
    old["kinds"].pop("outcome")
    old["kinds"]["stance"]["seeds"] = []
    old["kinds"]["discursive_role"]["admission"] = "closed"
    old["kinds"]["discursive_role"]["seeds"] = ["claim", "counter-claim", "anecdote"]
    old["discourse_relations"] = ["disputes", "supports", "elaborates", "asks", "restates", "concedes"]
    old["promote_k"] = 1
    p = tmp_path / "schema.json"; p.write_text(json.dumps(old))
    m = S.load_schema(p)
    assert "outcome" in m.kinds and m.kinds["discursive_role"].admission == "gated"
    assert [l for l, _, _ in S.seed_items(m.kinds["discursive_role"])][0] == "assertion"
    assert "evaluative" in [l for l, _, _ in S.seed_items(m.kinds["stance"])]
    assert "contradicts" in m.discourse_relations and m.promote_k == 1             # researcher choices kept


def test_relation_aliases_on_read(tmp_path):
    from tagsynapse import discourse as D
    p = tmp_path / "edges.csv"
    p.write_text("timestamp,user,subreddit_key,corpus_path,src_row_id,dst_row_id,relation,note,action\n"
                 "2026-01-01,u,k,c,2,1,disputes,,assert\n")
    assert D.current_edges(p)["relation"].tolist() == ["contradicts"]


def test_agreement_alpha_and_jaccard():
    t = pd.DataFrame([
        (0, "a1", "u1", "stance"), (0, "a1", "u2", "stance"),
        (1, "b1", "u1", "stance"), (1, "b1", "u2", "stance"),
        (2, "b1", "u1", "stance"), (2, "a1", "u2", "stance"),
        (0, "labour", "u1", "frame"), (0, "labour", "u2", "frame"), (0, "risk", "u2", "frame"),
        (5, "x", "u1", "frame"),
    ], columns=["row_id", "tag_label", "user", "kind"])
    a = coding.agreement(t, {"stance": True, "frame": False})
    st = a[a.kind == "stance"].iloc[0]; fr = a[a.kind == "frame"].iloc[0]
    assert st.measure == "alpha" and 0 < st.value < 1 and st.n_units == 3
    assert fr.measure == "jaccard" and fr.value == 0.5 and fr.n_units == 1
    assert coding._alpha_nominal([["a", "a"], ["b", "b"], ["a", "a"]]) == 1.0


def test_read_log_tolerates_grown_columns(tmp_path):
    from tagsynapse.store import read_log, append_log
    p = tmp_path / "log.csv"
    p.write_text("a,b\n1,2\n3,4,5\n")
    df = read_log(p, ["a", "b", "c"])
    assert pd.isna(df["c"].iloc[0]) and df["c"].iloc[1] == "5"
    append_log(p, [{"a": 6, "b": 7, "c": 8}], ["a", "b", "c"])
    assert p.read_text().splitlines()[0] == "a,b,c" and len(read_log(p, ["a", "b", "c"])) == 3
