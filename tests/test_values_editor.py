import pandas as pd
import pytest

from tagsynapse import kb, schema as S, task_ontology as T
from tagsynapse.ontology import Ontology


@pytest.fixture
def onto(tmp_path, monkeypatch):
    from tagsynapse import config
    monkeypatch.setattr(config, "USER_NODES_PATH", tmp_path / "n.csv")
    monkeypatch.setattr(config, "USER_ASSERTIONS_PATH", tmp_path / "a.csv")
    monkeypatch.setattr(config, "TAG_DATA_DIR", tmp_path)
    T.set_schema(S.default_schema())
    o = Ontology()
    T.ensure_task_roots(o)
    return o


def _tables(kind):
    recs = S.seed_records(T.SCHEMA.kinds[kind])
    ids = {r["label"]: (r["id"] or T.seed_id(kind, r["label"])) for r in recs}
    cats = [{"id": ids[r["label"]], "label": r["label"], "definition": r["definition"]} for r in recs if r["label"] in {x["parent"] for x in recs if x["parent"]}]
    vals = [{"id": ids[r["label"]], "label": r["label"], "definition": r["definition"], "category": r["parent"]} for r in recs if r["parent"]]
    return recs, cats, vals


def _save(kind, recs):
    T.SCHEMA.kinds[kind].seeds = recs
    T.set_schema(T.SCHEMA)


def test_rename_category_and_value_keeps_identity(onto):
    old, cats, vals = _tables("stance")
    for c in cats:
        if c["label"] == "epistemic": c["label"] = "epistemic commitment"
    for v in vals:
        if v["label"] == "skeptical": v["label"] = "doubtful"
    recs, errs = S.edit_seeds("stance", old, cats, vals, seed_id=T.seed_id)
    assert errs == []
    _save("stance", recs); T.ensure_task_roots(onto)
    sk, ep = T.seed_id("stance", "skeptical"), T.seed_id("stance", "epistemic")
    assert onto.nodes[sk].label == "doubtful" and "skeptical" in onto.nodes[sk].alt_labels
    assert onto.nodes[ep].label == "epistemic commitment" and ep in onto.closure(sk, "is_a")
    assert kb.resolve(onto, "skeptical") == sk and kb.resolve(onto, "doubtful") == sk     # old assignments still resolve


def test_add_move_delete_values_and_categories(onto):
    old, cats, vals = _tables("stance")
    cats.append({"id": None, "label": "affective", "definition": "Emotional orientation."})
    vals.append({"id": None, "label": "anxious", "definition": "Expresses worry.", "category": "affective"})
    for v in vals:
        if v["label"] == "mixed": v["category"] = "evaluative"                  # move across categories
    vals = [v for v in vals if v["label"] != "prohibited"]                   # delete a value
    recs, errs = S.edit_seeds("stance", old, cats, vals, seed_id=T.seed_id)
    assert errs == []
    _save("stance", recs); T.ensure_task_roots(onto)
    anx, aff = T.seed_id("stance", "anxious"), T.seed_id("stance", "affective")
    assert onto.nodes[aff].level == 2 and aff in onto.closure(anx, "is_a")
    mixed = T.seed_id("stance", "mixed")
    assert T.seed_id("stance", "evaluative") in onto.closure(mixed, "is_a")
    assert T.seed_id("stance", "anticipatory") not in onto.closure(mixed, "is_a")   # old filing dropped
    assert onto.nodes[T.seed_id("stance", "prohibited")].status == "retired"        # retired, not deleted
    assert kb.check_assignment(onto, ["mixed", "ambivalent"], [])[1]               # now same dimension: exclusive


def test_removing_a_category_with_values_is_refused(onto):
    old, cats, vals = _tables("stance")
    cats = [c for c in cats if c["label"] != "deontic"]
    recs, errs = S.edit_seeds("stance", old, cats, vals, seed_id=T.seed_id)
    assert errs and "deontic" in errs[0]
    vals = [v for v in vals if v["category"] != "deontic"]                   # delete its values too: fine
    recs, errs = S.edit_seeds("stance", old, cats, vals, seed_id=T.seed_id)
    assert errs == []
    _save("stance", recs); T.ensure_task_roots(onto)
    assert onto.nodes[T.seed_id("stance", "deontic")].status == "retired"
    assert onto.nodes[T.seed_id("stance", "obligatory")].status == "retired"


def test_one_level_kind_and_duplicate_check(onto):
    old = S.seed_records(T.SCHEMA.kinds["discursive_role"])
    vals = [{"id": r["id"] or T.seed_id("discursive_role", r["label"]), "label": r["label"], "definition": r["definition"], "category": None} for r in old]
    vals.append({"id": None, "label": "Question", "definition": "dup", "category": None})
    recs, errs = S.edit_seeds("discursive_role", old, [], vals, seed_id=T.seed_id)
    assert errs and "unique" in errs[0]
    vals[-1] = {"id": None, "label": "rhetorical question", "definition": "Asked to make a point, not to learn.", "category": None}
    recs, errs = S.edit_seeds("discursive_role", old, [], vals, seed_id=T.seed_id)
    assert errs == [] and recs[-1]["label"] == "rhetorical question"
    _save("discursive_role", recs); T.ensure_task_roots(onto)
    assert onto.nodes[T.seed_id("discursive_role", "rhetorical question")].definition.startswith("Asked")


def test_records_roundtrip_through_saved_schema(onto, tmp_path):
    old, cats, vals = _tables("stance")
    vals[0]["label"] = vals[0]["label"] + " (strong)"
    recs, _ = S.edit_seeds("stance", old, cats, vals, seed_id=T.seed_id)
    T.SCHEMA.kinds["stance"].seeds = recs
    S.save_schema(T.SCHEMA, tmp_path / "schema.json")
    back = S.load_schema(tmp_path / "schema.json")
    r0 = S.seed_records(back.kinds["stance"])
    assert any(r["alt_labels"] for r in r0) and all(r["id"] for r in r0)


def test_save_keeps_previous_schema_version(tmp_path):
    p = tmp_path / "schema.json"
    s1 = S.save_schema(S.default_schema(), p)                 # version 2, nothing to keep yet
    s1.kinds["stance"].seeds = s1.kinds["stance"].seeds[:3]
    S.save_schema(s1, p)                                      # version 3; version 2 kept
    kept = tmp_path / "schema.v2.json"
    assert kept.exists() and len(S.load_schema(kept).kinds["stance"].seeds) == 20
    assert S.load_schema(p).version == 3 and len(S.load_schema(p).kinds["stance"].seeds) == 3
