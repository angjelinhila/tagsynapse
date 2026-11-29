import pandas as pd
import pytest

from tagsynapse import browse, kb
from tagsynapse import task_ontology as T, schema as S
from tagsynapse.ontology import Ontology, SHARED, overlay


@pytest.fixture
def world(tmp_path, monkeypatch):
    from tagsynapse import config
    monkeypatch.setattr(config, "USER_NODES_PATH", tmp_path / "n.csv")
    monkeypatch.setattr(config, "USER_ASSERTIONS_PATH", tmp_path / "a.csv")
    T.set_schema(S.default_schema())
    o = Ontology()
    o.add_node("f_ai", "Artificial intelligence", "class", provenance="fast")
    o.add_node("f_ml", "Machine learning", "class", provenance="fast")
    o.add_node("f_nn", "Neural networks (Computer science)", "class", provenance="fast", alt_labels={"Neural nets"})
    o.add_node("f_eth", "Artificial intelligence--Moral and ethical aspects", "class", provenance="fast")
    o.assert_edge("f_ml", "is_a", "f_ai"); o.assert_edge("f_nn", "is_a", "f_ml"); o.assert_edge("f_eth", "aspect_of", "f_ai")
    T.ensure_task_roots(o)
    kb.create_tag(o, "u", "agentic AI", "topic", method="top_down")
    kb.assert_user(o, "u", "agentic AI", "is_a", "Artificial intelligence")
    kb.create_tag(o, "u", "techno-solutionist", "stance", method="top_down")
    kb.assert_user(o, "u", "techno-solutionist", "is_a", "optimistic")
    assign = pd.DataFrame([
        (1, "Neural nets"), (2, "Machine learning"), (3, "agentic AI"), (4, "optimistic"), (5, "techno-solutionist"),
        (6, "skeptical"), (7, "assertion"), (8, "nonsense-label"),
    ], columns=["row_id", "tag_label"])
    return o, assign


def test_reachability_counts(world):
    o, assign = world
    b = browse.Browser(o, assign, kb.resolve, layers=(SHARED, overlay("u")))
    assert b.rows_beneath("f_nn") == {1}
    assert b.rows_beneath("f_ml") == {1, 2}
    assert b.rows_beneath("f_ai") == {1, 2, 3}          # agentic AI is_a AI via the user layer
    assert b.count("task:stance:optimistic") == 2      # optimistic + its user sub-stance
    assert b.count("task:stance:anticipatory") == 2 and b.count("task:stance") == 3
    assert b.unresolved == {"nonsense-label": {8}}


def test_children_parents_and_breadcrumbs(world):
    o, assign = world
    b = browse.Browser(o, assign, kb.resolve, layers=(SHARED, overlay("u")))
    assert set(b.children("f_ai")) == {"f_ml", "f_eth", kb.resolve(o, "agentic AI")}
    assert b.parents("f_nn") == ["f_ml"]
    crumbs = b.breadcrumbs("f_nn")
    assert crumbs[0] == ["f_ai", "f_ml", "f_nn"]


def test_kind_tree_and_fast_navigation(world):
    o, assign = world
    b = browse.Browser(o, assign, kb.resolve, layers=(SHARED, overlay("u")))
    tree = b.kind_tree("stance", "task:stance")
    by = {r["label"]: r for r in tree}
    assert by["anticipatory"]["depth"] == 0 and by["optimistic"]["depth"] == 1 and by["techno-solutionist"]["depth"] == 2
    assert by["anticipatory"]["count"] == 2 and by["optimistic"]["count"] == 2 and by["skeptical"]["count"] == 1
    nonempty = b.kind_tree("stance", "task:stance", include_empty=False)
    assert {r["label"] for r in nonempty} == {"anticipatory", "optimistic", "techno-solutionist", "epistemic", "skeptical"}
    topics = b.kind_tree("topic", None)
    assert [r["label"] for r in topics] == ["agentic AI"]
    entries = b.fast_entry_points()
    assert entries[0]["label"] == "Artificial intelligence" and entries[0]["count"] == 3
    kids = b.fast_children("f_ai")
    assert {k["label"] for k in kids} == {"Machine learning", "agentic AI"}            # ethics aspect has no units
    kids_all = b.fast_children("f_ai", only_with_units=False)
    assert len(kids_all) == 3


def test_combine():
    assert browse.combine([{1, 2, 3}, {2, 3, 4}], "and") == {2, 3}
    assert browse.combine([{1, 2}, {3}], "or") == {1, 2, 3}
    assert browse.combine([]) == set()


def test_browser_respects_layers(world):
    o, assign = world
    shared_only = browse.Browser(o, assign, kb.resolve)
    assert shared_only.rows_beneath("f_ai") == {1, 2}                       # gated user edge not yet shared
    mine = browse.Browser(o, assign, kb.resolve, layers=(SHARED, overlay("u")))
    assert mine.rows_beneath("f_ai") == {1, 2, 3}
