import pandas as pd
import pytest

from tagsynapse import coding


@pytest.fixture
def data():
    corpus = pd.DataFrame([
        (0, "t1", "ann", "submission", 0, None, None),
        (1, "t1", "bob", "comment", 1, "c1", "t1"),
        (2, "t1", "cat", "comment", 2, "c2", "c1"),
        (3, "t2", "ann", "submission", 0, None, None),
        (4, "t2", "dan", "comment", 1, "c4", "t2"),
    ], columns=["row_id", "thread_id", "author", "type", "depth", "comment_id", "parent_id"])
    corpus["subreddit"] = "artificial"; corpus["created_dt"] = pd.NaT
    assign = pd.DataFrame([
        ("k", "p", "", 0, "alignment", "u1", ""), ("k", "p", "", 0, "claim", "u1", ""),
        ("k", "p", "", 1, "counter-claim", "u1", ""), ("k", "p", "", 1, "skeptical", "u2", ""),
        ("k", "p", "", 2, "claim", "u2", ""),
        ("k", "p", "", 3, "alignment", "u2", ""), ("k", "p", "", 4, "optimistic", "u2", ""),
    ], columns=["subreddit_key", "corpus_path", "doc_id", "row_id", "tag_label", "user", "timestamp"])
    return corpus, assign


def test_coding_table_joins_metadata(data):
    corpus, assign = data
    t = coding.coding_table(assign, corpus, "k", "p")
    assert len(t) == 7 and set(t.columns) >= {"thread_id", "author", "type", "user", "kind"}
    assert t.loc[t.row_id == 1, "thread_id"].iloc[0] == "t1"


def test_counts_by_user_community_thread(data):
    corpus, assign = data
    t = coding.coding_table(assign, corpus, "k", "p")
    by_user = coding.counts_by(t, "user")
    assert by_user.loc["alignment", "u1"] == 1 and by_user.loc["alignment", "u2"] == 1 and by_user.loc["alignment", "total"] == 2
    by_thread = coding.counts_by(t, "thread")
    assert by_thread.loc["claim", "t1"] == 2 and "t2" in by_thread.columns
    assert coding.counts_by(t, "community").loc["skeptical", "artificial"] == 1


def test_cooccurrence_levels(data):
    corpus, assign = data
    t = coding.coding_table(assign, corpus, "k", "p")
    unit = coding.cooccurrence(t, "unit")
    assert ((unit.tag_a == "alignment") & (unit.tag_b == "claim") & (unit.n_ab == 1)).any()
    thread = coding.cooccurrence(t, "thread")
    row = thread[(thread.tag_a == "alignment") & (thread.tag_b == "counter-claim")].iloc[0]
    assert row.n_ab == 1 and row.n_a == 2 and row.jaccard == pytest.approx(0.5)


def test_collocate_and_reply_pairs(data):
    corpus, assign = data
    t = coding.coding_table(assign, corpus, "k", "p")
    th = coding.collocate(t, {"alignment"}, {"skeptical"}, level="thread")
    assert th["thread_id"].tolist() == ["t1"]
    only_a = coding.collocate(t, {"alignment"}, set(), level="thread")
    assert sorted(only_a["thread_id"]) == ["t1", "t2"]
    rp = coding.reply_pairs(t, corpus, {"claim"}, {"counter-claim"})
    assert len(rp) == 1 and rp.iloc[0].parent_row_id == 0 and rp.iloc[0].child_row_id == 1
    rp2 = coding.reply_pairs(t, corpus, {"counter-claim"}, {"claim"})
    assert len(rp2) == 1 and rp2.iloc[0].child_row_id == 2


def test_expand_tags_uses_reachability():
    from tagsynapse import kb
    from tagsynapse.ontology import Ontology
    o = Ontology()
    o.add_node("a", "Stance", "class"); o.add_node("b", "skeptical", "class"); o.add_node("c", "hype-critical", "class")
    o.assert_edge("b", "is_a", "a"); o.assert_edge("c", "is_a", "b")
    assert coding.expand_tags(o, ["Stance"], resolve=kb.resolve) == {"Stance", "skeptical", "hype-critical"}
    assert coding.expand_tags(None, ["x"], resolve=kb.resolve) == {"x"}
