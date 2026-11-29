import pandas as pd
import pytest

from tagsynapse import discourse as D


@pytest.fixture
def corpus():
    rows = [
        (0, "t1", "submission", None, None, "2023-01-01T00:00:00Z", "Root post"),
        (1, "t1", "comment", "c1", "t1", "2023-01-01T00:01:00Z", "first reply"),
        (2, "t1", "comment", "c2", "c1", "2023-01-01T00:02:00Z", "reply to first"),
        (3, "t1", "comment", "c3", "c2", "2023-01-01T00:03:00Z", "deeper"),
        (4, "t1", "comment", "c4", "t1", "2023-01-01T00:04:00Z", "second top-level"),
        (5, "t2", "submission", None, None, "2023-02-01T00:00:00Z", "Other post"),
        (6, "t2", "comment", "c6", "t2", "2023-02-01T00:01:00Z", "x"),
    ]
    df = pd.DataFrame(rows, columns=["row_id", "thread_id", "type", "comment_id", "parent_id", "created_dt", "title"])
    df["created_dt"] = pd.to_datetime(df["created_dt"]); df["text"] = df["title"]
    return df


def test_thread_tree_preorder_and_descendants(corpus):
    assert D.thread_tree(corpus, "t1") == [(0, 0), (1, 1), (2, 2), (3, 3), (4, 1)]
    assert D.descendants(corpus, 1) == [2, 3]
    assert D.descendants(corpus, 4) == []
    assert D.descendants(corpus, 0) == [1, 2, 3, 4]
    assert D.parent_row_id(corpus, 2) == 1 and D.parent_row_id(corpus, 1) == 0 and D.parent_row_id(corpus, 0) is None


def test_rank_threads_aggregates(corpus):
    rows = [(1, 1, 0.9, corpus.iloc[1]), (2, 3, 0.8, corpus.iloc[3]), (3, 6, 0.85, corpus.iloc[6]), (4, 2, 0.1, corpus.iloc[2])]
    r = D.rank_threads(rows, corpus, agg="sum_top3")
    assert r.iloc[0]["thread_id"] == "t1" and r.iloc[0]["n_hits"] == 3 and r.iloc[0]["score"] == pytest.approx(1.8)
    assert r.iloc[0]["title"] == "Root post" and r.iloc[0]["hit_row_ids"] == [1, 2, 3]
    r2 = D.rank_threads(rows, corpus, agg="max")
    assert r2.iloc[0]["thread_id"] == "t1" and r2.iloc[0]["score"] == pytest.approx(0.9)
    assert D.rank_threads([], corpus).empty


def test_code_relation_log_retract_and_query(corpus, tmp_path):
    p = tmp_path / "edges.csv"
    ok, _ = D.code_relation("u1", "k", "c", 1, 0, "contradicts", D.DEFAULT_RELATIONS, path=p)
    assert ok
    ok, msg = D.code_relation("u1", "k", "c", 1, 1, "contradicts", D.DEFAULT_RELATIONS, path=p)
    assert not ok and "itself" in msg
    ok, msg = D.code_relation("u1", "k", "c", 2, 1, "praises", D.DEFAULT_RELATIONS, path=p)
    assert not ok
    D.code_relation("u2", "k", "c", 2, 1, "supports", D.DEFAULT_RELATIONS, path=p)
    e = D.current_edges(p)
    assert len(e) == 2 and set(e["relation"]) == {"contradicts", "supports"}
    D.code_relation("u1", "k", "c", 1, 0, "contradicts", D.DEFAULT_RELATIONS, path=p, action="retract")
    e = D.current_edges(p)
    assert len(e) == 1 and e.iloc[0]["relation"] == "supports"
    table = pd.DataFrame([(1, "claim"), (2, "evidence-citing")], columns=["row_id", "tag_label"])
    pairs = D.coded_pairs(e, table, "supports", {"evidence-citing"}, {"claim"})
    assert len(pairs) == 1 and pairs.iloc[0]["src_row_id"] == 2
    assert D.coded_pairs(e, table, "contradicts", set(), set()).empty


def test_subtree_assignments_expand_for_counting(corpus):
    table = pd.DataFrame([(1, "labour", "subtree"), (4, "risk", "unit"), (0, "AI debate", "thread")],
                         columns=["row_id", "tag_label", "carrier"])
    x = D.expand_subtree_assignments(table, corpus)
    inherited = x[x["inherited"]]
    assert set(inherited.loc[inherited["tag_label"] == "labour", "row_id"]) == {2, 3}
    assert set(inherited.loc[inherited["tag_label"] == "AI debate", "row_id"]) == {1, 2, 3, 4}
    assert (x[~x["inherited"]]["tag_label"] == "risk").sum() == 1


def test_thread_catalog_and_finder(corpus):
    corpus = corpus.copy()
    corpus["depth"] = [0, 1, 2, 3, 1, 0, 1]; corpus["author"] = ["a", "b", "c", "b", "d", "a", "e"]; corpus["sim_ai"] = 0.5
    cat = D.thread_catalog(corpus)
    t1 = cat[cat.thread_id == "t1"].iloc[0]
    assert t1.n_units == 5 and t1.n_comments == 4 and t1.max_depth == 3 and t1.n_authors == 4 and t1.title == "Root post"
    hits = [(1, 1, 0.9, corpus.iloc[1]), (2, 3, 0.8, corpus.iloc[3]), (3, 6, 0.85, corpus.iloc[6])]
    f = D.find_threads(cat, corpus, hits, min_hits=2)
    assert f["thread_id"].tolist() == ["t1"]
    f = D.find_threads(cat, corpus, hits, min_hits=1, sort="recency")
    assert f["thread_id"].tolist() == ["t2", "t1"]
    import datetime as dt
    f = D.find_threads(cat, corpus, hits, date_range=(dt.date(2023, 1, 15), dt.date(2023, 12, 31)))
    assert f["thread_id"].tolist() == ["t2"]
    f = D.find_threads(cat, corpus, None, min_depth=2)
    assert f["thread_id"].tolist() == ["t1"]
    assign = pd.DataFrame([(6, "alignment")], columns=["row_id", "tag_label"])
    f = D.find_threads(cat, corpus, None, must_tags={"alignment"}, assign_table=assign)
    assert f["thread_id"].tolist() == ["t2"]
