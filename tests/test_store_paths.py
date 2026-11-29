import pandas as pd

from tagsynapse import config
from tagsynapse.store import canonical_corpus_path, load_tag_assignments


def test_canonical_corpus_path_unifies_spellings():
    a = canonical_corpus_path("faiss/index/artificial_filtered_output_corpus_with_topics_labeled.csv")
    b = canonical_corpus_path("/home/ubuntu/tagsynapse-data/index/artificial_filtered_output_corpus_with_topics_labeled.csv")
    c = canonical_corpus_path("artificial_filtered_output_corpus_with_topics_labeled.csv")
    assert a == b == c == str(config.INDEX_DIR / "artificial_filtered_output_corpus_with_topics_labeled.csv")
    assert canonical_corpus_path("") == ""


def test_loader_canonicalises_old_rows(tmp_path):
    p = tmp_path / "user_tag_assignments.csv"
    p.write_text("subreddit_key,corpus_path,doc_id,row_id,tag_label\n"
                 "artificial_filtered,faiss/index/x.csv,,25814,AI & Novelty\n"
                 "artificial_filtered,/abs/elsewhere/index/x.csv,,1,AI & Reasoning,me,2026-01-01,unit\n")
    df = load_tag_assignments(p)
    assert df["corpus_path"].nunique() == 1 and df["corpus_path"].iloc[0] == str(config.INDEX_DIR / "x.csv")
    assert df.loc[df.tag_label == "AI & Novelty", "user"].iloc[0] == "anonymous"
    assert df.loc[df.tag_label == "AI & Reasoning", "user"].iloc[0] == "me"
    assert set(df["carrier"]) == {"unit"}
