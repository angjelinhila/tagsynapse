"""Read/write the runtime tagging state the app accumulates as people tag.

Three CSVs, all under config.TAG_DATA_DIR:

  user_tags.csv                  tag_id, tag_label, parent_tag_label
  user_tag_assignments.csv       subreddit_key, corpus_path, doc_id, row_id, tag_label
  tag_canonicalization_events.csv original_label, canonical_label, similarity,
                                 subreddit_key, corpus_path, row_id, timestamp

The loaders always return a DataFrame with the expected columns, empty if the
file isn't there yet, so callers never special-case first run.
"""
from pathlib import Path

import pandas as pd

from . import config

USER_TAG_COLS = ["tag_id", "tag_label", "parent_tag_label"]
ASSIGN_COLS = ["subreddit_key", "corpus_path", "doc_id", "row_id", "tag_label", "user", "timestamp", "carrier"]
CANON_COLS = ["original_label", "canonical_label", "similarity", "subreddit_key", "corpus_path", "row_id", "timestamp"]


def load_user_tags(path: Path = None) -> pd.DataFrame:
    path = path or config.USER_TAGS_PATH
    if Path(path).exists():
        df = pd.read_csv(path)
    else:
        df = pd.DataFrame(columns=USER_TAG_COLS)
    if "tag_id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "tag_id"})
    if "parent_tag_label" not in df.columns:
        df["parent_tag_label"] = ""
    df["tag_label"] = df["tag_label"].astype(str)
    df["parent_tag_label"] = df["parent_tag_label"].fillna("").astype(str)
    return df


def save_user_tags(df: pd.DataFrame, path: Path = None) -> None:
    path = path or config.USER_TAGS_PATH
    df = df.copy()
    if "tag_id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "tag_id"})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def canonical_corpus_path(p: str) -> str:
    """One spelling per corpus file. Assignments written before the cutover
    carry a relative path (faiss/index/x.csv); later ones the absolute path
    under INDEX_DIR. Both must mean the same corpus, so every path is mapped
    to <INDEX_DIR>/<basename>."""
    p = str(p or "")
    if not p:
        return p
    return str(config.INDEX_DIR / Path(p).name)


def load_tag_assignments(path: Path = None) -> pd.DataFrame:
    path = path or config.TAG_ASSIGN_PATH
    if Path(path).exists():
        df = read_log(path, ASSIGN_COLS)
    else:
        df = pd.DataFrame(columns=ASSIGN_COLS)
    if not df.empty:
        df["corpus_path"] = df["corpus_path"].astype(str).map(canonical_corpus_path)
    for col in ("user", "timestamp", "carrier"):   # files written before provenance / carriers were recorded
        if col not in df.columns:
            df[col] = {"user": "anonymous", "timestamp": "", "carrier": "unit"}[col]
    df["carrier"] = df["carrier"].fillna("unit").replace("", "unit")
    if not df.empty:
        df["subreddit_key"] = df["subreddit_key"].astype(str)
        df["corpus_path"] = df["corpus_path"].astype(str)
        df["tag_label"] = df["tag_label"].astype(str)
        df["row_id"] = pd.to_numeric(df["row_id"], errors="coerce").fillna(-1).astype("int64")
        df["user"] = df["user"].fillna("anonymous").astype(str)
    return df


def save_tag_assignments(df: pd.DataFrame, path: Path = None) -> None:
    path = path or config.TAG_ASSIGN_PATH
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.copy().to_csv(path, index=False)


def load_canonicalization_events(path: Path = None) -> pd.DataFrame:
    path = path or config.TAG_CANON_LOG_PATH
    if Path(path).exists():
        try:
            return pd.read_csv(path)
        except Exception:
            pass
    return pd.DataFrame(columns=CANON_COLS)


def append_canonicalization_events(rows: list[dict], path: Path = None) -> None:
    if not rows:
        return
    path = path or config.TAG_CANON_LOG_PATH
    old = load_canonicalization_events(path)
    out = pd.concat([old, pd.DataFrame(rows)], ignore_index=True)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)


def next_tag_id(tags_df: pd.DataFrame) -> int:
    if tags_df.empty or "tag_id" not in tags_df.columns:
        return 0
    try:
        return int(tags_df["tag_id"].max()) + 1
    except Exception:
        return len(tags_df)


# ------------------------------------------------------------------ tolerant logs
def read_log(path, cols) -> pd.DataFrame:
    """Read an append-only CSV log whose columns have grown over time.
    Rows written before a column existed are padded; rows written after the
    header was last rewritten (one field more than the header) are mapped
    onto `cols` in order. Never raises on a ragged file."""
    import csv
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=cols)
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return pd.DataFrame(columns=cols)
    header = rows[0]
    names = header + [c for c in cols if c not in header]
    recs = []
    for r in rows[1:]:
        if not r:
            continue
        recs.append({names[i]: (v if v != "" else None) for i, v in enumerate(r[:len(names)])})
    df = pd.DataFrame(recs, columns=names)
    for c in cols:
        if c not in df.columns:
            df[c] = None
    return df


def append_log(path, rows: list[dict], cols) -> None:
    """Append rows; if the file's header is older than `cols`, rewrite it first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with path.open(encoding="utf-8") as f:
            header = f.readline().strip().split(",")
        if header != list(cols):
            old = read_log(path, cols)
            old[list(cols)].to_csv(path, index=False)
        pd.DataFrame(rows, columns=cols).to_csv(path, mode="a", header=False, index=False)
    else:
        pd.DataFrame(rows, columns=cols).to_csv(path, index=False)
