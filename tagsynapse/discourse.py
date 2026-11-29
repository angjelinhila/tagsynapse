"""The discourse graph (docs/TASK_SCHEMA.md §4): units as nodes, the platform's
reply edges as given structure, and coded relations between units.

Carriers: a tag is applied to a unit, or to a subtree (a unit and all its
descendants; recorded on the root with carrier="subtree"), or to a whole
thread (recorded on the submission with carrier="thread"). Pairs carry
discourse relations, kept in their own log.

No Streamlit here; everything is pandas over the corpus + two CSV logs.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config

EDGE_COLS = ["timestamp", "user", "subreddit_key", "corpus_path", "src_row_id", "dst_row_id", "relation", "note", "action"]
DEFAULT_RELATIONS = ["supports", "contradicts", "challenges", "elaborates", "answers", "restates",
                     "redirects", "concedes", "accepts", "maintains"]
RELATION_ALIASES = {"disputes": "contradicts", "asks": "challenges"}
RELATION_HELP = {
    "supports": "backs the target with agreement, reasons, evidence or an example",
    "contradicts": "advances a position incompatible with the target's (a counter-claim)",
    "challenges": "calls the target or its justification into question without asserting the opposite",
    "elaborates": "extends, qualifies or clarifies the target without taking a side",
    "answers": "supplies what the target asked for",
    "restates": "says what the target says in other words",
    "redirects": "shifts the discussion away from the target's focus",
    "concedes": "grants part of the target's point (partly persuaded)",
    "accepts": "takes on the target's position after a challenge (persuaded)",
    "maintains": "reaffirms its own earlier position against the target (not persuaded)",
}


def edges_path() -> Path:
    return config.TAG_DATA_DIR / "discourse_edges.csv"


def _unit_ids(df: pd.DataFrame) -> pd.Series:
    """Platform id of each row: comment_id for comments, thread_id for the submission."""
    return df["comment_id"].where(df["type"] == "comment", df["thread_id"])


def thread_tree(df: pd.DataFrame, thread_id) -> list[tuple[int, int]]:
    """Pre-order (row_id, depth) for one thread, children ordered by time."""
    t = df[df["thread_id"] == thread_id].copy()
    if t.empty:
        return []
    t["uid"] = _unit_ids(t)
    if "created_dt" in t.columns:
        t = t.sort_values("created_dt")
    children: dict = defaultdict(list)
    root = None
    for r in t.itertuples(index=False):
        if r.type == "submission":
            root = r
        else:
            children[r.parent_id].append(r)
    order: list[tuple[int, int]] = []
    if root is None:
        return []
    def walk(node, depth):
        order.append((int(node.row_id), depth))
        for c in children.get(node.uid, []):
            walk(c, depth + 1)
    walk(root, 0)
    seen = {rid for rid, _ in order}
    for r in t.itertuples(index=False):
        if int(r.row_id) not in seen:
            order.append((int(r.row_id), 1))
    return order


def descendants(df: pd.DataFrame, row_id: int) -> list[int]:
    """Row ids of every unit beneath `row_id` in its thread (not including it)."""
    row = df[df["row_id"] == row_id]
    if row.empty:
        return []
    row = row.iloc[0]
    tree = thread_tree(df, row["thread_id"])
    out, collecting, root_depth = [], False, None
    for rid, depth in tree:
        if rid == row_id:
            collecting, root_depth = True, depth
            continue
        if collecting:
            if depth <= root_depth:
                break
            out.append(rid)
    return out


def parent_row_id(df: pd.DataFrame, row_id: int):
    row = df[df["row_id"] == row_id]
    if row.empty or row.iloc[0]["type"] != "comment":
        return None
    r = row.iloc[0]
    t = df[df["thread_id"] == r["thread_id"]]
    uid = _unit_ids(t)
    hit = t[uid == r["parent_id"]]
    return int(hit.iloc[0]["row_id"]) if not hit.empty else None


def rank_threads(rows, df: pd.DataFrame, agg: str = "sum_top3") -> pd.DataFrame:
    """Aggregate unit hits (rank, idx, score, row) into a thread ranking."""
    if not rows:
        return pd.DataFrame(columns=["thread_id", "score", "n_hits", "best_row_id", "title", "n_units", "created_dt", "hit_row_ids"])
    recs = []
    for rank, idx, score, row in rows:
        recs.append({"thread_id": row.get("thread_id"), "row_id": int(row["row_id"]), "score": float(score) if score is not None else 0.0})
    hits = pd.DataFrame(recs)
    out = []
    for tid, g in hits.groupby("thread_id"):
        sc = g["score"].sort_values(ascending=False)
        if agg == "max":
            s = float(sc.iloc[0])
        elif agg == "mean":
            s = float(sc.mean())
        else:
            s = float(sc.head(3).sum())
        root = df[(df["thread_id"] == tid) & (df["type"] == "submission")]
        n_units = int((df["thread_id"] == tid).sum())
        out.append({"thread_id": tid, "score": round(s, 4), "n_hits": int(len(g)),
                    "best_row_id": int(g.sort_values("score", ascending=False).iloc[0]["row_id"]),
                    "title": str(root.iloc[0]["title"]) if not root.empty and "title" in root.columns else str(tid),
                    "n_units": n_units,
                    "created_dt": root.iloc[0]["created_dt"] if not root.empty and "created_dt" in root.columns else None,
                    "hit_row_ids": sorted(int(x) for x in g["row_id"])})
    return pd.DataFrame(out).sort_values("score", ascending=False).reset_index(drop=True)


def load_edges(path: Path | None = None) -> pd.DataFrame:
    from .store import read_log
    p = path or edges_path()
    if not Path(p).exists():
        return pd.DataFrame(columns=EDGE_COLS)
    df = read_log(p, EDGE_COLS)
    for c in ("src_row_id", "dst_row_id"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(-1).astype(int)
    for c in EDGE_COLS:
        if c not in df.columns:
            df[c] = "" if c != "action" else "assert"
    df["action"] = df["action"].fillna("assert").replace("", "assert")
    df["relation"] = df["relation"].replace(RELATION_ALIASES)
    return df


def current_edges(path: Path | None = None) -> pd.DataFrame:
    """Asserted edges minus later retractions, keyed by (src, dst, relation, user)."""
    df = load_edges(path)
    if df.empty:
        return df
    df = df.sort_values("timestamp")
    keep = {}
    for r in df.itertuples(index=False):
        key = (r.subreddit_key, r.corpus_path, int(r.src_row_id), int(r.dst_row_id), r.relation, r.user)
        if r.action == "retract":
            keep.pop(key, None)
        else:
            keep[key] = r
    return pd.DataFrame([k._asdict() for k in keep.values()], columns=EDGE_COLS) if keep else pd.DataFrame(columns=EDGE_COLS)


def code_relation(user: str, subreddit_key: str, corpus_path: str, src_row_id: int, dst_row_id: int, relation: str,
                  allowed: list[str], note: str = "", path: Path | None = None, action: str = "assert") -> tuple[bool, str]:
    """Record a discourse relation between two units. `allowed` comes from the schema."""
    if relation not in allowed:
        return False, f"'{relation}' is not a discourse relation in this schema."
    if int(src_row_id) == int(dst_row_id):
        return False, "A unit cannot stand in a discourse relation to itself."
    p = path or edges_path()
    row = {"timestamp": datetime.now(timezone.utc).isoformat(), "user": user or "anonymous", "subreddit_key": subreddit_key,
           "corpus_path": corpus_path, "src_row_id": int(src_row_id), "dst_row_id": int(dst_row_id), "relation": relation,
           "note": note or "", "action": action}
    from .store import append_log
    append_log(p, [row], EDGE_COLS)
    verb = "Recorded" if action == "assert" else "Removed"
    return True, f"{verb}: unit {src_row_id} {relation} unit {dst_row_id}."


def edges_for_thread(df: pd.DataFrame, thread_id, subreddit_key: str, corpus_path: str, path: Path | None = None) -> pd.DataFrame:
    e = current_edges(path)
    if e.empty:
        return e
    rows = set(df.loc[df["thread_id"] == thread_id, "row_id"].astype(int))
    return e[(e["subreddit_key"] == subreddit_key) & (e["corpus_path"] == corpus_path)
             & e["src_row_id"].astype(int).isin(rows)].reset_index(drop=True)


def coded_pairs(edges: pd.DataFrame, table: pd.DataFrame, relation: str | None, tags_src: set[str], tags_dst: set[str]) -> pd.DataFrame:
    """Coded discourse edges whose source carries a tag from tags_src (if given)
    and whose target carries a tag from tags_dst (if given)."""
    if edges.empty:
        return pd.DataFrame(columns=["src_row_id", "dst_row_id", "relation", "user", "src_tags", "dst_tags"])
    by_row = table.groupby("row_id")["tag_label"].agg(lambda s: set(s)) if not table.empty else pd.Series(dtype=object)
    rows = []
    for e in edges.itertuples(index=False):
        if relation and e.relation != relation:
            continue
        st_, dt_ = by_row.get(int(e.src_row_id), set()), by_row.get(int(e.dst_row_id), set())
        if tags_src and not (st_ & tags_src):
            continue
        if tags_dst and not (dt_ & tags_dst):
            continue
        rows.append({"src_row_id": int(e.src_row_id), "dst_row_id": int(e.dst_row_id), "relation": e.relation, "user": e.user,
                     "src_tags": ", ".join(sorted(st_)), "dst_tags": ", ".join(sorted(dt_))})
    return pd.DataFrame(rows, columns=["src_row_id", "dst_row_id", "relation", "user", "src_tags", "dst_tags"])


def expand_subtree_assignments(table: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """For counting: a 'subtree' assignment also counts for every descendant;
    'thread' counts for every unit of the thread. Inherited rows are flagged."""
    if table.empty or "carrier" not in table.columns:
        t = table.copy(); t["inherited"] = False; return t
    base = table.copy(); base["inherited"] = False
    extra = []
    for r in base[base["carrier"].isin(["subtree", "thread"])].itertuples(index=False):
        targets = descendants(df, int(r.row_id)) if r.carrier == "subtree" else \
                  [int(x) for x in df.loc[df["thread_id"] == df.loc[df["row_id"] == r.row_id, "thread_id"].iloc[0], "row_id"] if int(x) != int(r.row_id)]
        for rid in targets:
            d = r._asdict(); d["row_id"] = rid; d["inherited"] = True
            extra.append(d)
    if extra:
        base = pd.concat([base, pd.DataFrame(extra)], ignore_index=True)
    return base


# ------------------------------------------------------------------ thread finder
def thread_catalog(df: pd.DataFrame) -> pd.DataFrame:
    """One row per thread with the structural facts a finder filters on."""
    if df.empty or "thread_id" not in df.columns:
        return pd.DataFrame()
    g = df.groupby("thread_id")
    cat = pd.DataFrame({
        "n_units": g.size(),
        "n_comments": g.apply(lambda x: int((x["type"] == "comment").sum())),
        "max_depth": g["depth"].max() if "depth" in df.columns else 0,
        "n_authors": g["author"].nunique() if "author" in df.columns else 0,
        "created_dt": g["created_dt"].min() if "created_dt" in df.columns else pd.NaT,
        "mean_relevance": g["sim_ai"].mean().round(3) if "sim_ai" in df.columns else None,
    })
    roots = df[df["type"] == "submission"].set_index("thread_id")
    cat["title"] = roots["title"].reindex(cat.index).fillna("").astype(str)
    cat["root_row_id"] = roots["row_id"].reindex(cat.index)
    return cat.reset_index()


def find_threads(catalog: pd.DataFrame, df: pd.DataFrame, hits=None, *, date_range=None, min_comments=0,
                 max_comments=None, min_depth=0, min_authors=0, must_tags: set[str] | None = None,
                 assign_table: pd.DataFrame | None = None, min_hits=1, agg="sum_top3", sort="relevance", title_contains="") -> pd.DataFrame:
    """Combine a topic query (hits, optional) with structural, temporal and tag
    filters. min_hits and agg are the recall/precision pair."""
    cat = catalog.copy()
    if hits is not None:
        ranked = rank_threads(hits, df, agg=agg)
        if ranked.empty:
            return cat.iloc[0:0]
        cat = cat.merge(ranked[["thread_id", "score", "n_hits", "hit_row_ids", "best_row_id"]], on="thread_id", how="inner")
        cat = cat[cat["n_hits"] >= min_hits]
    else:
        cat["score"] = cat.get("mean_relevance", 0.0); cat["n_hits"] = 0; cat["hit_row_ids"] = [[] for _ in range(len(cat))]
    if date_range is not None and "created_dt" in cat.columns:
        lo, hi = date_range
        cat = cat[(cat["created_dt"].dt.date >= lo) & (cat["created_dt"].dt.date <= hi)]
    cat = cat[cat["n_comments"] >= min_comments]
    if max_comments:
        cat = cat[cat["n_comments"] <= max_comments]
    cat = cat[(cat["max_depth"] >= min_depth) & (cat["n_authors"] >= min_authors)]
    if title_contains.strip():
        cat = cat[cat["title"].str.contains(title_contains.strip(), case=False, na=False)]
    if must_tags and assign_table is not None and not assign_table.empty:
        tagged = assign_table[assign_table["tag_label"].isin(must_tags)].merge(df[["row_id", "thread_id"]], on="row_id", how="left")
        keep = set(tagged["thread_id"].dropna())
        cat = cat[cat["thread_id"].isin(keep)]
    if sort == "relevance" and hits is not None:
        cat = cat.sort_values(["score", "n_hits"], ascending=False)
    elif sort == "comments":
        cat = cat.sort_values("n_comments", ascending=False)
    elif sort == "depth":
        cat = cat.sort_values("max_depth", ascending=False)
    elif sort == "recency":
        cat = cat.sort_values("created_dt", ascending=False)
    elif sort == "oldest":
        cat = cat.sort_values("created_dt", ascending=True)
    elif sort == "relevance":
        cat = cat.sort_values("mean_relevance", ascending=False)
    return cat.reset_index(drop=True)
