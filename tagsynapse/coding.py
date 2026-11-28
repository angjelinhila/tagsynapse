"""Coding workbench: sort, count and collocate tag assignments.

Everything here is pandas over the assignment log joined to the corpus, so a
"coding table" is one row per (unit, tag) with who tagged it, when, in which
community and thread, on what kind of unit, under which task kind. The
functions below are the retrieval / aggregation layer the Coding tab exposes:

  coding_table()      the joined table
  counts_by()         tag frequencies by user / community / thread / kind
  cooccurrence()      tags that occur together, at unit, thread or author level
  collocate()         units or threads carrying tags from set A *and* set B
  reply_pairs()       structural collocation: tag A on a unit, tag B on a reply to it
  expand_tags()       "any kind of X": a tag plus everything beneath it in the ontology
"""
from __future__ import annotations

from itertools import combinations
import math

import pandas as pd

LEVEL_KEY = {"unit": "row_id", "thread": "thread_id", "author": "author", "user": "user"}


def expand_tags(onto, labels: list[str], *, resolve) -> set[str]:
    """Labels plus the labels of everything hierarchically beneath them
    (subclasses, instances, versions). `resolve` is kb.resolve."""
    out = set(labels)
    if onto is None:
        return out
    for lab in labels:
        nid = resolve(onto, lab)
        if nid is None:
            continue
        out.add(onto.nodes[nid].label)
        if str(onto.nodes[nid].node_type) == "class":
            for d in onto.reachable(nid):
                out.add(onto.nodes[d].label)
    return out


def coding_table(assign_df: pd.DataFrame, corpus_df: pd.DataFrame, subreddit_key: str, corpus_path: str,
                 onto=None, resolve=None) -> pd.DataFrame:
    """One row per (unit, tag) for this corpus, joined to the unit's metadata."""
    a = assign_df[(assign_df["subreddit_key"] == subreddit_key) & (assign_df["corpus_path"] == corpus_path)].copy()
    if a.empty:
        return pd.DataFrame(columns=["row_id", "tag_label", "user", "timestamp", "subreddit", "thread_id", "author",
                                     "created_dt", "type", "depth", "parent_id", "comment_id", "kind"])
    cols = [c for c in ["row_id", "thread_id", "author", "created_dt", "type", "depth", "parent_id", "comment_id", "subreddit", "title"]
            if c in corpus_df.columns]
    t = a.merge(corpus_df[cols], on="row_id", how="left")
    if "subreddit" not in t.columns:
        t["subreddit"] = subreddit_key
    if "thread_id" not in t.columns:
        t["thread_id"] = t["row_id"]
    t["kind"] = None
    if onto is not None and resolve is not None:
        kinds = {}
        for lab in t["tag_label"].unique():
            nid = resolve(onto, lab)
            kinds[lab] = onto.nodes[nid].kind if nid else None
        t["kind"] = t["tag_label"].map(kinds)
    return t


def counts_by(table: pd.DataFrame, by: str) -> pd.DataFrame:
    """Tag frequency pivot. by in {user, subreddit, thread_id, author, kind, type}."""
    if table.empty:
        return pd.DataFrame()
    col = {"community": "subreddit", "thread": "thread_id"}.get(by, by)
    if col not in table.columns:
        return pd.DataFrame()
    piv = pd.crosstab(table["tag_label"], table[col].fillna("(none)"))
    piv["total"] = piv.sum(axis=1)
    return piv.sort_values("total", ascending=False)


def cooccurrence(table: pd.DataFrame, level: str = "unit", min_count: int = 1) -> pd.DataFrame:
    """Pairs of tags that co-occur within the same unit / thread / author,
    with counts, Jaccard and PMI. `level` in LEVEL_KEY."""
    key = LEVEL_KEY.get(level, "row_id")
    if table.empty or key not in table.columns:
        return pd.DataFrame(columns=["tag_a", "tag_b", "n_ab", "n_a", "n_b", "jaccard", "pmi"])
    groups = table.dropna(subset=[key]).groupby(key)["tag_label"].agg(lambda s: set(s))
    n_groups = len(groups)
    counts: dict[str, int] = {}
    pairs: dict[tuple[str, str], int] = {}
    for tags in groups:
        for t in tags:
            counts[t] = counts.get(t, 0) + 1
        for a, b in combinations(sorted(tags), 2):
            pairs[(a, b)] = pairs.get((a, b), 0) + 1
    rows = []
    for (a, b), n in pairs.items():
        if n < min_count:
            continue
        na, nb = counts[a], counts[b]
        union = na + nb - n
        rows.append({"tag_a": a, "tag_b": b, "n_ab": n, "n_a": na, "n_b": nb,
                     "jaccard": n / union if union else 0.0,
                     "pmi": math.log((n * n_groups) / (na * nb)) if n and na and nb and n_groups else 0.0})
    return pd.DataFrame(rows, columns=["tag_a", "tag_b", "n_ab", "n_a", "n_b", "jaccard", "pmi"]).sort_values(
        ["n_ab", "jaccard"], ascending=False).reset_index(drop=True)


def collocate(table: pd.DataFrame, tags_a: set[str], tags_b: set[str], level: str = "unit") -> pd.DataFrame:
    """Units / threads / authors carrying at least one tag from A and one from B.
    With tags_b empty: everything carrying a tag from A. Returns one row per
    group key with the matching tags from each set."""
    key = LEVEL_KEY.get(level, "row_id")
    if table.empty or key not in table.columns:
        return pd.DataFrame(columns=[key, "tags_a", "tags_b"])
    g = table.dropna(subset=[key]).groupby(key)["tag_label"].agg(lambda s: set(s))
    rows = []
    for k, tags in g.items():
        ia, ib = tags & set(tags_a), tags & set(tags_b)
        if ia and (ib or not tags_b):
            rows.append({key: k, "tags_a": ", ".join(sorted(ia)), "tags_b": ", ".join(sorted(ib))})
    return pd.DataFrame(rows, columns=[key, "tags_a", "tags_b"])


def reply_pairs(table: pd.DataFrame, corpus_df: pd.DataFrame, tags_parent: set[str], tags_child: set[str]) -> pd.DataFrame:
    """Structural collocation in a threaded corpus: a unit tagged from
    `tags_parent` whose *direct reply* is tagged from `tags_child`
    (claim -> counter-claim). Returns (parent_row_id, child_row_id, tags)."""
    need = {"parent_id", "comment_id", "thread_id", "type"}
    if table.empty or not need <= set(corpus_df.columns):
        return pd.DataFrame(columns=["parent_row_id", "child_row_id", "parent_tags", "child_tags", "thread_id"])
    by_row = table.groupby("row_id")["tag_label"].agg(lambda s: set(s))
    c = corpus_df[["row_id", "parent_id", "comment_id", "thread_id", "type"]].copy()
    c["unit_id"] = c["comment_id"].where(c["type"] == "comment", c["thread_id"])
    id_to_row = dict(zip(c["unit_id"], c["row_id"]))
    rows = []
    for child in c[c["type"] == "comment"].itertuples(index=False):
        if child.row_id not in by_row:
            continue
        ct = by_row[child.row_id] & set(tags_child)
        if not ct:
            continue
        prow = id_to_row.get(child.parent_id)
        if prow is None or prow not in by_row:
            continue
        pt = by_row[prow] & set(tags_parent)
        if pt:
            rows.append({"parent_row_id": int(prow), "child_row_id": int(child.row_id),
                         "parent_tags": ", ".join(sorted(pt)), "child_tags": ", ".join(sorted(ct)), "thread_id": child.thread_id})
    return pd.DataFrame(rows, columns=["parent_row_id", "child_row_id", "parent_tags", "child_tags", "thread_id"])


def _alpha_nominal(units: list[list[str]]) -> float | None:
    """Krippendorff's alpha, nominal, for a list of units each with >= 2 coder values."""
    from collections import Counter
    units = [u for u in units if len(u) >= 2]
    if not units:
        return None
    n_total = sum(len(u) for u in units)
    counts = Counter(v for u in units for v in u)
    if len(counts) < 2:
        return 1.0
    Do = 0.0
    for u in units:
        m = len(u); c = Counter(u)
        disagree = m * m - sum(k * k for k in c.values())
        Do += disagree / (m - 1)
    Do /= n_total
    De = (n_total * n_total - sum(k * k for k in counts.values())) / (n_total - 1) / n_total
    return 1.0 - Do / De if De > 0 else None


def agreement(table: pd.DataFrame, kind_exclusive: dict[str, bool]) -> pd.DataFrame:
    """Inter-coder agreement per kind over units coded by >= 2 coders.
    Exclusive kinds: Krippendorff's alpha (nominal) over the one tag each coder
    chose. Non-exclusive kinds: mean pairwise Jaccard over coders' tag sets.
    Returns rows: kind, measure, value, n_units, n_coders."""
    rows = []
    if table.empty or "kind" not in table.columns:
        return pd.DataFrame(columns=["kind", "measure", "value", "n_units", "n_coders"])
    for kind, grp in table.dropna(subset=["kind"]).groupby("kind"):
        per_unit = grp.groupby(["row_id", "user"])["tag_label"].agg(lambda s: set(s))
        units = {}
        for (rid, user), tags in per_unit.items():
            units.setdefault(rid, {})[user] = tags
        multi = {rid: cs for rid, cs in units.items() if len(cs) >= 2}
        if not multi:
            rows.append({"kind": kind, "measure": "alpha" if kind_exclusive.get(kind) else "jaccard", "value": None,
                         "n_units": 0, "n_coders": int(grp["user"].nunique())})
            continue
        if kind_exclusive.get(kind):
            vals = [[sorted(t)[0] for t in cs.values() if t] for cs in multi.values()]
            a = _alpha_nominal(vals)
            rows.append({"kind": kind, "measure": "alpha", "value": None if a is None else round(a, 3),
                         "n_units": len(multi), "n_coders": int(grp["user"].nunique())})
        else:
            js = []
            for cs in multi.values():
                sets = list(cs.values())
                for i in range(len(sets)):
                    for j in range(i + 1, len(sets)):
                        u = sets[i] | sets[j]
                        js.append(len(sets[i] & sets[j]) / len(u) if u else 1.0)
            rows.append({"kind": kind, "measure": "jaccard", "value": round(sum(js) / len(js), 3) if js else None,
                         "n_units": len(multi), "n_coders": int(grp["user"].nunique())})
    return pd.DataFrame(rows, columns=["kind", "measure", "value", "n_units", "n_coders"])
