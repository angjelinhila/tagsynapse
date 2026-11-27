#!/usr/bin/env python3
"""Build the full-comment / full-submission threads corpus + FAISS index.

Input : a units JSONL (one submission or comment per line) with
        thread_id / parent_id / depth / is_stub / text_source.
Output: <INDEX_DIR>/<name>_corpus.csv     one row per unit, doc_id = row index
        <INDEX_DIR>/<name>_threads.csv    one row per thread (for the tree view)
        <INDEX_DIR>/<name>_faiss.index    IndexIDMap2(IndexFlatIP), ids = doc_id,
                                          stubs excluded

Every unit passes through tagsynapse.clean: junk (bots, dead, too short,
gibberish) is demoted to a structural stub with `stub_reason` recorded, never
deleted; `text` is the lightly cleaned display text and `text_clean` the
aggressive version used for embedding and tagging.

Units are embedded body-only (no thread-title prefix: on short comments the
title dominated the vector and pulled off-topic replies into results). Live
units shorter than INDEX_MIN_CHARS stay in the corpus, visible in their
thread and taggable, but are not retrieval targets (`in_index` = False).

If --relevance-seed points at the old filtered-propositions JSONL, each unit
also gets `sim_ai`: cosine to the centroid of the top-scoring propositions,
the same notion of "on-topic for this project" the old corpus was filtered
by. The app exposes it as a minimum-relevance slider.

The schema is a superset of the propositions corpus, so the existing app
loads it unchanged.

    python retrieval/build_thread_corpus.py units.jsonl --name artificial_threads
"""
import argparse
import json
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tagsynapse import config
from tagsynapse.clean import clean_unit

INDEX_MIN_CHARS = 60      # live units shorter than this are taggable but not searchable
RELEVANCE_SEED_TOP_N = 3000


def load_units(path: Path, subreddit: str) -> pd.DataFrame:
    rows = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        u = json.loads(line)
        is_sub = u["unit_type"] == "submission"
        title = u.get("title") or ""
        body = u.get("text") or ""
        display, clean, reason = clean_unit(body, u.get("author"), u["unit_type"])
        if u.get("is_stub") and reason is None:
            reason = "dead"
        if is_sub:
            display = f"{title}\n\n{display}".strip()
            clean = f"{title}\n\n{clean}".strip()
        rows.append({
            "subreddit": subreddit,
            "type": u["unit_type"],
            "author": u.get("author") or "[unknown]",
            "created_utc": u.get("created_utc"),
            "score": u.get("score"),
            "submission_id": u["thread_id"],
            "comment_id": None if is_sub else u["unit_id"],
            "parent_id": u.get("parent_id"),
            "thread_id": u["thread_id"],
            "depth": u.get("depth", 0),
            "is_stub": reason is not None,
            "stub_reason": reason or "",
            "text_source": u.get("text_source", "raw"),
            "title": title,
            "text": display,
            "text_clean": clean,
            "url": u.get("url"),
            "domain": u.get("domain"),
            "permalink": u.get("permalink"),
        })
    df = pd.DataFrame(rows)
    df.insert(0, "doc_id", np.arange(len(df), dtype="int32"))
    df["text_len"] = df["text"].str.len().astype("int32")
    # recompute live-descendant counts after cleaning (cleaning can create new stubs)
    live = ~df["is_stub"]
    df["n_live_descendants"] = 0
    parent_of = dict(zip(df["comment_id"].fillna(df["thread_id"]), df["parent_id"]))
    counts = {}
    for cid, is_live in zip(df["comment_id"].fillna(df["thread_id"]), live):
        if not is_live:
            continue
        p = parent_of.get(cid)
        while p is not None and not (isinstance(p, float) and np.isnan(p)):
            counts[p] = counts.get(p, 0) + 1
            p = parent_of.get(p)
    key = df["comment_id"].fillna(df["thread_id"])
    df["n_live_descendants"] = key.map(counts).fillna(0).astype("int32")
    return df


def relevance_centroid(seed_jsonl: Path, model: SentenceTransformer) -> np.ndarray:
    """Unit vector pointing at 'AI-relevant' in embedding space, built from the
    highest-sim_ai propositions of the old filtered corpus."""
    rows = []
    for line in open(seed_jsonl, encoding="utf-8", errors="replace"):
        if not line.strip():
            continue
        o = json.loads(line)
        t = o.get("proposition") or o.get("text") or ""
        if t and o.get("sim_ai") is not None:
            rows.append((float(o["sim_ai"]), t))
    rows.sort(reverse=True)
    seed = [t for _, t in rows[:RELEVANCE_SEED_TOP_N]]
    print(f"[relevance] {len(rows):,} propositions in seed file; using top {len(seed):,} by sim_ai "
          f"(min sim_ai {rows[len(seed)-1][0]:.3f})")
    e = model.encode(seed, batch_size=256, convert_to_numpy=True, normalize_embeddings=True)
    c = e.mean(axis=0)
    return (c / np.linalg.norm(c)).astype("float32")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("units_jsonl")
    ap.add_argument("--name", default="artificial_threads")
    ap.add_argument("--subreddit", default="artificial")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--relevance-seed", default=None,
                    help="old filtered-propositions JSONL with sim_ai; enables the per-unit sim_ai column")
    args = ap.parse_args()

    out = config.INDEX_DIR
    out.mkdir(parents=True, exist_ok=True)

    df = load_units(Path(args.units_jsonl), args.subreddit)
    reasons = df.loc[df["is_stub"], "stub_reason"].value_counts().to_dict()
    print(f"[{args.name}] {len(df):,} units, {df['thread_id'].nunique():,} threads, "
          f"{int(df['is_stub'].sum()):,} stubs {reasons}")

    live = df[~df["is_stub"]]
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    print(f"[{args.name}] embedding {len(live):,} live units (body only) with {config.EMBEDDING_MODEL_NAME} ...")
    emb = model.encode(live["text_clean"].tolist(), batch_size=args.batch_size, show_progress_bar=True,
                       convert_to_numpy=True, normalize_embeddings=True).astype("float32")

    # relevance: cosine to the AI centroid, for every live unit (searchable or not)
    df["sim_ai"] = np.nan
    if args.relevance_seed:
        centroid = relevance_centroid(Path(args.relevance_seed), model)
        df.loc[live.index, "sim_ai"] = (emb @ centroid).round(4)
        q = df.loc[live.index, "sim_ai"].quantile([.1, .5, .9]).round(3).tolist()
        print(f"[{args.name}] sim_ai quantiles p10/p50/p90 = {q}")

    # searchable = live and long enough to carry a claim
    df["in_index"] = (~df["is_stub"]) & (df["text_clean"].str.len() >= INDEX_MIN_CHARS) | (df["type"] == "submission") & (~df["is_stub"])
    mask = df.loc[live.index, "in_index"].to_numpy()
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(emb.shape[1]))
    index.add_with_ids(emb[mask], live["doc_id"].to_numpy()[mask].astype("int64"))
    print(f"[{args.name}] indexed {int(mask.sum()):,} of {len(live):,} live units (floor {INDEX_MIN_CHARS} chars)")
    np.save(out / f"{args.name}_embeddings.npy", emb)

    roots = df[df["type"] == "submission"]
    threads = roots[["thread_id", "doc_id", "title", "author", "created_utc", "score", "domain",
                     "permalink", "n_live_descendants", "text_source"]].rename(
        columns={"doc_id": "root_doc_id", "n_live_descendants": "n_live_comments"})
    threads["max_depth"] = df.groupby("thread_id")["depth"].max().reindex(threads["thread_id"]).to_numpy()
    threads["n_units"] = df.groupby("thread_id").size().reindex(threads["thread_id"]).to_numpy()

    corpus_csv, threads_csv, index_path = (out / f"{args.name}_corpus.csv",
                                           out / f"{args.name}_threads.csv",
                                           out / f"{args.name}_faiss.index")
    df.to_csv(corpus_csv, index=False)
    threads.to_csv(threads_csv, index=False)
    faiss.write_index(index, str(index_path))
    for p in (corpus_csv, threads_csv, index_path, out / f"{args.name}_embeddings.npy"):
        print(f"[{args.name}] wrote {p}  ({p.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
