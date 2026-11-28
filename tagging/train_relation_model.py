#!/usr/bin/env python3
"""Train the relation-typing model (inductive R-GCN + pair head, g_phi) on the
typed ontology and the user's assertions; type the unclassified FAST queue.

    python tagging/train_relation_model.py              # ~minutes on a laptop CPU
    python tagging/train_relation_model.py --epochs 80 --holdout 0.15

Reads  <TAG_DATA_DIR>/ontology_nodes.csv, ontology_edges.csv, user_assertions.csv,
       ontology_unclassified_queue.csv
Writes <TAG_DATA_DIR>/relation_model.pt, node_embeddings.npy, node_index.csv,
       queue_predictions.csv, relation_model_report.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tagsynapse import config
from tagsynapse.learn import data as D
from tagsynapse.learn.features import encode_labels, lexical_pair_features


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--out", type=int, default=64)
    ap.add_argument("--min-support", type=int, default=20, help="examples a relation class needs before the model may predict it")
    args = ap.parse_args()
    import torch
    from tagsynapse.learn.rgcn import RelationModel, build_adjs, evaluate, train
    torch.manual_seed(config.SEED); np.random.seed(config.SEED)
    t0 = time.time()
    T = config.TAG_DATA_DIR

    # the live KB includes user-created nodes and task roots, which the import CSVs do not
    from tagsynapse import kb
    onto = kb.load_ontology()
    nodes = onto.nodes_df(); edges = onto.edges_df()
    assertions = pd.read_csv(config.USER_ASSERTIONS_PATH) if config.USER_ASSERTIONS_PATH.exists() else None
    print(f"[data] {len(nodes):,} nodes, {len(edges):,} edges, {0 if assertions is None else len(assertions)} user assertions")

    idx = D.node_index(nodes)
    print("[features] encoding labels ...")
    X = encode_labels(nodes["label"].astype(str).tolist(), config.EMBEDDING_MODEL_NAME)
    pairs = D.training_pairs(nodes, edges, idx, X, assertions)
    train_p, test_p = D.stratified_split(pairs, args.holdout, config.SEED)
    dist = pairs["label"].map(dict(enumerate(D.CLASSES))).value_counts().to_dict()
    print(f"[pairs] {len(pairs):,} total  {dist}")

    adjs = build_adjs(D.message_edges(edges, idx), len(nodes))
    Xt = torch.tensor(X)
    labels = nodes["label"].astype(str).tolist()
    lex = lambda p: torch.tensor(np.vstack([lexical_pair_features(labels[s], labels[d]) for s, d in zip(p["src"], p["dst"])]))
    active = D.active_classes(train_p, min_support=args.min_support)
    print(f"[classes] active: {[D.CLASSES[i] for i in active]}  (others masked until they have >= {args.min_support} examples)")
    train_p = train_p[train_p["label"].isin(active)].reset_index(drop=True)
    test_p = test_p[test_p["label"].isin(active)].reset_index(drop=True)
    counts = np.bincount(train_p["label"], minlength=len(D.CLASSES)).astype("float32")
    cw = np.where(counts > 0, counts.sum() / (len(D.CLASSES) * np.maximum(counts, 1)), 0.0)
    cw = torch.tensor(np.minimum(cw, 10.0), dtype=torch.float32)       # no class may dominate the loss

    model = RelationModel(X.shape[1], args.hidden, args.out)
    model.set_active_classes(active)
    print(f"[train] {len(train_p):,} pairs, {args.epochs} epochs")
    train(model, Xt, adjs, train_p, lex(train_p), epochs=args.epochs, class_weights=cw)
    model.eval()
    with torch.no_grad():
        H = model.encode(Xt, adjs)
    report = evaluate(model, H, test_p, lex(test_p))
    print(f"[eval] held-out accuracy {report['accuracy']:.3f}  macro-F1 {report['macro_f1']}")
    for c, v in report["per_class"].items():
        print(f"       {c:<14} n={v['support']:<6} P={v['precision']:.2f} R={v['recall']:.2f} F1={v['f1']:.2f}")

    qp = T / "ontology_unclassified_queue.csv"
    if qp.exists():
        q = pd.read_csv(qp)
        s = torch.tensor([idx.get(str(x), -1) for x in q["src_id"]]); d = torch.tensor([idx.get(str(x), -1) for x in q["dst_id"]])
        ok = (s >= 0) & (d >= 0)
        with torch.no_grad():
            probs = torch.softmax(model.pair_logits(H[s[ok]], H[d[ok]], lex(pd.DataFrame({"src": s[ok].numpy(), "dst": d[ok].numpy()}))), dim=1).numpy()
        q = q[ok.numpy()].copy()
        for ci, c in enumerate(D.CLASSES):
            q[f"p_{c}"] = probs[:, ci].round(3)
        # FAST already asserts a relation here, so type among relations; keep p_none as the 'no cue' signal
        rel_cols = [i for i in active if i != 0]
        P = probs[:, rel_cols]; P = P / np.maximum(P.sum(1, keepdims=True), 1e-9)
        q["predicted"] = [D.CLASSES[rel_cols[i]] for i in P.argmax(1)]
        q["prob"] = P.max(1).round(3)
        q["predicted_none_prob"] = probs[:, 0].round(3)
        q.to_csv(T / "queue_predictions.csv", index=False)
        print(f"[queue] {len(q):,} typed: " + ", ".join(f"{k} {v}" for k, v in q["predicted"].value_counts().items())
              + f"  (>=0.8 confidence: {(q['prob'] >= 0.8).sum():,})")

    torch.save({"state_dict": model.state_dict(), "cfg": model.cfg, "text_model": config.EMBEDDING_MODEL_NAME,
                "classes": D.CLASSES, "report": report}, T / "relation_model.pt")
    np.save(T / "node_embeddings.npy", H.numpy().astype("float32"))
    nodes[["node_id", "label", "node_type", "kind", "provenance"]].to_csv(T / "node_index.csv", index=False)
    (T / "relation_model_report.json").write_text(json.dumps({"report": report, "pairs": dist, "epochs": args.epochs}, indent=2))
    print(f"[done] wrote relation_model.pt, node_embeddings.npy, node_index.csv  ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
