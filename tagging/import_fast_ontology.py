#!/usr/bin/env python3
"""Import the FAST subset into the typed ontology and write it next to the
other tagging files (docs/ONTOLOGY.md §5).

    python tagging/import_fast_ontology.py

Reads  <TAG_DATA_DIR>/tags_vocab_cat.csv, tags_edges_cat.csv
Writes <TAG_DATA_DIR>/ontology_nodes.csv, ontology_edges.csv, and prints the
import report: how many FAST broader edges each rule typed, how many stayed
unclassified, and anything the constraint checker refused and why.
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tagsynapse import config
from tagsynapse.fast_import import import_fast


def main():
    t0 = time.time()
    vocab = pd.read_csv(config.TAG_VOCAB_PATH)
    edges = pd.read_csv(config.TAG_EDGES_CAT_PATH)
    onto, rep = import_fast(vocab, edges)
    print(rep.summary())
    nodes_path = config.TAG_DATA_DIR / "ontology_nodes.csv"
    edges_path = config.TAG_DATA_DIR / "ontology_edges.csv"
    queue_path = config.TAG_DATA_DIR / "ontology_unclassified_queue.csv"
    onto.nodes_df().to_csv(nodes_path, index=False)
    onto.edges_df().to_csv(edges_path, index=False)
    pd.DataFrame(rep.queue, columns=["src_id", "dst_id", "src_label", "dst_label"]).to_csv(queue_path, index=False)
    print(f"wrote {nodes_path}\nwrote {edges_path}\nwrote {queue_path}  ({len(rep.queue):,} edges for human / classifier typing)\n({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
