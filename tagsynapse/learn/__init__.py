"""Learning components. Everything that needs torch is imported lazily so the
rest of the package (and the test suite) runs without it.

    features   - node feature matrix (MiniLM label embeddings) + lexical pair cues
    data       - training pairs from the typed ontology: positives by relation,
                 user assertions and refusals, random + hard negatives
    rgcn       - inductive R-GCN encoder + relation-typing pair head (g_phi)
    scorer     - inference: proposals for a new label, typed, from saved weights
"""
