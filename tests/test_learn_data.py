import numpy as np
import pandas as pd

from tagsynapse.learn import data as D
from tagsynapse.learn.features import lexical_pair_features


def test_lexical_pair_features():
    f = lexical_pair_features("Recurrent neural networks", "Neural networks")
    assert f[0] == 1.0 and f[1] == 1.0 and f[5] == 1.0
    g = lexical_pair_features("Ability--Testing", "Ability")
    assert g[3] == 1.0
    assert lexical_pair_features("Robots", "Machinery")[5] == 0.0


def _toy():
    nodes = pd.DataFrame({"node_id": ["a", "b", "c", "d", "g"], "label": ["AI", "Neural networks", "Recurrent neural networks", "AI ethics", "GPT-4"],
                          "node_type": ["class"] * 4 + ["individual"], "kind": [None] * 5, "provenance": ["fast"] * 4 + ["user:x"]})
    edges = pd.DataFrame([("b", "is_a", "a", "fast"), ("c", "is_a", "b", "fast"), ("d", "aspect_of", "a", "fast"),
                          ("g", "instance_of", "b", "user:x"), ("c", "broader_unclassified", "d", "fast")],
                         columns=["src_id", "relation", "dst_id", "provenance"])
    edges["layer"] = "shared"
    X = np.eye(5, dtype="float32")
    return nodes, edges, X


def test_training_pairs_classes_weights_and_negatives():
    nodes, edges, X = _toy()
    idx = D.node_index(nodes)
    pairs = D.training_pairs(nodes, edges, idx, X, hard_neg_k=2, seed=1)
    labels = pairs["label"].map(dict(enumerate(D.CLASSES)))
    assert set(labels) >= {"is_a", "aspect_of", "instance_of", "none"}
    assert "broader_unclassified" not in set(labels)
    assert (pairs.loc[labels == "instance_of", "weight"] == 3.0).all()
    neg = pairs[labels == "none"]
    assert len(neg) >= 4
    connected = {(idx["b"], idx["a"]), (idx["c"], idx["b"]), (idx["d"], idx["a"]), (idx["g"], idx["b"]), (idx["c"], idx["d"])}
    assert all((s, d) not in connected and (d, s) not in connected for s, d in zip(neg["src"], neg["dst"]))


def test_refusals_become_labelled_negatives():
    nodes, edges, X = _toy()
    idx = D.node_index(nodes)
    assertions = pd.DataFrame([{"src_id": "a", "dst_id": "g", "relation": "is_a", "accepted": False}])
    pairs = D.training_pairs(nodes, edges, idx, X, assertions, hard_neg_k=0, neg_per_pos=0)
    neg = pairs[(pairs["src"] == idx["a"]) & (pairs["dst"] == idx["g"])]
    assert len(neg) == 1 and neg.iloc[0]["label"] == D.CLASS_IDX["none"] and neg.iloc[0]["weight"] == 3.0


def test_message_edges_and_split():
    nodes, edges, X = _toy()
    idx = D.node_index(nodes)
    me = D.message_edges(edges, idx)
    assert set(me) == {"is_a", "aspect_of", "instance_of", "broader_unclassified"}
    pairs = D.training_pairs(nodes, edges, idx, X, hard_neg_k=0)
    tr, te = D.stratified_split(pairs, 0.5, seed=0)
    assert len(tr) + len(te) == len(pairs)


def test_active_classes_masks_rare_relations():
    pairs = pd.DataFrame({"label": [0] * 50 + [1] * 30 + [5] * 1, "src": 0, "dst": 1, "weight": 1.0})
    assert D.active_classes(pairs, min_support=20) == [0, 1]
