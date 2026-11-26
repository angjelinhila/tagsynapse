"""Minimal FAISS search service serving one or more named indexes.

Runs inside the faiss-service container (docker/faiss.Dockerfile) with no
dependency on the rest of the repo, so configuration comes from the
environment rather than tagsynapse.config:

    TAGSYNAPSE_FAISS_INDEXES   "name=/path/a.index,other=/path/b.index"
                               The first entry is the default. Each path is
                               inside the container (./faiss/index is mounted
                               read-only at /mnt/faiss_index).
    TAGSYNAPSE_FAISS_INDEX_PATH legacy single-index form; becomes "default=<path>".

    POST /search  {"vector": [...], "k": 5, "index": "name"}   index optional
                  -> {"indices": [[...]], "distances": [[...]], "index": "name"}
    GET  /indexes -> {"default": "...", "indexes": {"name": {"ntotal": n, "dim": d}}}

Only the indexes named here are loaded: the mounted dir may hold gigabytes of
historical indexes that must not all be read into a 2 GB box.
"""
import os
import time

import faiss
import numpy as np
from flask import Flask, request, jsonify

LEGACY_DEFAULT = "/mnt/faiss_index/artificial_filtered_output_faiss.index"


def _spec() -> list[tuple[str, str]]:
    spec = os.getenv("TAGSYNAPSE_FAISS_INDEXES", "").strip()
    if spec:
        pairs = []
        for item in spec.split(","):
            if not item.strip():
                continue
            name, _, path = item.partition("=")
            pairs.append((name.strip(), path.strip()))
        return pairs
    return [("default", os.getenv("TAGSYNAPSE_FAISS_INDEX_PATH", LEGACY_DEFAULT))]


INDEXES: dict[str, faiss.Index] = {}
DEFAULT_NAME = None
for name, path in _spec():
    while not os.path.exists(path):
        print(f"Waiting for FAISS index '{name}' at {path} ...", flush=True)
        time.sleep(2)
    print(f"Loading FAISS index '{name}' from {path} ...", flush=True)
    idx = faiss.read_index(path)
    INDEXES[name] = idx
    DEFAULT_NAME = DEFAULT_NAME or name
    print(f"  loaded: dim={idx.d} ntotal={idx.ntotal}", flush=True)

app = Flask(__name__)


@app.route("/indexes", methods=["GET"])
def indexes():
    return jsonify({
        "default": DEFAULT_NAME,
        "indexes": {n: {"ntotal": int(i.ntotal), "dim": int(i.d)} for n, i in INDEXES.items()},
    })


@app.route("/search", methods=["POST"])
def search():
    payload = request.get_json(force=True) or {}
    vec = payload.get("vector")
    k = int(payload.get("k", 5))
    name = payload.get("index") or DEFAULT_NAME

    if vec is None:
        return jsonify({"error": "Missing 'vector' in JSON body"}), 400
    index = INDEXES.get(name)
    if index is None:
        return jsonify({"error": f"Unknown index '{name}'", "available": list(INDEXES)}), 404

    q = np.array(vec, dtype="float32").reshape(1, -1)
    if q.shape[1] != index.d:
        return jsonify({"error": "Query vector has wrong dimension", "expected": index.d, "got": int(q.shape[1])}), 400

    distances, indices = index.search(q, k)
    return jsonify({"indices": indices.tolist(), "distances": distances.tolist(), "index": name})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
