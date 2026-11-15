"""Compute every result from (a) the labelled texts and (b) cached token log-probabilities.

Inputs
  --data      JSONL, one document per line:
              {"id": str, "source": str, "split": str, "label": 1 (trained-on) | 0 (never-seen), "text": str}
  --logprobs  JSON written by score_model.py: {chunk text: [token log-probabilities]}
Output
  results.json in --out (REPORT.md is written from it).
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from collections import defaultdict
from importlib import metadata
from pathlib import Path

import numpy as np

import dotlet_adapter as dotlet
import harness

HERE = Path(__file__).parent


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate_group(docs, cache, cfg, name):
    """All results for one group of documents (one source+split, or a pooled split)."""
    seed = cfg["seed"]
    kept, dropped_short, dropped_nan = [], 0, 0
    for d in docs:
        chunks = dotlet.to_chunks(d["id"], d["text"])
        if not chunks:  # Dotlet drops texts shorter than half a chunk (100 words)
            dropped_short += 1
            continue
        per_chunk = [{**dotlet.chunk_scores(c.text, cache[c.text]), **harness.reference_scores(c.text, cache[c.text])} for c in chunks]
        if any(math.isnan(v) for s in per_chunk for v in s.values()):
            dropped_nan += 1
            continue
        # A document's score is the mean over its chunks (Dotlet's `--unit document` rule).
        kept.append({**d, "chunks": chunks, "scores": {k: float(np.mean([s[k] for s in per_chunk])) for k in per_chunk[0]}})
    mem = [d for d in kept if d["label"] == 1]
    non = [d for d in kept if d["label"] == 0]
    out = {"name": name, "n_docs": len(docs), "dropped_too_short_for_dotlet": dropped_short, "dropped_no_tokens": dropped_nan,
           "chunks_per_doc_max": max((len(d["chunks"]) for d in kept), default=0), "methods": {}}
    if len(mem) < 20 or len(non) < 40:
        out["error"] = f"too few usable documents ({len(mem)} trained-on, {len(non)} never-seen)"
        return out

    blind = harness.blind_baseline_scores([d["text"] for d in kept], [d["label"] for d in kept], seed)
    for d, b in zip(kept, blind):
        d["scores"]["blind_baseline"] = float(b)
    for m in ["blind_baseline", *(f"dotlet_{k}" for k in dotlet.METHODS), "ref_loss", "ref_zlib", "ref_mink"]:
        key = m.removeprefix("dotlet_")
        out["methods"][m] = harness.doc_metrics([d["scores"][key] for d in mem], [d["scores"][key] for d in non], seed)

    out["collections"] = harness.collection_trials(
        [d["chunks"] for d in mem], [d["chunks"] for d in non], cache,
        cfg["collection_sizes"], cfg["collection_trials"], seed, cfg["workers"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--logprobs", required=True)
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--config", default=str(HERE / "config.json"))
    a = ap.parse_args(argv)
    cfg = json.loads(Path(a.config).read_text())
    docs = load(a.data)
    cache = json.loads(Path(a.logprobs).read_text())

    groups = defaultdict(list)
    for d in docs:
        groups[f"{d['split']} / {d['source']}"].append(d)
        groups[f"{d['split']} / ALL SOURCES POOLED"].append(d)
    results = {
        "config": cfg,
        "versions": {"python": platform.python_version(),
                     **{p: metadata.version(p) for p in ("numpy", "scipy", "scikit-learn")},
                     **{p: _ver(p) for p in ("torch", "transformers", "datasets")}},
        "groups": [evaluate_group(g, cache, cfg, name) for name, g in sorted(groups.items())],
    }
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "results.json").write_text(json.dumps(results, indent=1))
    print(f"Wrote {Path(a.out) / 'results.json'}")
    return results


def _ver(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "not installed"


if __name__ == "__main__":
    main()
