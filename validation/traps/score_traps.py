"""Step 1 of the copyright-trap validation: score every trap with CroissantLLM.

Ground truth comes from Meeus et al. (ICML 2024), "Copyright Traps for Large
Language Models": synthetic trap sequences were planted in CroissantLLM's
training data (members, label=1); twins made the same way were not
(non-members, label=0). An extra set of never-planted traps is used only for
calibrating thresholds and for false-alarm tests.

The model is run through Dotlet's own scoring code (dotlet.mia.token_logprobs,
via dotlet_adapter). Results are cached in results/trap_logprobs.json, so an
interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import dotlet_adapter as dotlet  # noqa: E402

CFG = json.loads((HERE / "config.json").read_text())
DATA, OUT = HERE / "data", HERE / "results"


def fetch(repo: str, rev: str, path: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, path, repo_type="dataset", revision=rev, local_dir=DATA / repo.split("/")[1]))


def as_chunk_text(text: str) -> str:
    """The exact string Dotlet feeds the model for a chunk: words joined by single spaces."""
    return " ".join(text.split())


def clean(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(text=d.text.map(as_chunk_text))


def load_sets() -> dict:
    """Returns {"splits": {(L, n_rep): DataFrame}, "extra": {L: DataFrame}}."""
    t, e = CFG["traps_dataset"], CFG["extra_nonmembers_dataset"]
    splits = {}
    for L in CFG["lengths"]:
        for r in CFG["repetitions"]:
            splits[(L, r)] = clean(pd.read_parquet(fetch(t["repo"], t["revision"], f"data/seq_len_{L}_n_rep_{r}-00000-of-00001.parquet")))
    extra = {}
    for L in CFG["lengths"]:
        d = clean(pd.read_parquet(fetch(e["repo"], e["revision"], f"data/seq_len_{L}-00000-of-00001.parquet")))
        idx = np.random.default_rng([CFG["seed"], L]).permutation(len(d))[: CFG["extra_per_length"]]
        extra[L] = d.iloc[np.sort(idx)].reset_index(drop=True)
    return {"splits": splits, "extra": extra}


def main():
    sets = load_sets()
    texts = sorted({t for d in sets["splits"].values() for t in d.text} | {t for d in sets["extra"].values() for t in d.text})
    OUT.mkdir(exist_ok=True)
    cache_path = OUT / "trap_logprobs.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [t for t in texts if t not in cache]
    print(f"{len(texts)} unique trap texts; {len(todo)} still to score with {CFG['model']}", flush=True)
    B = CFG["batch_size"]
    for i in range(0, len(todo), B):
        start = time.time()
        batch = todo[i: i + B]
        for t, lp in zip(batch, dotlet.token_logprobs(batch, CFG["model_path"] or CFG["model"])):
            cache[t] = lp
        cache_path.write_text(json.dumps(cache))
        print(f"  scored {min(i + B, len(todo))}/{len(todo)} ({time.time() - start:.0f}s for this batch)", flush=True)
    print(f"Wrote {cache_path}")


if __name__ == "__main__":
    main()
