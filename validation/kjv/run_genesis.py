"""Does Dotlet flag the King James Genesis as training data of CroissantLLM?

An illustration, not a validation: the KJV is one of the most-copied texts in
English, so almost any model has seen it many times. See README.md here.

Candidates: KJV Genesis (all 50 chapters), from the Hugging Face dataset
JDRJ/kjv-bible at a pinned revision.
Controls:   controls_new.txt, KJV-style passages written in Dec 2026 for this
test (after CroissantLLM was trained), so the model cannot have seen them.

Runs Dotlet's own `mia` test (200-word chunks, Min-K% primary, its verdict)
plus the blind baseline, and a false-alarm check that splits the controls in
two and compares them with each other. Writes results/genesis.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import dotlet_adapter as dotlet  # noqa: E402
import harness  # noqa: E402

SEED = 20261204
MODEL = "croissantllm/CroissantLLMBase"  # revision 47baabdf7ed66de1d33e159e62a5aa947c7e2553
KJV = {"repo": "JDRJ/kjv-bible", "revision": "cb912f460d23f440418907e80b9666a9cdc80bb3",
       "file": "data/train-00000-of-00001.parquet"}


def genesis_text() -> str:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(KJV["repo"], KJV["file"], repo_type="dataset", revision=KJV["revision"],
                        local_dir=HERE / "data")
    d = pd.read_parquet(p)
    d = d[d.Book.str.strip() == "Ge"].copy()  # drops the stray header row too
    d["c"], d["v"] = d.Chapter.astype(int), d.Verse.astype(int)
    d = d.sort_values(["c", "v"])
    assert d.c.nunique() == 50 and len(d) == 1533, (d.c.nunique(), len(d))
    return " ".join(t.strip().strip("'") for t in d.Text)


def main():
    gen = dotlet.to_chunks("Genesis", genesis_text())
    paras = [p for p in (HERE / "controls_new.txt").read_text().split("\n\n") if p.strip()]
    ctl = [c for i, p in enumerate(paras) for c in dotlet.to_chunks(f"control{i}", p)]
    print(f"{len(gen)} Genesis chunks, {len(ctl)} control chunks", flush=True)

    texts = [c.text for c in gen + ctl]
    cache = dict(zip(texts, dotlet.token_logprobs(texts, MODEL)))

    verdict = dotlet.collection_test(gen, ctl, cache)

    # False-alarm check: control passages vs other control passages (by passage, not by chunk).
    half = len(paras) // 2
    ctl_a = [c for c in ctl if int(c.source[7:]) < half]
    ctl_b = [c for c in ctl if int(c.source[7:]) >= half]
    null = dotlet.collection_test(ctl_a, ctl_b, cache)

    blind = harness.blind_baseline_scores(texts, [1] * len(gen) + [0] * len(ctl), SEED)
    blind_auc = harness.auc(blind[: len(gen)], blind[len(gen):])

    out = {
        "model": MODEL, "kjv_dataset": KJV, "seed": SEED,
        "n_genesis_chunks": len(gen), "n_control_chunks": len(ctl),
        "genesis_vs_controls": verdict,
        "controls_vs_controls": {"n_a": len(ctl_a), "n_b": len(ctl_b), **null},
        "blind_baseline_auc": blind_auc,
        "mean_scores": {m: {"genesis": float(np.mean([dotlet.chunk_scores(t, cache[t])[m] for t in texts[: len(gen)]])),
                            "controls": float(np.mean([dotlet.chunk_scores(t, cache[t])[m] for t in texts[len(gen):]]))}
                        for m in dotlet.METHODS},
    }
    (HERE.parent / "results").mkdir(exist_ok=True)
    (HERE.parent / "results" / "genesis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "kjv_dataset"}, indent=1))


if __name__ == "__main__":
    main()
