"""False-alarm check for `dotlet watermark verify` on a real model.

CroissantLLM was trained long before these keys existed, so it cannot have seen
any of their traps: every STRONG verdict here would be a false alarm. Keys are
derived from a fixed seed (reproducible; they are not secret). Needs the Dotlet
watermark branch on PYTHONPATH. Writes results/watermark_null.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import dotlet_adapter as dotlet  # noqa: E402
from dotlet import watermark as wm  # noqa: E402

N_KEYS, SEED = 10, 20261204
MODEL = "croissantllm/CroissantLLMBase"


def main():
    keys = [wm.WatermarkKey(hashlib.sha256(f"{SEED}/{i}".encode()).hexdigest(), 200, 60, "")
            for i in range(N_KEYS)]
    chunks = [wm.trap_chunks(k) for k in keys]
    texts = sorted({c.text for pub, sec in chunks for c in pub + sec})
    print(f"Scoring {len(texts)} traps from {N_KEYS} keys", flush=True)
    cache = dict(zip(texts, dotlet.token_logprobs(texts, MODEL)))
    rows = []
    for i, (pub, sec) in enumerate(chunks):
        r = dotlet.collection_test(pub, sec, cache)
        rows.append({"key": i, **r})
        print(i, {m: (v["level"], round(v["p"], 3), round(v["auc"], 3)) for m, v in r.items()}, flush=True)
    out = {"model": MODEL, "n_keys": N_KEYS, "traps_per_key": 200, "words_per_trap": 60, "seed": SEED,
           "strong_mink": sum(r["mink"]["level"] == "STRONG" for r in rows), "rows": rows}
    (HERE / "results" / "watermark_null.json").write_text(json.dumps(out, indent=1))
    print("STRONG (Min-K%) false alarms:", out["strong_mink"], "of", N_KEYS)


if __name__ == "__main__":
    main()
