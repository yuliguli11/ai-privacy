"""Step 2 of the copyright-trap validation: measure how well Dotlet's scores work.

Reads the cached CroissantLLM token log-probabilities from score_traps.py and
writes results/trap_results.json. Nothing is tuned: every setting comes from
config.json or from Dotlet's own defaults.

Per trap (one text at a time), for each of the 9 trap settings
(length 25/50/100 tokens x repeated 10/100/1000 times):
  * Dotlet's three scores (Min-K%, loss, zlib) via Dotlet's own function,
    applied to the whole trap. Dotlet's chunker would discard every trap,
    because it drops pieces shorter than 100 words.
  * AUC on 500 planted vs 500 never-planted traps.
  * TPR at 1% and 0.1% FPR. Thresholds come from a separate set of 2,000
    never-planted traps of the same length (the "extra non-members" release),
    never from the traps the results are reported on.
  * A blind baseline (bag-of-words logistic regression, out-of-fold) that never
    queries the model. Its thresholds come from half of the never-planted test
    traps, because it can only score texts from its own split out-of-fold.

Per collection (Dotlet's own yes/no verdict, dotlet.mia.analyze):
  * "planted" collections: n planted traps vs n never-planted controls taken
    from the extra set. Should be flagged.
  * "never-planted" collections: n never-planted test traps vs n controls from
    the extra set. Any flag is a false alarm. These do not depend on the number
    of repetitions, so they are run once per trap length.
  * A collection is flagged only on Dotlet's STRONG verdict for Min-K%.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent))
import dotlet_adapter as dotlet  # noqa: E402
import harness  # noqa: E402
from score_traps import CFG, OUT, load_sets  # noqa: E402

# Meeus et al. 2024, Table 2: AUC of each attack on CroissantLLM, same data.
PAPER = {
    (25, 10): (.508, .515, .515), (25, 100): (.520, .545, .524), (25, 1000): (.548, .539, .557),
    (50, 10): (.505, .543, .506), (50, 100): (.520, .515, .521), (50, 1000): (.562, .610, .627),
    (100, 10): (.529, .502, .552), (100, 100): (.562, .546, .639), (100, 1000): (.611, .599, .748),
}
METHODS = list(dotlet.METHODS)

_W: dict = {}


def _init(pools, cache):
    _W.update(pools=pools, cache=cache)


def _chunk(i: int, text: str):
    from dotlet.text import Chunk

    return Chunk(source=f"trap{i}", index=0, tokens=tuple(text.split()))


def _trial(job):
    kind, L, r, n, t = job
    rng = np.random.default_rng([CFG["seed"], L, r, n, t, 0 if kind == "never-planted" else 1])
    pools = _W["pools"]
    cand_pool = pools[("members", L, r)] if kind == "planted" else pools[("test_non", L)]
    cands = [cand_pool[i] for i in rng.permutation(len(cand_pool))[:n]]
    ctrl_pool = pools[("extra", L)]
    ctrls = [ctrl_pool[i] for i in rng.permutation(len(ctrl_pool))[:n]]
    res = dotlet.collection_test([_chunk(i, x) for i, x in enumerate(cands)],
                                 [_chunk(i + n, x) for i, x in enumerate(ctrls)], _W["cache"])
    return {"kind": kind, "length": L, "repetitions": r, "n": n, "trial": t, **res}


def main():
    sets = load_sets()
    cache = json.loads((OUT / "trap_logprobs.json").read_text())
    score = {t: dotlet.chunk_scores(t, cache[t]) for t in cache}
    seed = CFG["seed"]

    # Sanity check: Dotlet's scores equal the harness's independent re-implementation.
    worst = 0.0
    for t in list(cache)[:500]:
        ref = harness.reference_scores(t, cache[t])
        worst = max(worst, *(abs(score[t][m] - ref[f"ref_{m}"]) for m in METHODS))
    assert worst < 1e-9, worst

    per_trap = {}
    for (L, r), d in sets["splits"].items():
        mem, non = list(d.text[d.label == 1]), list(d.text[d.label == 0])
        cal = [t for t in sets["extra"][L].text if t not in set(non)]
        row = {"paper_auc": dict(zip(["loss", "mink", "ratio"], PAPER[(L, r)])),
               # Same text as a test trap once spacing is normalised: dropped from calibration.
               "calibration_traps_dropped_as_duplicates": len(sets["extra"][L]) - len(cal)}
        for m in METHODS:
            row[m] = harness.doc_metrics([score[t][m] for t in mem], [score[t][m] for t in non], seed,
                                         cal=[score[t][m] for t in cal])
        blind = harness.blind_baseline_scores(list(d.text), list(d.label), seed)
        lab = d.label.to_numpy()
        row["blind_baseline"] = harness.doc_metrics(blind[lab == 1], blind[lab == 0], seed)
        # Descriptive breakdown by the paper's perplexity bucket (0 = most predictable).
        row["mink_auc_by_perplexity_bucket"] = {
            int(b): harness.auc([score[t]["mink"] for t in g.text[g.label == 1]],
                                [score[t]["mink"] for t in g.text[g.label == 0]])
            for b, g in d.groupby("perplexity_bucket")
        }
        per_trap[f"L{L}_x{r}"] = row
        print(f"L{L} x{r}: " + "  ".join(f"{m} AUC {row[m]['auc']:.3f}" for m in METHODS)
              + f"  blind {row['blind_baseline']['auc']:.3f}", flush=True)

    pools = {}
    for (L, r), d in sets["splits"].items():
        pools[("members", L, r)] = list(d.text[d.label == 1])
        pools[("test_non", L)] = list(d.text[d.label == 0])
        pools[("extra", L)] = [t for t in sets["extra"][L].text if t not in set(pools[("test_non", L)])]
    jobs = []
    for n in CFG["collection_sizes"]:
        for t in range(CFG["collection_trials"]):
            for L in CFG["lengths"]:
                jobs.append(("never-planted", L, 0, n, t))
                jobs += [("planted", L, r, n, t) for r in CFG["repetitions"]]
    print(f"Running {len(jobs)} collection verdicts...", flush=True)
    with Pool(CFG["workers"], initializer=_init, initargs=(pools, cache)) as pool:
        trials = pool.map(_trial, jobs, chunksize=4)

    collections = {}
    for kind, L, r, n, _ in {(j[0], j[1], j[2], j[3], 0) for j in jobs}:
        sel = [x for x in trials if (x["kind"], x["length"], x["repetitions"], x["n"]) == (kind, L, r, n)]
        key = f"{kind}/L{L}" + (f"_x{r}" if kind == "planted" else "") + f"/n{n}"
        collections[key] = {}
        for m in METHODS:
            strong = sum(x[m]["level"] == "STRONG" for x in sel)
            collections[key][m] = {
                "collections": len(sel), "flagged_strong": strong,
                "flagged_strong_ci": list(harness.wilson(strong, len(sel))),
                "flagged_some_or_strong": sum(x[m]["level"] != "NO" for x in sel),
                "median_p": float(np.median([x[m]["p"] for x in sel])),
                "median_auc": float(np.median([x[m]["auc"] for x in sel])),
            }

    out = {"config": CFG, "max_abs_diff_dotlet_vs_reference": worst,
           "per_trap": per_trap, "collections": dict(sorted(collections.items())), "trials": trials}
    (OUT / "trap_results.json").write_text(json.dumps(out, indent=1))
    print("Wrote", OUT / "trap_results.json")


if __name__ == "__main__":
    main()
