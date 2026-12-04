"""Model-independent parts of the validation harness.

- reference_scores: independent re-implementation of loss, zlib and Min-K% Prob
- blind_baseline_scores: bag-of-words classifier that never sees the model
- doc_metrics: AUC and TPR at fixed FPR, thresholds set on a separate split
- collection_trials: Dotlet's collection-level verdict on many sampled collections

Convention everywhere: higher score = looks more like training data.
"""

from __future__ import annotations

import math
import zlib
from multiprocessing import Pool

import numpy as np
from scipy.stats import rankdata

FPRS = (0.01, 0.001)


# ------------------------------------------------------------ reference methods

def reference_scores(text: str, logprobs: list[float], k: float = 0.2) -> dict[str, float]:
    """Loss (Yeom 2018), zlib ratio (Carlini 2021), Min-K% Prob (Shi 2024, k=20%)."""
    lp = np.asarray(logprobs, dtype=float)
    if lp.size == 0:
        return {"ref_loss": math.nan, "ref_zlib": math.nan, "ref_mink": math.nan}
    mean_lp = float(lp.mean())
    lowest = np.sort(lp)[: max(1, int(lp.size * k))]
    return {
        "ref_loss": mean_lp,
        "ref_zlib": mean_lp / len(zlib.compress(text.encode("utf-8"))),
        "ref_mink": float(lowest.mean()),
    }


# ------------------------------------------------------------ blind baseline

def blind_baseline_scores(texts: list[str], labels: list[int], seed: int) -> np.ndarray:
    """Out-of-fold scores from a bag-of-words logistic regression.

    It sees only the texts and the member/non-member labels of the *other* folds;
    it never queries the model. Hyperparameters are fixed, not tuned. If this
    separates the groups, the dataset itself gives the answer away.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline

    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True),
        LogisticRegression(C=1.0, max_iter=2000),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return cross_val_predict(clf, texts, np.asarray(labels), cv=cv, method="decision_function")


# ------------------------------------------------------------ per-document metrics

def auc(pos, neg) -> float:
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if pos.size == 0 or neg.size == 0:
        return math.nan
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def doc_metrics(pos, neg, seed: int, n_boot: int = 1000, cal=None) -> dict:
    """AUC and TPR at 1% / 0.1% FPR.

    Thresholds are set on calibration never-seen documents only. If `cal` is
    given it is a separate calibration set and all of `neg` is used for testing;
    otherwise `neg` is split in half at random. AUC, TPR and the realised FPR are
    reported on the test never-seen documents plus all trained-on documents,
    which play no part in calibration.
    """
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    rng = np.random.default_rng(seed)
    if cal is None:
        perm = rng.permutation(neg.size)
        cal, test = neg[perm[: neg.size // 2]], neg[perm[neg.size // 2:]]
    else:
        cal, test = np.asarray(cal, float), neg
    boots = [auc(rng.choice(pos, pos.size), rng.choice(test, test.size)) for _ in range(n_boot)]
    out = {
        "n_members": int(pos.size), "n_nonmembers_calibration": int(cal.size), "n_nonmembers_test": int(test.size),
        "auc": auc(pos, test), "auc_ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
        "at_fpr": {},
    }
    for f in FPRS:
        thr = float(np.quantile(cal, 1 - f, method="higher"))
        tp, fp = int((pos > thr).sum()), int((test > thr).sum())
        out["at_fpr"][str(f)] = {
            "tpr": tp / pos.size, "tpr_ci": list(wilson(tp, pos.size)),
            "realised_fpr": fp / test.size, "false_positives": fp,
            # With fewer than 1/f calibration documents the target FPR cannot be
            # hit: the threshold is just the largest calibration score.
            "calibration_too_small": bool(cal.size * f < 1),
        }
    return out


# ------------------------------------------------------------ collection-level trials

_W: dict = {}


def _init(member_docs, nonmember_docs, cache):
    _W.update(mem=member_docs, non=nonmember_docs, cache=cache)


def _trial(args):
    from dotlet_adapter import collection_test

    kind, n, trial, seed = args
    rng = np.random.default_rng([seed, n, trial, 0 if kind == "null" else 1])
    non = rng.permutation(len(_W["non"]))
    controls = [_W["non"][i] for i in non[:n]]
    if kind == "null":  # candidates are also never-seen text: any flag is a false alarm
        cands = [_W["non"][i] for i in non[n: 2 * n]]
    else:
        cands = [_W["mem"][i] for i in rng.permutation(len(_W["mem"]))[:n]]
    flat = lambda docs: [c for d in docs for c in d]
    return {"kind": kind, "n": n, "trial": trial, **collection_test(flat(cands), flat(controls), _W["cache"])}


def collection_trials(member_docs, nonmember_docs, cache, sizes, n_trials, seed, workers=4) -> dict:
    """Run Dotlet's verdict on many collections.

    member_docs / nonmember_docs: one list of Dotlet chunks per document.
    'member' trials: n trained-on docs vs n never-seen controls (should be flagged).
    'null' trials:   n never-seen docs vs n *other* never-seen controls (should not).
    Collections are drawn at random without replacement inside a trial; across
    trials they overlap, because the pool of documents is limited.
    """
    jobs, skipped = [], {}
    for n in sizes:
        if len(nonmember_docs) < 2 * n or len(member_docs) < n:
            skipped[str(n)] = f"needs {2 * n} never-seen and {n} trained-on docs; have {len(nonmember_docs)} and {len(member_docs)}"
            continue
        for kind in ("null", "member"):
            jobs += [(kind, n, t, seed) for t in range(n_trials[str(n)])]
    with Pool(workers, initializer=_init, initargs=(member_docs, nonmember_docs, cache)) as pool:
        trials = pool.map(_trial, jobs, chunksize=1)
    return {"skipped": skipped, "trials": trials, "summary": summarise_trials(trials)}


def summarise_trials(trials) -> dict:
    from dotlet_adapter import METHODS

    out = {}
    for n in sorted({t["n"] for t in trials}):
        for kind in ("null", "member"):
            sel = [t for t in trials if t["n"] == n and t["kind"] == kind]
            for m in METHODS:
                strong = sum(t[m]["level"] == "STRONG" for t in sel)
                some = sum(t[m]["level"] in ("STRONG", "SOME") for t in sel)
                out[f"{n}/{kind}/{m}"] = {
                    "collections": len(sel),
                    "flagged_strong": strong, "flagged_strong_ci": list(wilson(strong, len(sel))),
                    "flagged_some_or_strong": some,
                    "median_p": float(np.median([t[m]["p"] for t in sel])),
                    "median_auc": float(np.median([t[m]["auc"] for t in sel])),
                }
    return out
