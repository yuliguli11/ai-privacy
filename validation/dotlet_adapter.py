"""The only file that touches Dotlet's code.

Everything here calls Dotlet's own functions unchanged, with Dotlet's own
defaults (200-word chunks, Min-K% with k=20%, alpha=0.05, 10,000 permutations).
If Dotlet's internals change, this is the one file to update.
"""

from __future__ import annotations

from dotlet import mia
from dotlet.text import Chunk, Doc, chunk_docs

CHUNK_SIZE = 200  # `dotlet mia` CLI default (--chunk-size)
METHODS = mia.METHODS  # ("mink", "loss", "zlib"); "mink" is Dotlet's primary score
PRIMARY = "mink"


def to_chunks(doc_id: str, text: str) -> list[Chunk]:
    """Split one document the way `dotlet mia` does. May return [] for short texts."""
    return chunk_docs([Doc(name=doc_id, text=text)], CHUNK_SIZE)


def token_logprobs(texts: list[str], model_name: str) -> list[list[float]]:
    """Run the model through Dotlet's own scoring code (needs token probabilities)."""
    return mia.token_logprobs(texts, model_name)


def chunk_scores(text: str, logprobs: list[float]) -> dict[str, float]:
    """Dotlet's three per-chunk scores. Higher = looks more 'trained-on'."""
    return mia.scores_from_logprobs(text, logprobs)


def collection_test(candidates: list[Chunk], controls: list[Chunk], logprob_cache: dict[str, list[float]]) -> dict:
    """Dotlet's full `mia` decision for one collection against one control set.

    Calls `dotlet.mia.analyze` (the function behind the CLI) and feeds it cached
    token log-probabilities so the model is not re-run for every collection.
    Returns, per method: Dotlet's p-value (the larger of its two tests, which is
    what its verdict uses), its verdict level, and the AUC.
    """
    results = mia.analyze(
        candidates, controls, model_name="cached",
        logprob_fn=lambda texts, _model, _device: [logprob_cache[t] for t in texts],
    )
    out = {}
    for m, r in results.items():
        level = r.verdict.split()[0]  # "STRONG" | "SOME" | "NO"
        if level not in ("STRONG", "SOME", "NO"):
            raise RuntimeError(f"Unrecognised Dotlet verdict: {r.verdict!r}")
        out[m] = {"p": max(r.p_permutation, r.p_mann_whitney), "level": level, "auc": r.auc}
    return out
