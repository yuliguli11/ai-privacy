"""Checks the harness itself on made-up data where the right answer is known.

These tests say nothing about Dotlet on real models. They only show that the
measuring instrument is not broken: it reports chance when there is no signal,
detects a planted signal, and the blind baseline catches a planted data leak.
"""

import json
import random

import numpy as np
import pytest

import dotlet_adapter as dotlet
import harness
import run_validation

VOCAB = [f"w{i}" for i in range(400)]


def make(tmp_path, n=260, shift=0.0, leak=False, seed=0):
    rng, nrng = random.Random(seed), np.random.default_rng(seed)
    docs, cache = [], {}
    for i in range(2 * n):
        label = i % 2
        words = [rng.choice(VOCAB) for _ in range(150)]
        if leak and label:
            words[::10] = ["leakword"] * len(words[::10])
        d = {"id": f"d{i}", "source": "synthetic", "split": "s", "label": label, "text": " ".join(words)}
        docs.append(d)
        for c in dotlet.to_chunks(d["id"], d["text"]):
            cache[c.text] = list(nrng.normal(-3 + shift * label, 1.0, 180))
    data, lps = tmp_path / "data.jsonl", tmp_path / "lp.json"
    data.write_text("\n".join(json.dumps(d) for d in docs))
    lps.write_text(json.dumps(cache))
    cfg = {"seed": 1, "collection_sizes": [100, 1000], "collection_trials": {"100": 8, "1000": 2}, "workers": 4}
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    res = run_validation.main(["--data", str(data), "--logprobs", str(lps), "--out", str(tmp_path), "--config", str(tmp_path / "cfg.json")])
    return res["groups"][0]


def test_no_signal_reads_as_chance(tmp_path):
    g = make(tmp_path)
    for m, r in g["methods"].items():
        assert 0.4 < r["auc"] < 0.6, m
    s = g["collections"]["summary"]
    assert s["100/null/mink"]["flagged_strong"] <= 1
    assert s["100/member/mink"]["flagged_strong"] <= 1
    assert "1000" in g["collections"]["skipped"]  # only 260 never-seen docs


def test_planted_signal_is_detected_and_blind_baseline_stays_blind(tmp_path):
    g = make(tmp_path, shift=0.15)
    assert g["methods"]["dotlet_loss"]["auc"] > 0.9
    assert 0.4 < g["methods"]["blind_baseline"]["auc"] < 0.6
    s = g["collections"]["summary"]
    assert s["100/member/loss"]["flagged_strong"] == 8
    assert s["100/null/loss"]["flagged_strong"] <= 1


def test_blind_baseline_catches_a_leak(tmp_path):
    g = make(tmp_path, leak=True)
    assert g["methods"]["blind_baseline"]["auc"] > 0.95


def test_reference_methods_agree_with_dotlet(tmp_path):
    g = make(tmp_path, shift=0.1)
    for k in ("loss", "zlib", "mink"):
        assert g["methods"][f"dotlet_{k}"]["auc"] == pytest.approx(g["methods"][f"ref_{k}"]["auc"], abs=1e-9)


def test_thresholds_come_from_calibration_half_only():
    rng = np.random.default_rng(0)
    r = harness.doc_metrics(rng.normal(0, 1, 5000), rng.normal(0, 1, 20000), seed=0)
    assert r["n_nonmembers_calibration"] == 10000
    assert abs(r["at_fpr"]["0.01"]["realised_fpr"] - 0.01) < 0.004
    assert not r["at_fpr"]["0.001"]["calibration_too_small"]
    assert harness.doc_metrics(rng.normal(0, 1, 100), rng.normal(0, 1, 1000), seed=0)["at_fpr"]["0.001"]["calibration_too_small"]
