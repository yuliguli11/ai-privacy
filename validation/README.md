# Validation harness for Dotlet's training-data detection

Measures Dotlet's `mia` test on a model whose training data is known. It does
not change Dotlet; it calls Dotlet's code (pinned commit in `config.json`)
through `dotlet_adapter.py`.

## Status

**No real results yet.** Pythia-70m (`EleutherAI/pythia-70m`, revision
`a39f36b`) now downloads and runs through Dotlet's scoring code. The MIMIR
dataset (`iamgroot42/mimir`, revision `02500d3`) is gated: the Hugging Face
account must be approved by the dataset owners first. Set
`HF_HUB_DISABLE_XET=1` when downloading if `cas-server.xethub.hf.co` is not
reachable from your network.

What exists and is tested on made-up data:

| File | What it does |
|---|---|
| `dotlet_adapter.py` | The only file that touches Dotlet. Chunking, scores and the collection verdict all come from Dotlet's own functions and defaults. |
| `harness.py` | Blind baseline, reference loss / zlib / Min-K%, per-document metrics with a separate calibration split, collection trials. |
| `run_validation.py` | Turns labelled texts plus cached token probabilities into `results.json`. |
| `test_harness.py` | Checks the harness reports chance when there is no signal, finds a planted signal, and that the blind baseline catches a planted leak. |
| `config.json` | Seed, model name, Dotlet commit, collection sizes and counts, flag rule. |

Still to write, once Hugging Face is reachable: the dataset download
(MIMIR), the model scoring step (Pythia), the one-command `run.sh`, and
`REPORT.md`.

## Run the self-tests

```bash
git clone https://github.com/yuliguli11/dotlet /tmp/dotlet && git -C /tmp/dotlet fetch origin 7dff85bfcc9c78b6c40192361cad6278a055a0a5 && git -C /tmp/dotlet checkout FETCH_HEAD
```

```bash
pip install -r validation/requirements.txt
```

```bash
cd validation && PYTHONPATH=/tmp/dotlet/src:. python -m pytest -q test_harness.py
```
