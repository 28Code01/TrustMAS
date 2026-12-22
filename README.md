# TrustMAS
Trust-aware multi-agent LLM framework (SRM final-year major project).
Planner + 3 workers + code verifier + trust scorer, evaluated on GSM8K.

## Setup (Windows, PowerShell)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
ollama pull gemma2:2b
```
Runs 2-4B models on CPU (16 GB RAM, no NVIDIA GPU): fine for development,
about 10-20 s per question per model.

## Pipeline
Run from the project folder, in this order. Keep `--n` the same everywhere:
questions are shuffled with a fixed seed, so every model sees the same ones.

| Step | Command | Output |
|---|---|---|
| 1. Single-model baseline (chain of thought) | `python scripts\baseline.py --model qwen2.5:3b --n 100` | `results\baseline_<model>.csv` |
| 2. Majority vote over the 3 workers | `python scripts\majority_vote.py` | `results\majority_vote.csv` |
| 3. Code verifier (model writes Python, we run it) | `python scripts\verify.py --model qwen2.5:3b --n 100` | `results\verify_<model>.csv` |
| 4. Calibration data: steps 1 and 3 again with `--split train` | `... --split train` | `results\*_train.csv` |
| 5. Trust scorer: calibrate on train, evaluate on test | `python scripts\trust_eval.py` | `results\trust_eval.csv`, `results\trust_params.json` |
| Tuning (train only, test untouched) | `python scripts\trust_eval.py --cv 5 [--variant v2]` | printed |
| Re-ask step (train only while tuning) | `python scripts\reask_eval.py --split train --variant v2` | `results\reask_train_v2.csv` |

`verify.py --prompt v2` uses the improved code prompt; its files get a `_v2`
suffix, and every generated program is saved to `results\programs_*.jsonl`.

Run steps 1, 3 and 4 once per model (`qwen2.5:3b`, `llama3.2:3b`, `gemma2:2b`).
The trust scorer never sees test answers while calibrating.
Every script saves results as it goes, so a crash keeps finished work.

Tests: `python -m pytest -q tests`

## Docker
Only the app runs in Docker; Ollama keeps running on Windows (lighter on a
CPU-only laptop). The container reaches it at `host.docker.internal:11434`.
```
docker compose build
docker compose run --rm trustmas                     # run the tests
docker compose run --rm trustmas python scripts/trust_eval.py
```
Results are written to `results\` in this folder. If the container can't reach
Ollama, set a Windows user environment variable `OLLAMA_HOST=0.0.0.0` and
restart Ollama (by default it only listens to programs on this PC).

## Code layout
```
src/trustmas/
  data.py      GSM8K loader, answer extraction, scoring
  llm.py       Ollama client: ask() for chain of thought, ask_code() for Python
  vote.py      majority vote (non-trust baseline)
  verifier.py  extract + run model-written Python (guarded, isolated, time-limited)
  trust.py     per-worker trust calibration + evidence-weighted trust vote
  pipeline.py  solve(): the full loop for one question (workers -> verifier ->
               trust vote -> re-ask when the winner isn't code-verified)
  paths.py     result file names (_train / _v2 suffixes)
scripts/       baseline.py, majority_vote.py, verify.py, trust_eval.py, reask_eval.py
tests/         unit tests for voting, the verifier, trust scorer and pipeline
```

## Results so far (GSM8K test split, 100 questions)
| Method | Accuracy |
|---|---|
| qwen2.5:3b | 78% |
| llama3.2:3b | 78% |
| gemma2:2b | 65% |
| Majority vote (3 workers) | 80% |
| Verified-first rule | 81% |
| **TrustMAS trust vote** (code prompt v1, calibrated on 100 train questions) | **85%** |
| Oracle: any worker's answer or code right (upper bound) | 95% |

vs majority vote: trust fixed 6 questions, broke 1 (p = 0.13 on 100 questions,
not yet significant).

## Optimisation log (train split only; test untouched)
| Change | 5-fold CV on train |
|---|---|
| v1 setup | trust vote 93% (majority 90%, best single 93%) |
| v2 code prompt + verifier prints trailing `answer = ...` | 92% (more programs run: qwen 90->97%, gemma 91->96%) |
| + re-ask when winner not code-verified (v2) | 94% -> 94% (8 workers re-verified, 1 winner changed) |
| + re-ask with v1 prompt | 94% -> 95% (+1 question) |

(Re-ask rows calibrate and score on the same 100 train questions, so they
compare with/without re-ask, not with the CV rows.)

Train is near its ceiling (oracle 98-99%), so 100 train questions can't show
small gains. Next: more calibration questions (300) before further tuning.

## Next
- 300 train + 300 test questions for a significant final comparison
- Planner
- API, frontend, Docker test
