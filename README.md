# TrustMAS
Trust-aware multi-agent LLM framework (SRM final-year major project).
3 workers + code verifier + trust scorer, evaluated on GSM8K. A planner was also
built and tested, but it lowered accuracy, so it is off by default
([results](#planner-experiment-first-100-train-questions)).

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
| 6. Final comparison, 300 train + 300 test | `python scripts\final_eval.py --n 300` | printed, `results\trust_params_v2.json` |
| Tuning (train only, test untouched) | `python scripts\trust_eval.py --cv 5 [--variant v2]` | printed |
| Re-ask step (train only while tuning) | `python scripts\reask_eval.py --split train --variant v2` | `results\reask_train_v2.csv` |
| Planner check (train only) | `python scripts\planner_eval.py --n 100` | `results\verify_<model>_train_v2_plan.csv` |

`verify.py --prompt v2` uses the improved code prompt; its files get a `_v2`
suffix, and every generated program is saved to `results\programs_*.jsonl`.

Run steps 1, 3 and 4 once per model (`qwen2.5:3b`, `llama3.2:3b`, `gemma2:2b`).
The trust scorer never sees test answers while calibrating.
Every script saves results as it goes, so a crash keeps finished work. Add
`--resume` to `baseline.py` or `verify.py` to continue from the saved rows.

Step 6 needs steps 1, 3 and 4 with `--n 300`, and `--prompt v2` for `verify.py`.
It refuses to run on incomplete data.

Tests: `python -m pytest -q tests`

## API
Needs Ollama running and `results\trust_params_v2.json` (written by step 6).
```
python -m uvicorn trustmas.api:app --app-dir src --host 127.0.0.1 --port 8000
```
- `GET /health`: is the server up, and is it busy
- `POST /solve` with `{"question": "..."}`: answer, trust ranking, each worker's
  answer and program. One question at a time, about 50 s on CPU.
- `POST /solve/stream`: the same, but sends one JSON line as each step finishes

Keep it on `127.0.0.1`: it runs model-written code on this PC.

## Frontend (React + Vite)
Needs Node.js. Install once:
```
cd frontend
npm install
```
Then, with the API running in another terminal:
```
npm run dev
```
Open http://localhost:5173. The page forwards `/api` calls to the API on port 8000
and shows each model's work live. Until you ask something it shows a saved real run
(`frontend/src/example.json`).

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

Tested with Docker Desktop (WSL 2) on Windows 11: all tests pass, `final_eval.py`
gives the same final results as outside Docker, and the container reaches Ollama
without the `OLLAMA_HOST` change. The React page is not part of the image.

Careful: `baseline.py` without `--resume` overwrites the saved
`results\baseline_<model>.csv`, in Docker too.

## Code layout
```
src/trustmas/
  data.py      GSM8K loader, answer extraction, scoring
  llm.py       Ollama client: ask() for chain of thought, ask_code() for Python
  vote.py      majority vote (non-trust baseline)
  verifier.py  extract + run model-written Python (guarded, isolated, time-limited)
  trust.py     per-worker trust calibration + evidence-weighted trust vote
  pipeline.py  solve(): the full loop for one question (workers -> verifier ->
               trust vote -> re-ask when the winner isn't code-verified); optional planner first
  api.py       FastAPI backend: /health and /solve
  resume.py    reads saved rows so interrupted runs can continue
  paths.py     result file names (_train / _v2 suffixes)
frontend/      React page: question, answer, each model's check, trust scores
scripts/       baseline.py, majority_vote.py, verify.py, trust_eval.py, reask_eval.py,
               final_eval.py, planner_eval.py
tests/         unit tests for voting, the verifier, trust scorer, pipeline, resume, final
               evaluation and API
```

## Final results (GSM8K test split, 300 questions)
Code prompt v2, trust calibrated on 300 train questions, no re-ask step. The
evaluation script was written before these results existed. The first 100 test
questions were seen during development, so the 200 new ones are also shown alone.

| Method | All 300 (95% CI) | New 200 (95% CI) |
|---|---|---|
| qwen2.5:3b | 80.7% (75.8-84.7) | 82.0% (76.1-86.7) |
| llama3.2:3b (best single model on train) | 77.0% (71.9-81.4) | 76.5% (70.2-81.8) |
| gemma2:2b | 64.3% (58.8-69.5) | 63.5% (56.6-69.9) |
| Majority vote | 83.3% (78.7-87.1) | 85.0% (79.4-89.3) |
| Verified-first rule | 85.3% (80.9-88.9) | 87.5% (82.2-91.4) |
| **TrustMAS trust vote** | **85.0%** (80.5-88.6) | **86.5%** (81.1-90.6) |

McNemar exact test on all 300:
- vs majority vote: fixed 11, broke 6, p = 0.33. **Not significant.**
- vs llama3.2:3b: fixed 27, broke 3, p < 0.001. Significant.

The simple verified-first rule does as well as the learned trust scores, so the
code check, not the calibration, appears to be the useful part.

## Earlier results (development, first 100 test questions)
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

## Optimisation log (first 100 train questions; test untouched)
| Change | 5-fold CV on train |
|---|---|
| v1 setup | trust vote 93% (majority 90%, best single 93%) |
| v2 code prompt + verifier prints trailing `answer = ...` | 92% (more programs run: qwen 90->97%, gemma 91->96%) |
| + re-ask when winner not code-verified (v2) | 94% -> 94% (8 workers re-verified, 1 winner changed) |
| + re-ask with v1 prompt | 94% -> 95% (+1 question) |

(Re-ask rows calibrate and score on the same 100 train questions, so they
compare with/without re-ask, not with the CV rows.)

Train is near its ceiling (oracle 98-99%), so 100 train questions can't show
small gains. The final evaluation therefore calibrates on 300.

## Planner experiment (first 100 train questions)
llama3.2:3b writes 2-5 short steps, which all three workers get with the question.
Rule fixed before the run: switch the planner on only if TrustMAS gets more right.

| Method | Without planner | With planner |
|---|---|---|
| qwen2.5:3b | 88% | 81% |
| llama3.2:3b | 93% | 74% |
| gemma2:2b | 67% | 63% |
| **TrustMAS** (5-fold CV) | **92%** | **84%** |

The planner fixed 4 questions and broke 12 (McNemar exact p = 0.077, not
significant at 0.05). It gave no gain, so it stays off, and the final results above
don't use it. This covers one planner prompt and one 3B planner model, not planners
in general. The cause was not tested.
