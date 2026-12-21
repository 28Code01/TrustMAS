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

Run steps 1 and 3 once per model (`qwen2.5:3b`, `llama3.2:3b`, `gemma2:2b`).
Every script saves results as it goes, so a crash keeps finished work.

Tests: `python -m pytest -q tests`

## Code layout
```
src/trustmas/
  data.py      GSM8K loader, answer extraction, scoring
  llm.py       Ollama client: ask() for chain of thought, ask_code() for Python
  vote.py      majority vote (non-trust baseline)
  verifier.py  extract + run model-written Python (guarded, isolated, time-limited)
scripts/       baseline.py, majority_vote.py, verify.py
tests/         unit tests for voting and the verifier
```

## Results so far (GSM8K test split, 100 questions)
| Method | Accuracy |
|---|---|
| qwen2.5:3b | 78% |
| llama3.2:3b | 78% |
| gemma2:2b | 65% |
| Majority vote (3 workers) | 80% |
| Oracle: any worker right (upper bound) | 87% |

All three workers disagree on 17/100 questions; that is where trust scoring
has to beat voting.

## Next
- Code-verifier runs on 100 questions for all three workers
- Trust scorer (calibrated on the train split)
- Planner, then the full TrustMAS vs. majority vote comparison
