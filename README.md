<div align="center">

# TrustMAS

**Three small AI models solve the same maths problem. Each one checks itself with code, and the most trusted answer wins.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?logo=react&logoColor=61DAFB)
![Ollama](https://img.shields.io/badge/Ollama-local%20models-000000?logo=ollama&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Reproduce](#reproduce-the-results) · [Limitations](#limitations)

</div>

![The TrustMAS page: three models give different answers to a library question, and 160 wins because one model's program confirms it](docs/images/demo.png)

<p align="center"><em>A real run. The models disagree, one program confirms 160, and 160 is correct.</em></p>

## The idea

Small language models give wrong answers as confidently as right ones. TrustMAS asks each model to solve the problem twice: once in words, and once as a Python program that we run. **When the two answers match, the model is right 87–97% of the time. When they don't, it is wrong more often than right.**

| Model | Right when its code agrees | Right when it doesn't |
|---|---:|---:|
| qwen2.5:3b | **97.1%** (204 of 210) | 42.2% (38 of 90) |
| llama3.2:3b | **96.2%** (176 of 183) | 47.0% (55 of 117) |
| gemma2:2b | **87.0%** (120 of 138) | 45.1% (73 of 162) |

<sub>300 GSM8K test questions. "Doesn't" includes programs that crashed or printed no number.</sub>

Everything runs on an ordinary laptop: no GPU, no API key, no paid service.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> A[qwen2.5:3b]
    Q --> B[llama3.2:3b]
    Q --> C[gemma2:2b]
    A --> V{{"Run each program:<br/>does it match the<br/>model's own answer?"}}
    B --> V
    C --> V
    V --> T["Trust vote"]
    T -->|confirmed by code| R([Final answer])
    T -->|not confirmed| X["Retry the programs<br/>once, vote again"]
    X --> R
```

1. **Answer twice.** Each model reasons in words, then writes a Python program.
2. **Verify.** The program runs in a separate process with a time limit. If its output equals the model's own answer, that answer is *verified*.
3. **Vote by trust.** Each piece of evidence adds weight to an answer, based on how often that kind of evidence was right on 300 training questions.
4. **Retry.** If no program confirms the winner, the unverified models write their programs once more and the vote runs again.

<details>
<summary><b>The trust formula</b></summary>

<br/>

Each piece of evidence adds this weight to the answer it supports:

$$w = \log\frac{p}{1-p} + \log(M-1)$$

- **p** is how often this evidence was right for this model in training. For example, qwen's verified answers have p = 0.98 and its unverified ones 0.69.
- **M** (20, tuned on training data) is the number of plausible answers. Independent models rarely land on the same wrong number, so agreement is evidence too.

The answer with the highest total wins. The code is in [`trust.py`](src/trustmas/trust.py).

</details>

## Quick start

You need [Python 3.12+](https://www.python.org/), [Node.js](https://nodejs.org/) and [Ollama](https://ollama.com/). Built and tested on Windows 11 with about 14 GB of usable RAM and no GPU. The models take about 5 GB of disk space.

**1. Install** (PowerShell)

```powershell
git clone https://github.com/28Code01/TrustMAS.git
cd TrustMAS
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
npm --prefix frontend install
ollama pull qwen2.5:3b
ollama pull llama3.2:3b
ollama pull gemma2:2b
```

**2. Start the backend**

```powershell
python -m uvicorn trustmas.api:app --app-dir src --host 127.0.0.1 --port 8000
```

**3. Start the page** in a second terminal

```powershell
npm --prefix frontend run dev
```

Open **http://localhost:5173** and ask a maths word problem. An answer takes about a minute on a laptop CPU, and you can watch each model work. The page opens on a saved run, so you can look around before starting the models.

## Results

![Bar chart of the scores below](docs/images/results.png)

300 questions from the [GSM8K](https://huggingface.co/datasets/openai/gsm8k) test split:

| Method | All 300 (95% CI) | 200 unseen in development (95% CI) |
|---|---:|---:|
| gemma2:2b | 64.3% (58.8–69.5) | 63.5% (56.6–69.9) |
| llama3.2:3b | 77.0% (71.9–81.4) | 76.5% (70.2–81.8) |
| qwen2.5:3b | 80.7% (75.8–84.7) | 82.0% (76.1–86.7) |
| Majority vote | 83.3% (78.7–87.1) | 85.0% (79.4–89.3) |
| **TrustMAS** | **85.0%** (80.5–88.6) | **86.5%** (81.1–90.6) |
| Verified-first rule | 85.3% (80.9–88.9) | 87.5% (82.2–91.4) |

**What we can claim**

- **TrustMAS beats llama3.2:3b**, the best single model in training: it fixed 27 answers and broke 3 (p < 0.001).
- **The lead over majority vote is not proven.** It fixed 11 and broke 6 (p = 0.33), which could be luck.
- **The code check does most of the work.** A simple rule, "take the majority among verified answers", scores as well as the learned trust weights.

**How we kept it fair:** the trust weights come only from training questions, the evaluation script was written before the final results existed, and the 200 questions never used in development are reported separately. p-values are from McNemar's exact test.

The scores measure the trust vote without the retry step. The live demo uses the retry.

### What didn't work: a planner

We also built a planner that splits each question into steps before the models start. The rule was set in advance: keep it only if it helps.

| 100 training questions | Without planner | With planner |
|---|---:|---:|
| qwen2.5:3b | 88% | 81% |
| llama3.2:3b | 93% | 74% |
| gemma2:2b | 67% | 63% |
| **TrustMAS** (5-fold cross-validation) | **92%** | **84%** |

It fixed 4 answers and broke 12 (p = 0.077), so it stays off. This covers one prompt and one 3B planner model, not planners in general.

<details>
<summary><b>Development log</b></summary>

<br/>

Tuning used the first 100 training questions only.

| Change | Accuracy on training questions |
|---|---|
| First version | 93% (majority vote 90%, best single model 93%) |
| Better code prompt, and print a trailing `answer = ...` | 92%, but more programs run (qwen 90→97%, gemma 91→96%) |
| Retry step | 94% → 94% (8 models newly verified, 1 winner changed) |
| Retry step with the first code prompt | 94% → 95% |

The first two rows use 5-fold cross-validation. The retry rows calibrate and score on the same questions, so compare them only with each other. Accuracy was already near its ceiling (98–99% if we could always pick the right answer), so the final evaluation calibrates on 300 questions.

An early test on 100 test questions gave TrustMAS 85% and majority vote 80% (p = 0.13). With 300 questions, that gap shrank to 1.7 points.

</details>

## Reproduce the results

Activate `.venv` and run from the project folder. The full run takes many hours on a CPU. Every script saves as it goes, and `--resume` continues an interrupted run.

> [!WARNING]
> `baseline.py` and `verify.py` replace that model's saved results unless you add `--resume`.

For **each** model (`qwen2.5:3b`, `llama3.2:3b`, `gemma2:2b`):

```powershell
python scripts\baseline.py --model qwen2.5:3b --n 300 --split train --resume
python scripts\verify.py   --model qwen2.5:3b --n 300 --split train --prompt v2 --resume
python scripts\baseline.py --model qwen2.5:3b --n 300 --resume
python scripts\verify.py   --model qwen2.5:3b --n 300 --prompt v2 --resume
```

Then compare the methods:

```powershell
python scripts\final_eval.py --n 300
```

Questions are shuffled with a fixed seed, so every model gets the same ones. Model answers vary a little between runs, so expect close scores, not identical ones.

| Also available | Command |
|---|---|
| Unit tests (no models needed) | `python -m pytest -q tests` |
| Planner experiment | `python scripts\planner_eval.py --n 100` |
| Cross-validation on training questions | `python scripts\trust_eval.py --cv 5 --variant v2` |
| Retry step experiment | `python scripts\reask_eval.py --split train --variant v2` |

## API

| Endpoint | What it does |
|---|---|
| `POST /solve` | Takes `{"question": "..."}`. Returns the answer, the trust ranking, and each model's reasoning and program |
| `POST /solve/stream` | The same, sent as one JSON line per step while the models work |
| `GET /health` | Says if the server is up, and if it is busy |

It solves one question at a time. Interactive docs are at http://127.0.0.1:8000/docs while the backend runs.

## Docker

The image holds the Python side (tests, evaluation, model runs). Ollama stays on the host, and the web page is not included.

```powershell
docker compose build
docker compose run --rm trustmas
```

The second command runs the tests. The final evaluation gives the same scores inside Docker as outside. If the container can't reach Ollama, set the environment variable `OLLAMA_HOST=0.0.0.0` on the host and restart Ollama. That also opens Ollama to other devices on your network, so undo it afterwards.

## Project structure

```
src/trustmas/
  pipeline.py    the full loop for one question
  llm.py         prompts and the Ollama client
  verifier.py    extracts and runs the models' programs
  trust.py       trust calibration and the weighted vote
  vote.py        majority vote, the baseline
  api.py         FastAPI backend
  data.py, paths.py, resume.py
frontend/        React + Vite page
scripts/         experiments and evaluation
tests/           unit tests
results/         trust_params_v2.json (other results stay local)
```

## Limitations

- **Tested on one kind of problem:** school maths questions with a number as the answer.
- **Slow on a CPU:** three models run one after another, about a minute per question.
- **Verified is not proven:** a model can make the same mistake in its words and in its code.
- **Not a security sandbox:** the verifier screens out common file, network and system calls and limits run time, but that only guards against accidents. Keep the API on `127.0.0.1`.

---

<div align="center">
<sub>Final-year major project, SRM. Built with <a href="https://ollama.com/">Ollama</a>, <a href="https://huggingface.co/datasets/openai/gsm8k">GSM8K</a>, <a href="https://fastapi.tiangolo.com/">FastAPI</a> and <a href="https://react.dev/">React</a>.</sub>
</div>
