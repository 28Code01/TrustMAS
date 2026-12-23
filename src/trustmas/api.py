"""Backend API: one question in, a trusted answer plus all the evidence out.

Run from the project folder (after scripts/final_eval.py has saved the trust values):
  python -m uvicorn trustmas.api:app --app-dir src --host 127.0.0.1 --port 8000
Try it at http://127.0.0.1:8000/docs

Keep it on 127.0.0.1: questions lead to model-written code running on this
machine, and the verifier's guard is not a security sandbox.
"""
import json
from threading import Lock

import requests
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from trustmas.paths import result_path
from trustmas.pipeline import PLANNER, solve, solve_steps
from trustmas.trust import WorkerTrust

app = FastAPI(title="TrustMAS")
_busy = Lock()  # a CPU-only laptop can handle one question at a time


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=2000)
    use_reask: bool = True
    use_planner: bool = False  # experimental, see scripts/planner_eval.py


def load_params() -> dict:
    path = result_path("trust_params", variant="v2", ext="json")
    if not path.exists():
        raise HTTPException(503, "Trust values not found. Run: python scripts/final_eval.py")
    return json.loads(path.read_text())


@app.get("/health")
def health():
    return {"status": "ok", "busy": _busy.locked()}


def _prepare(q: Question) -> dict:
    """Arguments for solve(); takes the busy lock, which the caller must release."""
    params = load_params()
    trust = {w: WorkerTrust(**t) for w, t in params["workers"].items()}
    if not _busy.acquire(blocking=False):
        raise HTTPException(429, "Already solving a question. Try again when it finishes.")
    return {"question": q.question, "models": list(trust), "trust": trust, "m": params["M"],
            "code_prompt": params["code_prompt"], "use_reask": q.use_reask,
            "planner": PLANNER if q.use_planner else None}


def _ollama_error(e: Exception) -> str:
    return f"Ollama did not answer ({type(e).__name__}). Is it running?"


@app.post("/solve")
def solve_question(q: Question):
    args = _prepare(q)
    try:
        return solve(**args)
    except requests.RequestException as e:
        raise HTTPException(502, _ollama_error(e))
    finally:
        _busy.release()


@app.post("/solve/stream")
def solve_question_live(q: Question):
    """Same as /solve, but sends one JSON object per line as each step finishes."""
    args = _prepare(q)

    def lines():
        try:
            yield "\n"  # see next() below
            for event in solve_steps(**args):
                yield json.dumps(event) + "\n"
        except requests.RequestException as e:
            yield json.dumps({"type": "error", "detail": _ollama_error(e)}) + "\n"
        except Exception as e:
            yield json.dumps({"type": "error", "detail": f"Solving failed ({type(e).__name__})."}) + "\n"
            raise
        finally:
            _busy.release()

    stream = lines()
    next(stream)  # enter the try block now, so the lock is freed even if the client leaves early
    return StreamingResponse(stream, media_type="application/x-ndjson")
