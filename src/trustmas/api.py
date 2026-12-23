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
from pydantic import BaseModel, Field

from trustmas.paths import result_path
from trustmas.pipeline import solve
from trustmas.trust import WorkerTrust

app = FastAPI(title="TrustMAS")
_busy = Lock()  # a CPU-only laptop can handle one question at a time


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=2000)
    use_reask: bool = True


def load_params() -> dict:
    path = result_path("trust_params", variant="v2", ext="json")
    if not path.exists():
        raise HTTPException(503, "Trust values not found. Run: python scripts/final_eval.py")
    return json.loads(path.read_text())


@app.get("/health")
def health():
    return {"status": "ok", "busy": _busy.locked()}


@app.post("/solve")
def solve_question(q: Question):
    params = load_params()
    trust = {w: WorkerTrust(**t) for w, t in params["workers"].items()}
    if not _busy.acquire(blocking=False):
        raise HTTPException(429, "Already solving a question. Try again when it finishes.")
    try:
        return solve(q.question, list(trust), trust, m=params["M"],
                     code_prompt=params["code_prompt"], use_reask=q.use_reask)
    except requests.RequestException as e:
        raise HTTPException(502, f"Ollama did not answer ({type(e).__name__}). Is it running?")
    finally:
        _busy.release()
