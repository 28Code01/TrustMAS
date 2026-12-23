import json, sys
from pathlib import Path

import pytest
import requests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fastapi.testclient import TestClient
from trustmas import api, pipeline

Q = {"question": "What is 40 plus 2?"}
W = {"p_verified": 0.95, "p_unverified": 0.5, "p_code": 0.2, "n": 100}


@pytest.fixture
def client(tmp_path, monkeypatch):
    f = tmp_path / "params.json"
    f.write_text(json.dumps({"M": 3, "code_prompt": "v2", "workers": {"a": W, "b": W}}))
    monkeypatch.setattr(api, "result_path", lambda *x, **k: f)
    # fake models; the verifier and trust vote are the real ones
    monkeypatch.setattr(pipeline, "ask", lambda w, q: "Final answer: 42" if w == "a" else "7")
    monkeypatch.setattr(pipeline, "ask_code", lambda w, q, **k: "```python\nprint(42)\n```")
    return TestClient(api.app)


def test_solve_returns_answer_and_evidence(client):
    r = client.post("/solve", json=Q)
    assert r.status_code == 200
    d = r.json()
    assert d["answer"] == 42 and d["verified"] is True
    assert set(d["workers"]) == {"a", "b"} and d["ranking"][0]["evidence"]


def test_bad_question_is_rejected(client):
    assert client.post("/solve", json={"question": ""}).status_code == 422


def test_missing_trust_values(client, tmp_path):
    (tmp_path / "params.json").unlink()
    assert client.post("/solve", json=Q).status_code == 503


def test_ollama_down_gives_clear_error_and_frees_the_lock(client, monkeypatch):
    def down(*a, **k):
        raise requests.ConnectionError()
    monkeypatch.setattr(pipeline, "ask", down)
    assert client.post("/solve", json=Q).status_code == 502
    assert client.get("/health").json() == {"status": "ok", "busy": False}


def test_second_question_is_refused_while_busy(client):
    with api._busy:
        assert client.post("/solve", json=Q).status_code == 429
