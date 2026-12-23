import csv, sys
from pathlib import Path

import pytest
import requests
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import planner_eval as pe
from trustmas import paths, pipeline
from trustmas.llm import with_plan
from trustmas.trust import WorkerTrust

TRUST = {"a": WorkerTrust(p_verified=0.95, p_unverified=0.5, p_code=0.2, n=100)}
CODE = "```python\nprint(42)\n```"


def test_no_plan_leaves_the_question_unchanged():
    assert with_plan("Q?", None) == "Q?" and with_plan("Q?", "") == "Q?"


def test_plan_reaches_the_workers_only_when_switched_on(monkeypatch):
    seen = []
    monkeypatch.setattr(pipeline, "ask_plan", lambda m, q: "1. Add the numbers")
    monkeypatch.setattr(pipeline, "ask", lambda w, q: seen.append(q) or "Final answer: 42")
    monkeypatch.setattr(pipeline, "ask_code", lambda w, q, **k: seen.append(q) or CODE)
    off = pipeline.solve("40 plus 2?", ["a"], TRUST)
    assert off["plan"] is None and seen == ["40 plus 2?"] * 2
    seen.clear()
    on = pipeline.solve("40 plus 2?", ["a"], TRUST, planner="p")
    assert on["plan"] == "1. Add the numbers" and on["answer"] == 42
    assert len(seen) == 2 and all("1. Add the numbers" in q for q in seen)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """20 fake questions; without a plan every model gets the last 5 wrong."""
    monkeypatch.setattr(paths, "RESULTS", tmp_path)
    qs = [{"id": i, "question": f"q{i}", "gold": "42"} for i in range(20)]
    monkeypatch.setattr(pe, "load_gsm8k", lambda split, n: qs[:n])
    for m in pe.MODELS:
        with open(paths.result_path("verify", m, "train", "v2"), "w", newline="") as f:
            w = csv.DictWriter(f, pe.FIELDS); w.writeheader()
            for q in qs:
                v = "42" if q["id"] < 15 else "7"
                w.writerow({k: 0 for k in pe.FIELDS} | {"id": q["id"], "gold": "42", "cot": v, "code": v, "error": ""})
    calls = []
    monkeypatch.setattr(pe, "ask_plan", lambda m, q: calls.append("plan") or "1. Think")
    monkeypatch.setattr(pe, "ask", lambda m, q: calls.append(m) or "Final answer: 42")
    monkeypatch.setattr(pe, "ask_code", lambda m, q, **k: CODE)
    monkeypatch.setattr(pe, "run_code", lambda c: {"ok": True, "output": "42", "error": ""})
    return calls


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["planner_eval.py", *args])
    pe.main()


def test_compares_with_and_without_and_never_repeats_work(lab, monkeypatch, capsys):
    run(monkeypatch, "--n", "20")
    assert len(lab) == 20 + 3 * 20
    assert "fixed 5, broke 0" in capsys.readouterr().out
    run(monkeypatch, "--n", "20")
    run(monkeypatch, "--n", "10")  # a shorter run must not drop finished rows
    run(monkeypatch, "--report")
    assert len(lab) == 80
    assert "20 train questions" in capsys.readouterr().out


def test_outage_stops_the_run_and_it_continues_later(lab, monkeypatch):
    good = pe.ask

    def dies(m, q):
        if len(lab) >= 30:
            raise requests.ConnectionError()
        return good(m, q)
    monkeypatch.setattr(pe, "ask", dies)
    with pytest.raises(SystemExit, match="run this again"):
        run(monkeypatch, "--n", "20")
    monkeypatch.setattr(pe, "ask", good)
    run(monkeypatch, "--n", "20")
    assert len(lab) == 80
