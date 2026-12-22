import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.pipeline import reask
from trustmas.trust import WorkerTrust, trust_scores

T = {w: WorkerTrust(p_verified=0.95, p_unverified=0.5, p_code=0.2, n=100) for w in "abc"}


def test_verified_winner_is_not_reasked():
    ans = {"a": {"cot": "5", "code": "5"}, "b": {"cot": "6", "code": None}}
    calls = []
    new, fixed = reask(ans, trust_scores(ans, T, 3), lambda w: calls.append(w))
    assert new == ans and fixed == [] and calls == []


def test_reask_reverifies_and_flips_winner():
    ans = {"a": {"cot": "5", "code": None}, "b": {"cot": "5", "code": None},
           "c": {"cot": "9", "code": "1"}}
    ranked = trust_scores(ans, T, 3)
    assert ranked[0][0] == 5.0                      # two unverified votes win at first
    new, fixed = reask(ans, ranked, lambda w: "9" if w == "c" else "7")
    assert fixed == ["c"] and new["c"]["code"] == "9"
    assert trust_scores(new, T, 3)[0][0] == 9.0     # verified answer now wins


def test_only_unverified_workers_with_an_answer_are_reasked():
    ans = {"a": {"cot": None, "code": "3"}, "b": {"cot": "4", "code": "2"}}
    calls = []
    reask(ans, trust_scores(ans, T, 3), lambda w: calls.append(w))
    assert calls == ["b"]
