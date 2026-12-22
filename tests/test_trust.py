import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.trust import (WorkerTrust, calibrate, trust_scores, trust_vote,
                            verified_first)


def test_calibrate_learns_rates_with_smoothing():
    recs = ([{"cot": "5", "code": "5", "gold": "5"}] * 8      # verified, right
            + [{"cot": "4", "code": "4", "gold": "5"}] * 0
            + [{"cot": "3", "code": "9", "gold": "9"}] * 2)   # unverified, code right
    t = calibrate(recs)
    assert t.n == 10
    assert t.p_verified == (8 + 1) / (8 + 2)
    assert t.p_unverified == (0 + 1) / (2 + 2)
    assert t.p_code == (2 + 1) / (2 + 2)


def test_empty_answers_count_as_unverified_and_wrong():
    t = calibrate([{"cot": "", "code": "", "gold": "5"}])
    assert t.p_unverified == 1 / 3 and t.p_verified == 0.5


STRONG = WorkerTrust(p_verified=0.95, p_unverified=0.4, p_code=0.5, n=100)
WEAK = WorkerTrust(p_verified=0.7, p_unverified=0.2, p_code=0.3, n=100)


def test_one_verified_answer_beats_two_unverified():
    answers = {"a": {"cot": "10", "code": "10"},
               "b": {"cot": "12", "code": "7"},
               "c": {"cot": "12", "code": None}}
    trust = {"a": STRONG, "b": WEAK, "c": WEAK}
    assert trust_vote(answers, trust) == 10.0
    assert verified_first(answers) == 10.0


def test_agreeing_verified_workers_win():
    answers = {"a": {"cot": "3", "code": "3"}, "b": {"cot": "3", "code": "3"},
               "c": {"cot": "8", "code": "8"}}
    trust = {"a": WEAK, "b": WEAK, "c": STRONG}
    best, score, ev = trust_scores(answers, trust)[0]
    assert best == 3.0 and len(ev) == 2


def test_code_can_rescue_when_cot_is_missing():
    answers = {"a": {"cot": None, "code": "42"}}
    assert trust_vote(answers, {"a": WorkerTrust(0.9, 0.3, 0.8, 50)}) == 42.0


def test_no_answers_gives_none():
    assert trust_vote({"a": {"cot": None, "code": None}}, {"a": STRONG}) is None
    assert verified_first({"a": {"cot": None, "code": None}}) is None


def test_tie_goes_to_first_worker():
    answers = {"a": {"cot": "1", "code": None}, "b": {"cot": "2", "code": None}}
    assert trust_vote(answers, {"a": STRONG, "b": STRONG}) == 1.0
