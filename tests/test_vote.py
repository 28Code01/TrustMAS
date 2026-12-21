import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.vote import majority_vote


def test_clear_majority():
    assert majority_vote(["18", "18", "20"]) == ("18", 2, False)


def test_same_number_different_format_counts_together():
    answer, votes, tie = majority_vote(["20", "18.0", "18"])
    assert float(answer) == 18 and votes == 2 and not tie


def test_three_way_tie_goes_to_first_worker():
    assert majority_vote(["5", "6", "7"]) == ("5", 1, True)


def test_tie_break_uses_first_worker_holding_a_tied_answer():
    # 6 and 7 tie at two votes each; worker 1 (6) comes before worker 2 (7)
    assert majority_vote(["6", "7", "7", "6"]) == ("6", 2, True)


def test_missing_answers_do_not_vote():
    assert majority_vote([None, "12", None]) == ("12", 1, False)
    assert majority_vote([None, None]) == (None, 0, False)


def test_garbage_answer_does_not_vote():
    assert majority_vote(["abc", "3", "3"]) == ("3", 2, False)
