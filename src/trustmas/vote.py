"""Majority voting over worker answers (the non-trust baseline)."""
from collections import Counter


def _key(pred):
    """Normalise an answer so '18', '18.0' and '18.00' count as the same vote."""
    if pred is None:
        return None
    try:
        return float(pred)
    except (TypeError, ValueError):
        return None


def majority_vote(preds: list):
    """Return (answer, votes, tie) for a list of worker answers.

    - Missing / unparseable answers don't vote.
    - Ties are broken by worker order: the earliest worker holding a tied
      answer wins, so put your strongest model first.
    - tie is True when the top answer did not have a strict majority of the
      answers that voted.
    """
    keys = [_key(p) for p in preds]
    counts = Counter(k for k in keys if k is not None)
    if not counts:
        return None, 0, False
    top = max(counts.values())
    winner = next(k for k in keys if k is not None and counts[k] == top)
    voted = sum(counts.values())
    answer = preds[keys.index(winner)]
    return answer, top, top * 2 <= voted
