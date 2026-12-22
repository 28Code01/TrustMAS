"""Evidence-based trust scoring.

Each worker gives two answers per question: its chain-of-thought (CoT) answer
and the output of the Python program it wrote. From calibration data (train
split) we learn, per worker, how often each kind of evidence is right:

  p_verified   P(CoT correct | its code AGREES with it)
  p_unverified P(CoT correct | its code disagrees / failed)
  p_code       P(code correct | code disagrees with CoT)  - the code as a 2nd opinion

At answer time every piece of evidence votes for an answer with weight

    log(p / (1 - p)) + log(M - 1)

and the answer with the most total trust wins. The first term is how reliable
that evidence is; the second reflects that wrong answers are spread over many
values (M plausible answers), so independent workers rarely agree on the same
wrong one - agreement itself is evidence. This is the standard weighted-vote
rule for M-way classification (naive Bayes), easy to explain and audit.
M is tuned on the train split, never on test.
"""
import math
from collections import defaultdict
from dataclasses import dataclass, asdict

from trustmas.data import is_correct


def _key(x):
    """'18', '18.0' -> 18.0 so equal numbers are the same candidate."""
    try:
        return None if x in (None, "") else float(x)
    except (TypeError, ValueError):
        return None


def _rate(hits, total, prior=0.5, strength=2):
    """Smoothed rate: pulls small samples toward the prior instead of 0% / 100%."""
    return (hits + prior * strength) / (total + strength)


def _logodds(p, cap=0.98):
    p = min(max(p, 1 - cap), cap)
    return math.log(p / (1 - p))


@dataclass
class WorkerTrust:
    p_verified: float
    p_unverified: float
    p_code: float
    n: int


def calibrate(records: list) -> WorkerTrust:
    """records: dicts with 'cot', 'code', 'gold' for one worker (train split)."""
    ver = [r for r in records if _agree(r["cot"], r["code"])]
    unv = [r for r in records if not _agree(r["cot"], r["code"])]
    code_alt = [r for r in unv if _key(r["code"]) is not None]
    return WorkerTrust(
        p_verified=_rate(sum(is_correct(r["cot"], r["gold"]) for r in ver), len(ver)),
        p_unverified=_rate(sum(is_correct(r["cot"], r["gold"]) for r in unv), len(unv)),
        p_code=_rate(sum(is_correct(r["code"], r["gold"]) for r in code_alt), len(code_alt)),
        n=len(records))


def _agree(cot, code):
    a, b = _key(cot), _key(code)
    return a is not None and b is not None and abs(a - b) < 1e-6


def trust_scores(answers: dict, trust: dict, m: float = 10) -> list:
    """answers: worker -> {'cot': .., 'code': ..}; trust: worker -> WorkerTrust.
    m: number of plausible answers (see module docstring).

    Returns [(answer, score, [evidence...]), ...] best first. Ties keep
    worker order (first worker listed wins), like majority_vote.
    """
    bonus = math.log(max(m, 2) - 1)
    score = defaultdict(float)
    evidence = defaultdict(list)
    first_seen = {}
    for rank, (w, a) in enumerate(answers.items()):
        t = trust[w]
        cot, code = _key(a.get("cot")), _key(a.get("code"))
        if cot is not None:
            verified = _agree(cot, code)
            p = t.p_verified if verified else t.p_unverified
            score[cot] += _logodds(p) + bonus
            evidence[cot].append(f"{w} CoT{' +code' if verified else ''} ({p:.0%})")
            first_seen.setdefault(cot, rank)
        if code is not None and not _agree(cot, code):
            score[code] += _logodds(t.p_code) + bonus
            evidence[code].append(f"{w} code ({t.p_code:.0%})")
            first_seen.setdefault(code, rank + 0.5)
    ranked = sorted(score, key=lambda k: (-score[k], first_seen[k]))
    return [(k, round(score[k], 3), evidence[k]) for k in ranked]


def trust_vote(answers: dict, trust: dict, m: float = 10):
    """Best answer by total trust, or None if no worker produced a number."""
    ranked = trust_scores(answers, trust, m)
    return ranked[0][0] if ranked else None


def verified_first(answers: dict):
    """Simpler rule for comparison: majority among code-verified CoT answers;
    if none verified, plain majority of CoT answers. First worker breaks ties."""
    def pick(vals):
        vals = [v for v in vals if v is not None]
        if not vals:
            return None
        return max(vals, key=lambda v: (vals.count(v), -vals.index(v)))
    cots = [_key(a.get("cot")) for a in answers.values()]
    ver = [c for c, a in zip(cots, answers.values()) if _agree(c, _key(a.get("code")))]
    return pick(ver) if ver else pick(cots)


def to_json(trust: dict) -> dict:
    return {w: asdict(t) for w, t in trust.items()}
