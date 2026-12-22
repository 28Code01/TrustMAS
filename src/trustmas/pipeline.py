"""The TrustMAS loop for one question: workers -> verifier -> trust vote -> re-ask.

1. Every worker answers in plain reasoning (CoT) and writes a Python program.
2. The verifier runs each program; a worker is VERIFIED when its program's
   output equals its own CoT answer.
3. The trust scorer ranks candidate answers using calibrated per-worker trust.
4. Re-ask: if the winning answer has no verified support, every unverified
   worker writes its program once more (higher temperature). If the new
   program confirms that worker's own CoT answer, the worker becomes verified
   and the vote is re-run. No new parameters: a re-verified worker is trusted
   exactly like any verified one (p_verified from calibration).
"""
from trustmas.data import extract_number
from trustmas.llm import ask, ask_code
from trustmas.trust import trust_scores, _agree
from trustmas.verifier import extract_code, run_code


def _winner_verified(ranked) -> bool:
    return bool(ranked) and any("+code" in e for e in ranked[0][2])


def reask(answers: dict, ranked, recode) -> tuple:
    """Re-ask step, separated from model calls so it can be tested and replayed.

    answers: worker -> {'cot', 'code'}; ranked: trust_scores output;
    recode(worker) -> new code output (or None).
    Returns (new_answers, list of workers that got re-verified).
    """
    if _winner_verified(ranked):
        return answers, []
    new, fixed = {w: dict(a) for w, a in answers.items()}, []
    for w, a in answers.items():
        if a.get("cot") is None or _agree(a.get("cot"), a.get("code")):
            continue
        out = recode(w)
        if _agree(a["cot"], out):
            new[w]["code"] = out
            fixed.append(w)
    return new, fixed


def solve(question: str, models: list, trust: dict, m: float = 3,
          code_prompt: str = "v2", use_reask: bool = True) -> dict:
    """Run the full loop on one question. Returns the answer and all evidence."""
    answers, programs = {}, {}
    for w in models:
        cot = extract_number(ask(w, question))
        code = extract_code(ask_code(w, question, prompt=code_prompt))
        programs[w] = code
        answers[w] = {"cot": cot, "code": run_code(code)["output"]}

    ranked = trust_scores(answers, trust, m)
    fixed = []
    if use_reask:
        def recode(w):
            c = extract_code(ask_code(w, question, prompt=code_prompt, temperature=0.7))
            return run_code(c)["output"]
        answers, fixed = reask(answers, ranked, recode)
        if fixed:
            ranked = trust_scores(answers, trust, m)

    return {"answer": ranked[0][0] if ranked else None,
            "verified": _winner_verified(ranked),
            "reverified_workers": fixed,
            "ranking": [{"answer": k, "trust": s, "evidence": e} for k, s, e in ranked],
            "workers": answers, "programs": programs}
