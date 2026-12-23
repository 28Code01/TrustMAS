"""Final comparison: TrustMAS vs majority vote on the test split.

Written before the 300-question test results existed, so the plan is fixed:
  - code prompt v2; trust and M are learned from the train split only
  - main comparison: trust vote vs majority vote (exact McNemar test)
  - "best single" is the model that did best on TRAIN, not on test
  - the first 100 test questions were already seen during development, so the
    remaining (fresh) questions are reported separately
Run:  python scripts/final_eval.py --n 300
"""
import argparse, csv, json, sys
from math import comb, sqrt
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.data import is_correct
from trustmas.paths import result_path
from trustmas.trust import calibrate, to_json, trust_vote, verified_first
from trustmas.vote import majority_vote

MODELS = ["qwen2.5:3b", "llama3.2:3b", "gemma2:2b"]
M_GRID = [2, 3, 5, 10, 20, 50, 100]


def wilson(k, n, z=1.96):
    """95% confidence interval for k right out of n."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return mid - half, mid + half


def mcnemar(fixed, broke):
    """Two-sided exact p-value for paired right/wrong results."""
    n = fixed + broke
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(fixed, broke) + 1)) / 2 ** n)


def load(split, n, variant):
    runs = {}
    for m in MODELS:
        path = result_path("verify", m, split, variant)
        if not path.exists():
            sys.exit(f"Missing {path}")
        with open(path, newline="") as f:
            runs[m] = {int(r["id"]): r for r in csv.DictReader(f)}
        if set(runs[m]) != set(range(n)):
            sys.exit(f"{path} has {len(runs[m])} of {n} questions - run is not finished")
    qs = []
    for i in range(n):
        if len({runs[m][i]["gold"] for m in MODELS}) != 1:
            sys.exit(f"{split} question {i}: gold answers differ between models")
        qs.append({"id": i, "gold": runs[MODELS[0]][i]["gold"],
                   "answers": {m: {"cot": runs[m][i]["cot"] or None,
                                   "code": runs[m][i]["code"] or None} for m in MODELS}})
    return qs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seen", type=int, default=100, help="test questions used in development")
    ap.add_argument("--variant", default="v2")
    a = ap.parse_args()
    train, test = load("train", a.n, a.variant), load("test", a.n, a.variant)

    trust = {m: calibrate([{**q["answers"][m], "gold": q["gold"]} for q in train]) for m in MODELS}
    hits = lambda qs, pick: sum(is_correct(pick(q), q["gold"]) for q in qs)
    grid = {mm: hits(train, lambda q: trust_vote(q["answers"], trust, mm)) for mm in M_GRID}
    best_m = max(M_GRID, key=lambda mm: (grid[mm], -mm))
    single = max(MODELS, key=lambda m: hits(train, lambda q: q["answers"][m]["cot"]))
    params = {"calibration_split": "train", "n_calibration": len(train), "code_prompt": a.variant,
              "M": best_m, "workers": to_json(trust)}
    result_path("trust_params", variant=a.variant, ext="json").write_text(json.dumps(params, indent=2))

    methods = {m: (lambda q, m=m: q["answers"][m]["cot"]) for m in MODELS}
    methods["majority vote"] = lambda q: majority_vote([q["answers"][m]["cot"] for m in MODELS])[0]
    methods["verified-first"] = lambda q: verified_first(q["answers"])
    methods["TrustMAS"] = lambda q: trust_vote(q["answers"], trust, best_m)

    print(f"Calibrated on {len(train)} train questions, M = {best_m}, best single on train: {single}")
    for title, qs in ((f"ALL {len(test)} test questions", test),
                      (f"FRESH {len(test) - a.seen} test questions (never used before)", test[a.seen:])):
        if not qs:
            continue
        print(f"\n{title}")
        for name, pick in methods.items():
            k = hits(qs, pick); lo, hi = wilson(k, len(qs))
            print(f"  {name:<15} {k:>3}/{len(qs)} = {k / len(qs):6.1%}   95% CI {lo:.1%} - {hi:.1%}")
        for rival in ("majority vote", single):
            pairs = [(is_correct(methods["TrustMAS"](q), q["gold"]),
                      is_correct(methods[rival](q), q["gold"])) for q in qs]
            fixed, broke = sum(t and not r for t, r in pairs), sum(r and not t for t, r in pairs)
            print(f"  TrustMAS vs {rival}: fixed {fixed}, broke {broke}, p = {mcnemar(fixed, broke):.4f}")


if __name__ == "__main__":
    main()
