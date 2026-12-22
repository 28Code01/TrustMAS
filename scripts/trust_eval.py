"""Trust scorer evaluation.

1. Calibrate each worker's trust on the TRAIN split (results/verify_<model>_train.csv)
2. Tune M (see trust.py) on the train split too
3. Score the TEST split and compare against single models and majority vote

Needs: scripts/verify.py run for every model on both splits (same --n).
Run:  python scripts/trust_eval.py
"""
import argparse, csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.data import is_correct
from trustmas.paths import result_path, RESULTS
from trustmas.trust import calibrate, trust_vote, trust_scores, verified_first, to_json
from trustmas.vote import majority_vote

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "llama3.2:3b", "gemma2:2b"])
ap.add_argument("--calib", default="train", help="split used for calibration")
ap.add_argument("--eval", default="test", help="split used for evaluation")
a = ap.parse_args()
M_GRID = [2, 3, 5, 10, 20, 50, 100]


def load(model, split):
    path = result_path("verify", model, split)
    if not path.exists():
        sys.exit(f"Missing {path} - run: python scripts/verify.py --model {model} "
                 f"--n 100 --split {split}")
    with open(path, newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def questions(split):
    runs = {m: load(m, split) for m in a.models}
    ids = sorted(set.intersection(*(set(r) for r in runs.values())), key=int)
    out = []
    for qid in ids:
        golds = {runs[m][qid]["gold"] for m in a.models}
        if len(golds) != 1:
            sys.exit(f"{split} question {qid}: gold differs across files (different --n?)")
        out.append({"id": qid, "gold": golds.pop(),
                    "answers": {m: {"cot": runs[m][qid]["cot"] or None,
                                    "code": runs[m][qid]["code"] or None} for m in a.models}})
    return runs, out


def acc(qs, pick):
    return sum(is_correct(pick(q), q["gold"]) for q in qs) / len(qs)


# 1. calibrate on train
calib_runs, calib_qs = questions(a.calib)
trust = {m: calibrate(list(calib_runs[m].values())) for m in a.models}

# 2. tune M on train (ties -> smaller M)
m_scores = {m: acc(calib_qs, lambda q, m=m: trust_vote(q["answers"], trust, m)) for m in M_GRID}
best_m = max(M_GRID, key=lambda m: (m_scores[m], -m))

RESULTS.mkdir(exist_ok=True)
params = {"calibration_split": a.calib, "n_calibration": len(calib_qs), "M": best_m,
          "M_grid_train_accuracy": m_scores, "workers": to_json(trust)}
(RESULTS / "trust_params.json").write_text(json.dumps(params, indent=2))

print(f"Calibrated on {len(calib_qs)} {a.calib} questions:")
print(f"  {'worker':<14} {'P(right|code agrees)':>21} {'P(right|not)':>13} {'P(code right|disagree)':>23}")
for m, t in trust.items():
    print(f"  {m:<14} {t.p_verified:>21.0%} {t.p_unverified:>13.0%} {t.p_code:>23.0%}")
print(f"  M tuned on {a.calib}: {best_m}   (train accuracy by M: "
      + ", ".join(f"{m}:{s:.0%}" for m, s in m_scores.items()) + ")")

# 3. evaluate on test
_, qs = questions(a.eval)
first = a.models[0]
methods = {f"{m} (single)": (lambda q, m=m: q["answers"][m]["cot"]) for m in a.models}
methods.update({
    "majority vote": lambda q: majority_vote([q["answers"][m]["cot"] for m in a.models])[0],
    "verified-first": lambda q: verified_first(q["answers"]),
    "TrustMAS trust vote": lambda q: trust_vote(q["answers"], trust, best_m),
    "oracle (any CoT/code right)": lambda q: q["gold"] if any(
        is_correct(v, q["gold"]) for ans in q["answers"].values() for v in ans.values()) else None,
})
print(f"\nEvaluated on {len(qs)} {a.eval} questions:")
for name, pick in methods.items():
    print(f"  {name:<28} {acc(qs, pick):6.1%}")

rows = []
for q in qs:
    ranked = trust_scores(q["answers"], trust, best_m)
    mv = majority_vote([q["answers"][m]["cot"] for m in a.models])[0]
    tv = ranked[0][0] if ranked else None
    rows.append({"id": q["id"], "gold": q["gold"],
                 **{f"{m}_cot": q["answers"][m]["cot"] for m in a.models},
                 **{f"{m}_code": q["answers"][m]["code"] for m in a.models},
                 "majority": mv, "majority_correct": int(is_correct(mv, q["gold"])),
                 "trust": tv, "trust_correct": int(is_correct(tv, q["gold"])),
                 "trust_evidence": " | ".join(f"{k}: {s} [{'; '.join(e)}]" for k, s, e in ranked)})
out = result_path("trust_eval", split=a.eval)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
fixed = sum(r["trust_correct"] and not r["majority_correct"] for r in rows)
broke = sum(r["majority_correct"] and not r["trust_correct"] for r in rows)
print(f"\nvs majority vote: trust fixed {fixed}, broke {broke}  -> {out}")
print(f"trust parameters -> {RESULTS / 'trust_params.json'}")
