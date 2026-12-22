"""Majority-vote baseline: combine saved single-model baselines -> accuracy + CSV.

Needs results/baseline_<model>.csv for each model (run scripts/baseline.py first,
with the same --n and --split, so every model saw the same questions).
Run:  python scripts/majority_vote.py --models qwen2.5:3b llama3.2:3b gemma2:2b
Ties go to the first model listed, so list the strongest first.
"""
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.data import is_correct
from trustmas.vote import majority_vote
from trustmas.paths import result_path

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "llama3.2:3b", "gemma2:2b"])
a = ap.parse_args()


def load(model):
    path = result_path("baseline", model, a.split)
    if not path.exists():
        sys.exit(f"Missing {path} - run: python scripts/baseline.py --model {model} --n 100 --split {a.split}")
    with open(path, newline="") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


runs = {m: load(m) for m in a.models}
ids = set.intersection(*(set(r) for r in runs.values()))
if any(len(r) != len(ids) for r in runs.values()):
    print("Warning: models answered different question sets; using the "
          f"{len(ids)} questions they all share.")

rows = []
for qid in sorted(ids, key=int):
    golds = {runs[m][qid]["gold"] for m in a.models}
    if len(golds) != 1:
        sys.exit(f"Question {qid} has different gold answers across files: "
                 "the baselines were run on different questions (--split/--n?).")
    gold = golds.pop()
    preds = [runs[m][qid]["pred"] or None for m in a.models]
    answer, votes, tie = majority_vote(preds)
    rows.append({"id": qid, "gold": gold,
                 **{m: p for m, p in zip(a.models, preds)},
                 "vote": answer, "votes": votes, "tie": int(tie),
                 "correct": int(is_correct(answer, gold)),
                 "any_correct": int(any(is_correct(p, gold) for p in preds))})

n = len(rows)
pct = lambda k: sum(r[k] for r in rows) / n
print(f"{n} questions, {len(a.models)} workers")
for m in a.models:
    acc = sum(is_correct(r[m], r["gold"]) for r in rows) / n
    print(f"  {m:<14} {acc:6.1%}")
print(f"  {'majority vote':<14} {pct('correct'):6.1%}   ({sum(r['tie'] for r in rows)} ties -> {a.models[0]})")
print(f"  {'oracle (any)':<14} {pct('any_correct'):6.1%}   upper bound for any way of picking an answer")

out = result_path("majority_vote", split=a.split)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
print(f"-> {out}")
