"""Measure the re-ask step (see trustmas/pipeline.py) on saved worker answers.

Only questions whose winning answer is NOT code-verified trigger new model
calls (one extra program per unverified worker). Those answers are cached in
results/reask_<split>_<variant>.csv, so reruns cost nothing.
Trust is calibrated on --calib (default train); use --split train while tuning.
Run:  python scripts/reask_eval.py --split train --variant v2
"""
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tqdm import tqdm
from trustmas.data import load_gsm8k, is_correct
from trustmas.llm import ask_code
from trustmas.paths import result_path
from trustmas.pipeline import reask, _winner_verified
from trustmas.trust import calibrate, trust_scores
from trustmas.verifier import extract_code, run_code
from trustmas.vote import majority_vote

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["qwen2.5:3b", "llama3.2:3b", "gemma2:2b"])
ap.add_argument("--split", default="train")
ap.add_argument("--calib", default="train")
ap.add_argument("--variant", default="v2")
ap.add_argument("--m", type=float, default=3, help="M for the trust vote (tuned value)")
a = ap.parse_args()


def load(split):
    out = {}
    for w in a.models:
        p = result_path("verify", w, split, a.variant)
        if not p.exists():
            sys.exit(f"Missing {p}")
        with open(p, newline="") as f:
            out[w] = {r["id"]: r for r in csv.DictReader(f)}
    return out


calib = load(a.calib)
trust = {w: calibrate(list(calib[w].values())) for w in a.models}
runs = load(a.split)
ids = sorted(set.intersection(*(set(r) for r in runs.values())), key=int)
text = {str(q["id"]): q["question"] for q in load_gsm8k(a.split, len(ids))}

cache_path = result_path("reask", split=a.split, variant=a.variant)
cache = {}
if cache_path.exists():
    with open(cache_path, newline="") as f:
        cache = {(r["id"], r["worker"]): (r["code"] or None) for r in csv.DictReader(f)}

before = after = mv = n_low = calls = 0
new_cache = dict(cache)
for qid in tqdm(ids):
    gold = runs[a.models[0]][qid]["gold"]
    ans = {w: {"cot": runs[w][qid]["cot"] or None, "code": runs[w][qid]["code"] or None}
           for w in a.models}
    ranked = trust_scores(ans, trust, a.m)
    mv += is_correct(majority_vote([ans[w]["cot"] for w in a.models])[0], gold)
    before += is_correct(ranked[0][0] if ranked else None, gold)
    n_low += not _winner_verified(ranked)

    def recode(w):
        global calls
        if (qid, w) not in new_cache:
            calls += 1
            try:
                c = extract_code(ask_code(w, text[qid], prompt=a.variant, temperature=0.7))
                new_cache[(qid, w)] = run_code(c)["output"]
            except Exception:
                new_cache[(qid, w)] = None
        return new_cache[(qid, w)]

    new_ans, _ = reask(ans, ranked, recode)
    r2 = trust_scores(new_ans, trust, a.m)
    after += is_correct(r2[0][0] if r2 else None, gold)

with open(cache_path, "w", newline="") as f:
    w_ = csv.DictWriter(f, ["id", "worker", "code"]); w_.writeheader()
    for (qid, w), c in sorted(new_cache.items(), key=lambda kv: (int(kv[0][0]), kv[0][1])):
        w_.writerow({"id": qid, "worker": w, "code": c})

n = len(ids)
print(f"{n} {a.split} questions, code prompt {a.variant}, trust calibrated on {a.calib}")
print(f"  low-trust questions (winner not code-verified): {n_low}   new model calls: {calls}")
print(f"  majority vote               {mv / n:6.1%}")
print(f"  trust vote                  {before / n:6.1%}")
print(f"  trust vote + re-ask         {after / n:6.1%}")
print(f"-> {cache_path}")
