"""Code-verifier run: each question -> worker writes Python -> we run it and
compare with that worker's saved chain-of-thought answer.

Needs results/baseline_<model>.csv (same --n/--split) for the CoT answers.
Run:  python scripts/verify.py --model qwen2.5:3b --n 100 [--prompt v2]
Each program is also saved to results/programs_<model>[...].jsonl so verifier
changes can be re-checked later without calling the model again.
"""
import argparse, csv, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.data import load_gsm8k, is_correct
from trustmas.llm import ask_code, CODE_PROMPTS
from trustmas.verifier import extract_code, run_code, agrees
from trustmas.paths import result_path
from trustmas.resume import finished_rows
from tqdm import tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5:3b")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--split", default="test")
ap.add_argument("--prompt", default="v1", choices=sorted(CODE_PROMPTS))
ap.add_argument("--resume", action="store_true", help="keep finished rows, do the rest")
a = ap.parse_args()

base = result_path("baseline", a.model, a.split)
if not base.exists():
    sys.exit(f"Missing {base} - run: python scripts/baseline.py --model {a.model} --n {a.n} --split {a.split}")
with open(base, newline="") as f:
    cot = {int(r["id"]): r for r in csv.DictReader(f)}

out = result_path("verify", a.model, a.split, a.prompt)
prog_out = result_path("programs", a.model, a.split, a.prompt, ext="jsonl")
fields = ["id", "gold", "cot", "code", "ran", "error", "agree",
          "cot_correct", "code_correct", "sec"]
questions = load_gsm8k(a.split, a.n)
gold = {str(p["id"]): p["gold"] for p in questions}
# Reuse a row only if it was checked against the same CoT answer we have now.
rows = finished_rows(out, lambda r: gold.get(r["id"]) == r["gold"] and int(r["id"]) in cot
                     and r["cot"] == cot[int(r["id"])]["pred"]) if a.resume else []
for r in rows:
    r.update({k: int(r[k]) for k in ("ran", "agree", "cot_correct", "code_correct")})
done = {r["id"] for r in rows}
with open(out, "w", newline="") as f, open(prog_out, "a" if rows else "w", encoding="utf-8") as pf:
    w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows); f.flush()
    for p in tqdm([p for p in questions if str(p["id"]) not in done]):
        if p["id"] not in cot or cot[p["id"]]["gold"] != p["gold"]:
            sys.exit(f"{base} doesn't match question {p['id']}: rerun the baseline "
                     "with the same --n/--split.")
        t = time.time()
        code = None
        try:
            code = extract_code(ask_code(a.model, p["question"], prompt=a.prompt))
            res = run_code(code)
        except Exception as e:  # timeout / connection error talking to Ollama
            res = {"ok": False, "output": None, "error": type(e).__name__}
        pf.write(json.dumps({"id": p["id"], "code": code}) + "\n"); pf.flush()
        c = cot[p["id"]]["pred"] or None
        row = {"id": p["id"], "gold": p["gold"], "cot": c, "code": res["output"],
               "ran": int(res["ok"]), "error": res["error"],
               "agree": int(agrees(c, res["output"])),
               "cot_correct": int(is_correct(c, p["gold"])),
               "code_correct": int(is_correct(res["output"], p["gold"])),
               "sec": round(time.time() - t, 1)}
        rows.append(row); w.writerow(row); f.flush()

n = len(rows)
s = lambda k, rs=rows: sum(r[k] for r in rs)
ag = [r for r in rows if r["agree"]]
dis = [r for r in rows if not r["agree"]]
acc = lambda rs: f"{s('cot_correct', rs)}/{len(rs)} = {s('cot_correct', rs)/len(rs):.1%}" if rs else "n/a"
print(f"{a.model} on {n} questions (code prompt {a.prompt})")
print(f"  code ran OK        {s('ran')/n:6.1%}")
print(f"  code accuracy      {s('code_correct')/n:6.1%}")
print(f"  CoT accuracy       {s('cot_correct')/n:6.1%}")
print(f"  code agrees w/ CoT {len(ag)/n:6.1%}")
print(f"  CoT right when code AGREES:    {acc(ag)}")
print(f"  CoT right when code DISAGREES: {acc(dis)}")
print(f"-> {out}")
