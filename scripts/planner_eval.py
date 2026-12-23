"""Does the planner help? Same questions, same models, with and without a plan.

Uses the TRAIN split only, so the test questions stay untouched. The rule was
fixed before any planner results existed: the planner is switched on only if
TrustMAS with it gets more questions right than without it. A small gain can
still be luck, so the p-value is reported too.

Needs results/verify_<model>_train_v2.csv (the runs without a planner).
Run:  python scripts/planner_eval.py --n 100
Stop it whenever you like: running it again continues where it stopped.
Compare what is finished without running any model:  ... --report
"""
import argparse, csv, json, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import requests
from tqdm import tqdm
from final_eval import M_GRID, MODELS, mcnemar
from trustmas.data import extract_number, is_correct, load_gsm8k
from trustmas.llm import ask, ask_code, ask_plan, with_plan
from trustmas.paths import result_path
from trustmas.pipeline import PLANNER
from trustmas.resume import finished_rows
from trustmas.trust import calibrate, trust_vote
from trustmas.verifier import agrees, extract_code, run_code

BASE, PLANNED = "v2", "v2_plan"
FIELDS = ["id", "gold", "cot", "code", "ran", "error", "agree",
          "cot_correct", "code_correct", "sec"]


def try_model(call):
    """(reply, error). A timeout counts against the model; if Ollama is down we
    stop instead, so an outage is never scored as a wrong answer."""
    try:
        return call(), ""
    except requests.ReadTimeout:
        return None, "ReadTimeout"


def make_plans(questions) -> dict:
    path = result_path("plans", split="train", variant=PLANNED, ext="jsonl")
    plans = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                plans[r["id"]] = r["plan"]
            except ValueError:  # line cut off when the run was stopped
                pass
    with open(path, "w", encoding="utf-8") as f:
        for i, plan in plans.items():
            f.write(json.dumps({"id": i, "plan": plan}) + "\n")
        f.flush()
        for p in tqdm([p for p in questions if p["id"] not in plans], desc="plans"):
            plans[p["id"]] = try_model(lambda: ask_plan(PLANNER, p["question"]))[0]
            f.write(json.dumps({"id": p["id"], "plan": plans[p["id"]]}) + "\n"); f.flush()
    return plans


def run_worker(model, questions, plans):
    out = result_path("verify", model, "train", PLANNED)
    gold = {str(p["id"]): p["gold"] for p in questions}
    # keep rows beyond --n too, so a shorter run never throws work away
    old = finished_rows(out, lambda r: gold.get(r["id"], r["gold"]) == r["gold"])
    done = {r["id"] for r in old}
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(old); f.flush()
        for p in tqdm([p for p in questions if str(p["id"]) not in done], desc=model):
            t, q = time.time(), with_plan(p["question"], plans[p["id"]])
            text, err = try_model(lambda: ask(model, q))
            cot = extract_number(text) if text else None
            reply, err2 = try_model(lambda: ask_code(model, q, prompt=BASE))
            res = run_code(extract_code(reply)) if reply else {"ok": False, "output": None, "error": err2}
            w.writerow({"id": p["id"], "gold": p["gold"], "cot": cot, "code": res["output"],
                        "ran": int(res["ok"]), "error": err or res["error"],
                        "agree": int(agrees(cot, res["output"])),
                        "cot_correct": int(is_correct(cot, p["gold"])),
                        "code_correct": int(is_correct(res["output"], p["gold"])),
                        "sec": round(time.time() - t, 1)})
            f.flush()


def load(variant) -> dict:
    """question id -> {"gold", "answers"} for questions every model has finished."""
    runs = {}
    for m in MODELS:
        path = result_path("verify", m, "train", variant)
        if not path.exists():
            sys.exit(f"Missing {path}")
        runs[m] = {int(r["id"]): r for r in finished_rows(path)}
    return {i: {"gold": runs[MODELS[0]][i]["gold"],
                "answers": {m: {k: runs[m][i][k] or None for k in ("cot", "code")} for m in MODELS}}
            for i in sorted(set.intersection(*(set(r) for r in runs.values())))}


def cv_correct(qs: dict, folds: int = 5) -> dict:
    """id -> is TrustMAS right, with trust learned only from the other folds."""
    ids = sorted(qs)
    random.Random(0).shuffle(ids)
    right = {}
    for k in range(folds):
        held = ids[k::folds]
        train = [qs[i] for i in ids if i not in set(held)]
        trust = {m: calibrate([{**q["answers"][m], "gold": q["gold"]} for q in train]) for m in MODELS}
        score = {mm: sum(is_correct(trust_vote(q["answers"], trust, mm), q["gold"]) for q in train)
                 for mm in M_GRID}
        best = max(M_GRID, key=lambda mm: (score[mm], -mm))
        right.update({i: is_correct(trust_vote(qs[i]["answers"], trust, best), qs[i]["gold"]) for i in held})
    return right


def report():
    before, after = load(BASE), load(PLANNED)
    ids = [i for i in after if i in before]
    if len(ids) < 10:
        sys.exit(f"Only {len(ids)} questions are finished by all models - too few to compare")
    if any(before[i]["gold"] != after[i]["gold"] for i in ids):
        sys.exit("Gold answers differ between the two runs")
    before, after = {i: before[i] for i in ids}, {i: after[i] for i in ids}
    n = len(ids)
    print(f"\n{n} train questions (planner: {PLANNER})     without    with plan")
    for m in MODELS:
        a, b = (sum(is_correct(qs[i]["answers"][m]["cot"], qs[i]["gold"]) for i in ids) for qs in (before, after))
        print(f"  {m:<36} {a / n:7.1%}   {b / n:7.1%}")
    old, new = cv_correct(before), cv_correct(after)
    print(f"  {'TrustMAS (5-fold cross-validation)':<36} {sum(old.values()) / n:7.1%}   {sum(new.values()) / n:7.1%}")
    fixed, broke = sum(new[i] and not old[i] for i in ids), sum(old[i] and not new[i] for i in ids)
    print(f"  planner fixed {fixed}, broke {broke}, p = {mcnemar(fixed, broke):.3f}")
    print("  -> " + ("more right with the planner: switch it on" if fixed > broke
                     else "no gain: leave the planner off"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--report", action="store_true", help="compare finished questions, run no models")
    a = ap.parse_args()
    if not a.report:
        questions = load_gsm8k("train", a.n)
        try:
            plans = make_plans(questions)
            for m in MODELS:  # one model at a time: the laptop can't hold them all
                run_worker(m, questions, plans)
        except requests.RequestException as e:
            sys.exit(f"Ollama stopped answering ({type(e).__name__}). Finished work is saved; "
                     "run this again to continue.")
    report()


if __name__ == "__main__":
    main()
