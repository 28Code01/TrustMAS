"""Month-1 baseline: one LLM on N GSM8K problems -> accuracy + CSV.
Run:  python scripts/baseline.py --model qwen2.5:3b --n 20
"""
import argparse, csv, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.data import load_gsm8k, extract_number, is_correct
from trustmas.llm import ask
from trustmas.paths import result_path
from tqdm import tqdm

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen2.5:3b")
ap.add_argument("--n", type=int, default=20)
ap.add_argument("--split", default="test")
a = ap.parse_args()

out = result_path("baseline", a.model, a.split)
out.parent.mkdir(exist_ok=True)
fields = ["id", "gold", "pred", "correct", "sec", "error"]

ok, n_done, n_err = 0, 0, 0
# Write each row as soon as it's scored, so a crash never loses finished work.
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fields); w.writeheader(); f.flush()
    for p in tqdm(load_gsm8k(a.split, a.n)):
        t = time.time()
        try:
            pred, err = extract_number(ask(a.model, p["question"])), ""
        except Exception as e:  # timeout / connection error: count as wrong, keep going
            pred, err = None, type(e).__name__
            n_err += 1
        c = is_correct(pred, p["gold"]); ok += c; n_done += 1
        w.writerow({"id": p["id"], "gold": p["gold"], "pred": pred,
                    "correct": int(c), "sec": round(time.time() - t, 1), "error": err})
        f.flush()

print(f"{a.model}: {ok}/{n_done} = {ok/n_done:.1%}  ({n_err} errors)  -> {out}")
