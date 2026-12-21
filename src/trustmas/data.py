"""GSM8K loader. Calibration = train split, test = test split."""
import re
from datasets import load_dataset

def _final(ans: str) -> str:
    return ans.split("####")[-1].strip().replace(",", "")

def load_gsm8k(split: str = "test", n: int = 20, seed: int = 42):
    ds = load_dataset("openai/gsm8k", "main", split=split).shuffle(seed=seed)
    return [{"id": i, "question": r["question"], "gold": _final(r["answer"])}
            for i, r in enumerate(ds.select(range(n)))]

def extract_number(text: str):
    """Pull the final number from a model reply."""
    m = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return m[-1].replace(",", "").rstrip(".") if m else None

def is_correct(pred, gold) -> bool:
    try:
        return pred is not None and abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False
