"""Where result files live. Test-split files keep their original names;
other splits (train = calibration data) get a suffix so they never overwrite them."""
from pathlib import Path

RESULTS = Path("results")


def result_path(kind: str, model: str = "", split: str = "test") -> Path:
    tag = f"_{model.replace(':', '_')}" if model else ""
    suffix = "" if split == "test" else f"_{split}"
    return RESULTS / f"{kind}{tag}{suffix}.csv"
