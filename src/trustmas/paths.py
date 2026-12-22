"""Where result files live. Test-split files keep their original names;
other splits (train = calibration data) get a suffix so they never overwrite
them, and so do prompt variants other than v1 (e.g. _v2)."""
from pathlib import Path

RESULTS = Path("results")


def result_path(kind: str, model: str = "", split: str = "test",
                variant: str = "v1", ext: str = "csv") -> Path:
    tag = f"_{model.replace(':', '_')}" if model else ""
    suffix = ("" if split == "test" else f"_{split}") + ("" if variant == "v1" else f"_{variant}")
    return RESULTS / f"{kind}{tag}{suffix}.{ext}"
