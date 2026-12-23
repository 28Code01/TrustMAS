import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from final_eval import mcnemar, wilson


def test_mcnemar_known_values():
    assert mcnemar(6, 1) == 0.125 and mcnemar(1, 6) == 0.125
    assert mcnemar(0, 0) == 1.0 and mcnemar(3, 3) == 1.0


def test_wilson_interval():
    lo, hi = wilson(85, 100)
    assert abs(lo - 0.767) < 0.001 and abs(hi - 0.907) < 0.001
