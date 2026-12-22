import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from trustmas.verifier import extract_code, run_code, agrees


def test_extract_fenced_block():
    reply = "Here you go:\n```python\nprint(2 + 2)\n```\nDone."
    assert extract_code(reply) == "print(2 + 2)"


def test_extract_unclosed_block():
    assert extract_code("```python\nx = 3\nprint(x)") == "x = 3\nprint(x)"


def test_run_prints_number():
    assert run_code("print(6 * 7)") == {"ok": True, "output": "42", "error": ""}


def test_last_number_printed_wins():
    assert run_code("print('step 1: 5')\nprint(18)")["output"] == "18"


def test_bare_last_expression_is_printed():
    assert run_code("x = 6\ny = x / 2 + 4\nx + y")["output"] == "13.0"


def test_trailing_assignment_is_printed():
    assert run_code("import math\nx = 7.9\nanswer = math.floor(x)")["output"] == "7"


def test_trailing_assignment_not_printed_if_program_prints():
    assert run_code("print(1)\nanswer = 2")["output"] == "1"


def test_print_call_is_not_wrapped_twice():
    assert run_code("print(5)")["output"] == "5"


def test_crash_is_reported():
    r = run_code("print(1/0)")
    assert not r["ok"] and r["error"] == "ZeroDivisionError"


def test_infinite_loop_times_out():
    assert run_code("while True: pass", timeout=2)["error"] == "timeout"


def test_dangerous_code_is_blocked_not_run():
    for code in ["import os\nos.remove('x')", "open('x', 'w')",
                 "__import__('shutil')", "from subprocess import run"]:
        assert run_code(code)["error"] == "blocked"


def test_math_is_allowed():
    assert run_code("import math\nprint(math.floor(7.9))")["output"] == "7"


def test_agrees():
    assert agrees("18", "18.0")
    assert not agrees("18", "20")
    assert not agrees(None, "18") and not agrees("18", None)
