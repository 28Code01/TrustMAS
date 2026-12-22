"""Code verifier: run a worker's Python program and compare it with its answer.

The model-written code runs on this machine. It is screened by a simple
guard (no file, network, process or eval access) and run in a separate,
isolated Python process in an empty temp folder with a time limit.
The guard stops a small model's accidents; it is not a security sandbox.
"""
import ast, re, subprocess, sys, tempfile
from pathlib import Path
from trustmas.data import extract_number, is_correct

_BLOCKED = re.compile(
    r"\b(?:import|from)\s+(?:os|sys|subprocess|shutil|socket|requests|urllib|http|"
    r"pathlib|ctypes|multiprocessing|threading|signal|importlib|builtins|pickle)\b"
    r"|__import__|\b(?:open|eval|exec|compile|input|globals|locals)\s*\(")


def extract_code(reply: str):
    """Pull the Python program out of a model reply."""
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*?)```", reply, re.S | re.I)
    if m:
        return m.group(1).strip()
    m = re.search(r"```(?:python|py)?[ \t]*\n(.*)", reply, re.S | re.I)  # unclosed block
    if m:
        return m.group(1).strip()
    return reply.strip() or None


def _print_last_expression(code: str) -> str:
    """Models often end notebook-style with a bare `answer` line; print it."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # run as-is so the real error gets reported
    last = tree.body[-1] if tree.body else None
    if (isinstance(last, ast.Expr) and not (isinstance(last.value, ast.Call)
            and getattr(last.value.func, "id", None) == "print")):
        last.value = ast.Call(ast.Name("print", ast.Load()), [last.value], [])
        return ast.unparse(ast.fix_missing_locations(tree))
    # ...or end with `answer = ...` and never print it
    if (isinstance(last, (ast.Assign, ast.AugAssign, ast.AnnAssign))
            and not any(isinstance(n, ast.Call) and getattr(n.func, "id", None) == "print"
                        for n in ast.walk(tree))):
        target = last.targets[-1] if isinstance(last, ast.Assign) else last.target
        if isinstance(target, ast.Name):
            return code + f"\nprint({target.id})\n"
    return code


def run_code(code: str, timeout: int = 10) -> dict:
    """Run code; return {ok, output, error}. output is the last number printed."""
    if not code:
        return {"ok": False, "output": None, "error": "no_code"}
    if _BLOCKED.search(code):
        return {"ok": False, "output": None, "error": "blocked"}
    code = _print_last_expression(code)
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "solution.py"
        f.write_text(code, encoding="utf-8")
        try:
            p = subprocess.run([sys.executable, "-I", str(f)], cwd=d, capture_output=True,
                               text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return {"ok": False, "output": None, "error": "timeout"}
    if p.returncode != 0:
        last = (p.stderr.strip().splitlines() or ["error"])[-1]
        return {"ok": False, "output": None, "error": last.split(":")[0][:40]}
    out = extract_number(p.stdout)
    return {"ok": out is not None, "output": out, "error": "" if out is not None else "no_output"}


def agrees(answer, code_output) -> bool:
    """True when the worker's answer matches what its own code computed."""
    if answer is None or code_output is None:
        return False
    return is_correct(answer, code_output)
