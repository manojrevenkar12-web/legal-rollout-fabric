"""The calc tool: evaluates an expression an agent wrote, in a sandbox.

Two layers. `check` parses the expression and allows only arithmetic, comparisons, literals, a few names and
calls to an allow-listed set of functions: no attributes, subscripts, comprehensions, lambdas or imports.
`run_sandboxed` then evaluates it in a separate process with CPU, memory and file limits and a wall-clock
timeout, so a pathological expression (a huge power, say) cannot hurt the rollout worker. The simulator uses
`evaluate` in-process after `check`, because the check already excludes everything the process limits guard.
"""
from __future__ import annotations

import ast
import datetime as dt
import json
import subprocess
import sys

from .corpus import add_months

ALLOWED_CALLS = {"date", "days", "add_months", "min", "max", "abs", "round"}
ALLOWED_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Call, ast.Name, ast.Load, ast.Constant,
                 ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd, ast.Lt, ast.LtE, ast.Gt,
                 ast.GtE, ast.Eq, ast.NotEq, ast.keyword)
MAX_LEN = 300


class SandboxError(Exception):
    pass


def check(expr: str) -> ast.Expression:
    if len(expr) > MAX_LEN:
        raise SandboxError(f"expression longer than {MAX_LEN} characters")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise SandboxError(f"syntax error: {e.msg}") from None
    for node in ast.walk(tree):
        if not isinstance(node, ALLOWED_NODES):
            raise SandboxError(f"{type(node).__name__} is not allowed")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in ALLOWED_CALLS):
            raise SandboxError("only date, days, add_months, min, max, abs and round may be called")
        if isinstance(node, ast.Name) and node.id not in ALLOWED_CALLS:
            raise SandboxError(f"unknown name {node.id}")
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and abs(node.value) > 10**9:
            raise SandboxError("number too large")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            raise SandboxError("powers are not allowed")
    return tree


ENV = {"date": dt.date, "days": lambda n: dt.timedelta(days=n), "add_months": add_months, "min": min, "max": max,
       "abs": abs, "round": round}


def _fmt(v: object) -> str:
    return v.isoformat() if isinstance(v, dt.date) else str(v)


def evaluate(expr: str) -> str:
    tree = check(expr)
    try:
        return _fmt(eval(compile(tree, "<calc>", "eval"), {"__builtins__": {}}, dict(ENV)))  # noqa: S307 - checked AST
    except Exception as e:  # noqa: BLE001 - the agent sees the error, like a real tool
        raise SandboxError(f"{type(e).__name__}: {e}") from None


_CHILD = r"""
import json, resource, sys
sys.path.insert(0, sys.argv[1])
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
resource.setrlimit(resource.RLIMIT_NOFILE, (16, 16))
from fabric.envs.sandbox import evaluate, SandboxError
try:
    print(json.dumps({"ok": evaluate(sys.stdin.read())}))
except SandboxError as e:
    print(json.dumps({"error": str(e)}))
"""


def run_sandboxed(expr: str, timeout: float = 3.0) -> str:
    check(expr)  # refuse early, before spending a process
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _CHILD, _root()], input=expr, capture_output=True, text=True,
                           timeout=timeout, env={}, check=False)
    except subprocess.TimeoutExpired:
        raise SandboxError(f"timed out after {timeout} s") from None
    if p.returncode != 0 or not p.stdout.strip():
        raise SandboxError(f"sandbox exited with {p.returncode}")
    out = json.loads(p.stdout.strip().splitlines()[-1])
    if "error" in out:
        raise SandboxError(out["error"])
    return out["ok"]


def _root() -> str:
    import pathlib
    return str(pathlib.Path(__file__).resolve().parents[2])
