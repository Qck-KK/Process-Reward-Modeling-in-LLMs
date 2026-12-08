"""Check GSM8K calculator annotations such as <<65*45=2975>>.

Math-Shepherd's GSM8K solutions carry the arithmetic of most steps in these
annotations. Evaluating the left-hand side finds wrong results exactly, which is
where the teacher is weakest: on ProcessBench it misses about a fifth of the
erroneous solutions, and in the labelled sample many of its misses are plain
arithmetic slips.
"""

import ast
import operator
import re

CALC_RE = re.compile(r"<<([^=<>]+)=([^<>]+)>>")
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](_eval(node.left), right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def wrong_annotation(step):
    """True if some annotation in the step evaluates to a different number.

    Annotations that do not parse as plain arithmetic are ignored. Results are
    compared with a relative tolerance and also after rounding to cents, since
    GSM8K solutions round money amounts.
    """
    for expr, result in CALC_RE.findall(step):
        try:
            value = _eval(ast.parse(expr.replace(",", "").strip(), mode="eval"))
            stated = float(result.replace(",", "").strip())
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError):
            continue
        if abs(value - stated) > 1e-6 * max(1.0, abs(stated)) and abs(round(value, 2) - stated) > 0.011:
            return True
    return False


def calc_first_error(steps):
    for i, step in enumerate(steps):
        if wrong_annotation(step):
            return i
    return -1
