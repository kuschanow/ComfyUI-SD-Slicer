"""
SD-Slicer: a small, safe expression evaluator for custom merge formulas.

A formula is a single arithmetic expression combining the per-key source tensors
and per-block scalars, e.g.

    a + s2*(b - c)              # add-difference
    lerp(a, b, s2)             # interpolation
    k*(s1*a + s2*b + s3*c)     # weighted sum

Available names (all positional, 1 = first connected input):
    a, b, c, …   and   m1, m2, m3, …   -> source tensors
    s1, s2, s3, …                       -> per-block weights (the sN fields in the UI)
    w1, w2, w3, …                       -> back-compat aliases of s1, s2, s3, …
    k                                   -> per-block multiplier
    n                                   -> number of connected sources
Functions: lerp, clamp, abs, min, max, sign, sqrt.

Only a whitelisted subset of Python syntax is allowed (numbers, names, + - * / **,
unary +/-, and the functions above). Attribute access, subscripting, calls to
anything else, comprehensions, etc. are rejected at compile time — so a formula
carried inside a shared workflow cannot execute arbitrary code.
"""

import ast
import math

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)


def _is_tensor(x):
    import torch
    return torch.is_tensor(x)


def _lerp(x, y, t):
    return x + (y - x) * t


def _clamp(x, lo, hi):
    import torch
    if _is_tensor(x):
        return torch.clamp(x, float(lo), float(hi))
    return max(float(lo), min(float(hi), x))


def _min(a, b):
    import torch
    if _is_tensor(a) and _is_tensor(b):
        return torch.minimum(a, b)
    if _is_tensor(a):
        return torch.clamp_max(a, float(b))
    if _is_tensor(b):
        return torch.clamp_max(b, float(a))
    return min(a, b)


def _max(a, b):
    import torch
    if _is_tensor(a) and _is_tensor(b):
        return torch.maximum(a, b)
    if _is_tensor(a):
        return torch.clamp_min(a, float(b))
    if _is_tensor(b):
        return torch.clamp_min(b, float(a))
    return max(a, b)


def _sign(x):
    import torch
    if _is_tensor(x):
        return torch.sign(x)
    return 0.0 if x == 0 else (1.0 if x > 0 else -1.0)


def _sqrt(x):
    import torch
    return torch.sqrt(x) if _is_tensor(x) else math.sqrt(x)


FUNCS = {
    "lerp": _lerp,
    "clamp": _clamp,
    "abs": abs,
    "min": _min,
    "max": _max,
    "sign": _sign,
    "sqrt": _sqrt,
}

# Advertised to the UI for the help line.
FUNCTION_NAMES = sorted(FUNCS.keys())


def compile_formula(expr):
    """Parse and validate a formula, returning an AST ready for eval_formula."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"SD-Slicer: formula syntax error: {e}")
    _validate(tree.body)
    return tree


def _validate(node):
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise ValueError(f"SD-Slicer: operator {type(node.op).__name__} is not allowed in a formula.")
        _validate(node.left)
        _validate(node.right)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise ValueError(f"SD-Slicer: unary operator {type(node.op).__name__} is not allowed.")
        _validate(node.operand)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCS:
            raise ValueError("SD-Slicer: only these functions are allowed: " + ", ".join(FUNCTION_NAMES))
        if node.keywords:
            raise ValueError("SD-Slicer: keyword arguments are not allowed in a formula.")
        for a in node.args:
            _validate(a)
    elif isinstance(node, ast.Name):
        pass  # resolved (and checked) against the namespace at eval time
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("SD-Slicer: only numeric constants are allowed in a formula.")
    else:
        raise ValueError(f"SD-Slicer: disallowed expression element: {type(node).__name__}")


def eval_formula(tree, namespace):
    return _eval(tree.body, namespace)


def _eval(node, ns):
    if isinstance(node, ast.BinOp):
        left = _eval(node.left, ns)
        right = _eval(node.right, ns)
        op = node.op
        if isinstance(op, ast.Add):
            return left + right
        if isinstance(op, ast.Sub):
            return left - right
        if isinstance(op, ast.Mult):
            return left * right
        if isinstance(op, ast.Div):
            return left / right
        if isinstance(op, ast.Pow):
            return left ** right
    if isinstance(node, ast.UnaryOp):
        val = _eval(node.operand, ns)
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.Call):
        args = [_eval(a, ns) for a in node.args]
        return FUNCS[node.func.id](*args)
    if isinstance(node, ast.Name):
        if node.id in ns:
            return ns[node.id]
        raise ValueError(f"SD-Slicer: unknown name in formula: {node.id!r}")
    if isinstance(node, ast.Constant):
        return node.value
    raise ValueError(f"SD-Slicer: disallowed formula element: {type(node).__name__}")
