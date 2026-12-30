"""Gradient checking that works the same way for every framework.

``gradcheck`` compares a function's analytic VJP (any order) against central
finite differences. ``compare`` checks that two implementations -- say the same
model in JAX and in PyTorch -- agree on values and gradients.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from . import _convert, _fd
from ._core import _checking, as_diff_function


@dataclass
class InputCheck:
    index: int
    shape: tuple
    max_abs_err: float
    max_rel_err: float
    ok: bool


@dataclass
class GradcheckReport:
    name: str
    order: int
    inputs: List[InputCheck] = field(default_factory=list)
    note: str = ""

    @property
    def passed(self) -> bool:
        return all(c.ok for c in self.inputs)

    def __bool__(self) -> bool:
        return self.passed

    def __str__(self) -> str:
        status = "PASSED" if self.passed else "FAILED"
        lines = [f"gradcheck '{self.name}' (order {self.order}): {status}"]
        if self.note:
            lines.append(f"  {self.note}")
        lines.append(f"  {'input':>5}  {'shape':<14} {'max abs err':>12} {'max rel err':>12}  ok")
        for c in self.inputs:
            lines.append(
                f"  {c.index:>5}  {str(c.shape):<14} {c.max_abs_err:>12.3e} {c.max_rel_err:>12.3e}  {'yes' if c.ok else 'NO'}"
            )
        return "\n".join(lines)


def _np(x):
    # Snapshot outputs before another evaluation can reuse their storage.
    value = np.array(_convert.to_numpy(x), copy=True)
    if np.iscomplexobj(value):
        raise TypeError("gradient checks require real arrays; complex derivatives are unsupported")
    return value


@contextmanager
def _validation():
    token = _checking.set(True)
    try:
        yield
    finally:
        _checking.reset(token)


def _validate_args(args, rtol, atol):
    if not any(np.issubdtype(x.dtype, np.floating) and x.size for x in args):
        raise ValueError("provide at least one nonempty real floating-point input")
    if not all(np.isfinite(x).all() for x in args):
        raise ValueError("gradient checks require finite inputs")
    if not all(np.isfinite(t) and t >= 0 for t in (rtol, atol)):
        raise ValueError("tolerances must be finite and nonnegative")


def _matches_layout(values, refs):
    return len(values) == len(refs) and all(x.shape == ref.shape for x, ref in zip(values, refs))


def _finite(values):
    return all(np.isfinite(x).all() for x in values)


def _checkable(outputs):
    return _finite(outputs) and any(np.issubdtype(x.dtype, np.floating) and x.size for x in outputs)


def _random_like(rng, arrays):
    return [
        rng.standard_normal(np.shape(a)).astype(a.dtype) if np.issubdtype(a.dtype, np.floating) else np.zeros_like(a)
        for a in arrays
    ]


@_validation()
def gradcheck(
    fn,
    *xs,
    order: int = 1,
    eps: Optional[float] = None,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    seed: int = 0,
    raise_on_fail: bool = False,
) -> GradcheckReport:
    """Check ``fn``'s order-``order`` reverse-mode derivative against finite differences.

    Use float64 inputs: float32 finite differences are too noisy for tight
    tolerances. Order 2 checks the VJP-of-VJP (Hessian-vector products), the
    same way ``torch.autograd.gradgradcheck`` does.
    """
    dfn = as_diff_function(fn)
    rng = np.random.default_rng(seed)
    args = [_np(x) for x in xs]
    _validate_args(args, rtol, atol)
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("order must be a positive integer")
    if eps is not None:
        _fd.validate_eps(eps)

    report = GradcheckReport(name=dfn.name, order=order)

    def fail(reason):
        report.note = reason
        report.inputs = [InputCheck(i, x.shape, np.inf, np.inf, False) for i, x in enumerate(args)]
        if raise_on_fail:
            raise AssertionError(str(report))
        return report

    target = dfn
    for level in range(order):
        outs = [_np(o) for o in target.eval(*args)]
        if not _checkable(outs):
            return fail("expected finite outputs with at least one nonempty floating-point array")
        cts = _random_like(rng, outs)
        rule = target.vjp_function
        if level + 1 < order:
            args += cts
            target = rule

    analytic = [_np(g) for g in rule.eval(*args, *cts)]
    if not _matches_layout(analytic, args):
        return fail(f"expected VJP shapes {[x.shape for x in args]}, got {[x.shape for x in analytic]}")
    if not _finite(analytic):
        return fail("nonfinite VJP")
    numeric = _fd.fd_vjp(target, *args, cts=cts, eps=eps)
    if not _finite(numeric):
        return fail("nonfinite finite-difference reference")

    notes = []
    if any(a.dtype == np.float32 for a in args):
        notes.append("float32 inputs: finite differences are noisy, prefer float64")
    if rule.framework.startswith("finite-differences("):
        notes.append("both sides use finite differences; this is not an independent derivative check")
    report.note = "; ".join(notes)
    for i, (a, n, x) in enumerate(zip(analytic, numeric, args)):
        a = a.astype(np.float64)
        n = np.asarray(n, dtype=np.float64)
        err = np.abs(a - n)
        abs_err = float(np.max(err, initial=0.0))
        denom = np.maximum(np.abs(n), atol)
        relative = np.divide(err, denom, out=np.zeros_like(err), where=denom != 0)
        rel_err = float(np.max(np.where((denom == 0) & (err != 0), np.inf, relative), initial=0.0))
        ok = bool(np.allclose(a, n, rtol=rtol, atol=atol))
        report.inputs.append(InputCheck(i, x.shape, abs_err, rel_err, ok))
    if raise_on_fail and not report.passed:
        raise AssertionError(str(report))
    return report


@dataclass
class CompareReport:
    name_a: str
    name_b: str
    max_value_err: float
    max_grad_err: float
    passed: bool

    def __bool__(self) -> bool:
        return self.passed

    def __str__(self) -> str:
        status = "MATCH" if self.passed else "MISMATCH"
        return (
            f"compare '{self.name_a}' vs '{self.name_b}': {status}  "
            f"(max value err {self.max_value_err:.3e}, max grad err {self.max_grad_err:.3e})"
        )


@_validation()
def compare(fn_a, fn_b, *xs, rtol: float = 1e-5, atol: float = 1e-7, seed: int = 0) -> CompareReport:
    """Check that two implementations agree on outputs and on VJPs at ``xs``."""
    a, b = as_diff_function(fn_a), as_diff_function(fn_b)
    rng = np.random.default_rng(seed)
    args = [_np(x) for x in xs]
    _validate_args(args, rtol, atol)
    oa = [_np(o) for o in a.eval(*args)]
    ob = [_np(o) for o in b.eval(*args)]
    if not _matches_layout(oa, ob) or not _checkable(oa) or not _checkable(ob):
        return CompareReport(a.name, b.name, float("inf"), float("inf"), False)

    def max_error(left, right):
        return max(float(np.max(np.abs(x.astype(np.float64) - y.astype(np.float64)), initial=0.0))
                   for x, y in zip(left, right))

    val_err = max_error(oa, ob)
    cts = _random_like(rng, oa)
    ga = [_np(g) for g in a.vjp_function.eval(*args, *cts)]
    gb = [_np(g) for g in b.vjp_function.eval(*args, *cts)]
    if not _matches_layout(ga, args) or not _matches_layout(gb, args) or not _finite(ga) or not _finite(gb):
        return CompareReport(a.name, b.name, val_err, float("inf"), False)
    grad_err = max_error(ga, gb)
    ok = all(np.allclose(x, y, rtol=rtol, atol=atol) for x, y in zip(oa, ob)) and all(
        np.allclose(x, y, rtol=rtol, atol=atol) for x, y in zip(ga, gb)
    )
    return CompareReport(a.name, b.name, val_err, grad_err, ok)
