"""Finite-difference derivative rules for any DiffFunction.

Used as the fallback for sources without autodiff (plain NumPy functions) and
as the reference in :func:`gradbridge.gradcheck`. Central differences, so the
cost is ``2 * (number of input elements)`` evaluations -- fine for checking and
small functions, too slow for large models.
"""

from __future__ import annotations

import numpy as np

from . import _convert
from ._core import DiffFunction, split_primals


def default_eps(dtype) -> float:
    dtype = np.dtype(dtype)
    if dtype == np.float64:
        return 1e-6
    if dtype == np.float32:
        return 1e-3
    return 1e-2


def validate_eps(eps):
    e = float(eps)
    if not np.isfinite(e) or e <= 0:
        raise ValueError("finite-difference eps must be finite and positive")
    return e


def _eval_np(fn: DiffFunction, xs):
    # copy=True: the source may return outputs that alias the inputs we perturb in place.
    return [np.array(_convert.to_numpy(o), dtype=np.float64, copy=True) for o in fn.eval(*xs)]


def fd_vjp(fn: DiffFunction, *xs, cts, eps=None):
    """Central-difference VJP of ``fn`` at ``xs`` against cotangents ``cts``."""
    # reshape(-1) must be a view of the actual argument. NumPy otherwise
    # preserves Fortran order and the perturbations land in a temporary.
    xs = [np.array(_convert.to_numpy(x), order="C", copy=True) for x in xs]
    cts = [np.asarray(_convert.to_numpy(c), dtype=np.float64) for c in cts]
    grads = []
    for i, x in enumerate(xs):
        if not np.issubdtype(x.dtype, np.floating):
            grads.append(np.zeros(x.shape, dtype=x.dtype))
            continue
        e = default_eps(x.dtype) if eps is None else validate_eps(eps)
        g = np.zeros(x.shape, dtype=np.float64)
        flat = x.reshape(-1)
        for k in range(flat.size):
            orig = flat[k]
            # A relative step can span whole oscillations at large x.
            # Keep defaults local, allowing enough ULPs for large offsets.
            h = e * max(1.0, abs(float(orig)))
            if eps is None:
                cap = {8: 2.0 ** -16, 4: 2.0 ** -7}.get(x.dtype.itemsize, 2.0 ** -5)
                h = max(min(h, cap), 8 * abs(float(np.spacing(orig))))
            hi, lo = x.dtype.type(float(orig) + h), x.dtype.type(float(orig) - h)
            width = float(hi) - float(lo)
            if not np.isfinite(width) or hi == orig or lo == orig:
                raise ValueError(f"invalid finite-difference perturbation for input {i}, element {k}; "
                                 "adjust eps or use a wider dtype")
            flat[k] = hi
            plus = _eval_np(fn, xs)
            flat[k] = lo
            minus = _eval_np(fn, xs)
            flat[k] = orig
            if len(plus) != len(cts) or len(minus) != len(cts):
                raise ValueError("expected one cotangent per output")
            if any(c.shape != p.shape or p.shape != m.shape for c, p, m in zip(cts, plus, minus)):
                raise ValueError("cotangent shape must match the corresponding output")
            g.reshape(-1)[k] = sum(float(np.sum(c * (p - m))) for c, p, m in zip(cts, plus, minus)) / width
        grads.append(g.astype(x.dtype))
    return tuple(grads)


def fd_jvp(fn: DiffFunction, *xs, tangents, eps=None):
    """Central-difference JVP: directional derivative of ``fn`` along ``tangents``."""
    xs = [np.asarray(_convert.to_numpy(x)) for x in xs]
    ts = [np.asarray(_convert.to_numpy(t), dtype=np.float64) for t in tangents]
    if len(ts) != len(xs) or any(t.shape != x.shape for x, t in zip(xs, ts)):
        raise ValueError("expected one matching tangent per input")
    active = [(x, t) for x, t in zip(xs, ts) if np.issubdtype(x.dtype, np.floating)]
    if not active:
        raise ValueError("directional differences require a floating-point input")

    # Scale a single step along the whole direction so a large primal or a
    # small tangent does not round away the perturbation. Keep the original
    # input dtype: promoting it could select an entirely different function.
    precision = max(np.finfo(x.dtype).eps for x, t in active)
    fourth = eps is None and precision >= np.finfo(np.float32).eps
    if eps is None:
        # Bound the largest displacement independently of the primal
        # magnitude. Binary steps are exactly representable for unit seeds.
        speed = max(float(np.max(np.abs(t), initial=0.)) for _, t in active)
        step = 0.0625 if fourth else 2.0 ** -17
        if precision >= np.finfo(np.float16).eps:
            step = 0.125
        local = step / (speed or 1.)
        h = local
        for x, t in active:
            ulps = np.abs(np.spacing(x).astype(np.float64))
            required = np.divide(8 * ulps, np.abs(t), out=np.zeros_like(t), where=t != 0)
            h = max(h, float(np.max(required, initial=0.)))
        if not np.isfinite(h) or (h > local and any(
            np.any(h * np.abs(t) > np.maximum(step, 16 * np.abs(np.spacing(x).astype(np.float64))))
            for x, t in active
        )):
            raise ValueError("direction cannot be resolved locally; adjust eps or use a wider dtype")
    else:
        h = validate_eps(eps)

    def sample(step):
        args = []
        for x, t in zip(xs, ts):
            if not np.issubdtype(x.dtype, np.floating):
                args.append(x)
                continue
            shifted = np.asarray(x + step * t, dtype=x.dtype)
            if not np.isfinite(shifted).all() or np.any((t != 0) & (shifted == x)):
                raise ValueError("invalid directional perturbation; adjust eps or use a wider dtype")
            args.append(shifted)
        return [np.array(_convert.to_numpy(o), copy=True) for o in fn.eval(*args)]

    plus = sample(h)

    def checked(step):
        values = sample(step)
        if len(plus) != len(values) or any(
            p.shape != v.shape or p.dtype != v.dtype for p, v in zip(plus, values)
        ):
            raise ValueError("output structure changed during finite differences")
        return values

    minus = checked(-h)
    if fourth:
        # A wider stencil allows a larger step at low precision, reducing
        # cancellation while eliminating the leading O(h**2) error.
        far_plus, far_minus = checked(2 * h), checked(-2 * h)
    result = []
    for i, (p, m) in enumerate(zip(plus, minus)):
        if not np.issubdtype(p.dtype, np.floating):
            raise TypeError("numerical JVP requires real floating-point outputs")
        diff = p.astype(np.float64) - m
        if fourth:
            diff = (8 * diff - (far_plus[i].astype(np.float64) - far_minus[i])) / 6
        result.append((diff / (2 * h)).astype(p.dtype))
    return tuple(result)


def fd_vjp_function(fn: DiffFunction, eps=None) -> DiffFunction:
    """A DiffFunction ``g(*xs, *cts)`` computing ``fn``'s VJP by finite differences.

    Its own VJP is again finite differences, so arbitrary order works (with
    rapidly growing cost and noise).
    """

    def g_eval(*args):
        xs, cts = split_primals(fn, args)
        return fd_vjp(fn, *xs, cts=cts, eps=eps)

    g = DiffFunction(
        g_eval,
        framework=f"finite-differences({fn.framework})",
        name=f"{fn.name}_fdvjp",
        n_outputs=fn.n_inputs,
    )
    g._vjp_factory = lambda: fd_vjp_function(g, eps=eps)
    return g


def fd_jvp_function(fn: DiffFunction, eps=None) -> DiffFunction:
    def h_eval(*args):
        k = len(args) // 2
        return fd_jvp(fn, *args[:k], tangents=args[k:], eps=eps)

    h = DiffFunction(h_eval, framework=f"finite-differences({fn.framework})", name=f"{fn.name}_fdjvp")
    h._vjp_factory = lambda: fd_vjp_function(h, eps=eps)
    return h
