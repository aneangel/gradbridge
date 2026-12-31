"""Check terminal losses and manually composed CUDA VJPs against complex steps."""

import argparse
import json
from pathlib import Path

import torch
import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import lu_factor, lu_solve

import gradbridge as gb
from benchmarks.bench_dynamics import DT
from benchmarks.bench_physics import host, relative


def objective(case, a, b, load, w, steps):
    if case == "chain":
        q, v, length, mass, inertia = a.T
        mask = np.tril(np.ones((16, 16)))
        for _ in range(steps):
            dx = mask * (length * np.cos(q))
            dy = mask * (length * np.sin(q))
            mat = dx.T @ (mass[:, None] * dx) + dy.T @ (mass[:, None] * dy) + np.diag(inertia)
            bias = dx.T @ (mass * (-dy @ (v * v))) + dy.T @ (mass * (9.81 + dx @ (v * v)))
            v = v + DT * np.linalg.solve(mat, b - bias)
            q = q + DT * v
        return np.sum(w * np.stack((q, v), -1))
    if case == "tridiagonal":
        a = np.diag(a[:, 1]) + np.diag(a[1:, 0], -1) + np.diag(a[:-1, 2], 1)
    factors = lu_factor(a)
    for _ in range(steps):
        b = lu_solve(factors, b) + DT * load
    return np.sum(w * b)


def rollout(case, fw, inputs, steps, guarded):
    pt = fw == "torch"
    xp = torch if pt else jnp
    if guarded and case == "tridiagonal" and steps > 32:
        inputs = [t.astype(float) for t in inputs]
    a, b, load, w = [torch.tensor(t, device="cuda") if pt else jnp.asarray(t) for t in inputs]
    states = []
    if case == "chain":
        op = gb.solver_vjp(case, fw)
        for _ in range(steps):
            states.append(a)
            x = op(a[None], b[None], b[None])[0][0]
            v = a[:, 1] + DT * x
            a = xp.concatenate(((a[:, 0] + DT * v)[:, None], v[:, None], a[:, 2:]), 1)
        loss = (w * a[:, :2]).sum()
        g = xp.concatenate((w, xp.zeros_like(a[:, 2:])), 1)
        db = xp.zeros_like(b)
        for state in reversed(states):
            dv = g[:, 1] + DT * g[:, 0]
            _, da, dt = op(state[None], b[None], (DT * dv)[None])
            g = xp.concatenate((g[:, :1], dv[:, None], g[:, 2:]), 1) + da[0]
            db = db + dt[0]
        return loss, g, db
    if case == "tridiagonal":
        prepare, op = gb.factorized_vjp(case, fw)
        f = prepare(a[..., None])

        def solve(t, z):
            return tuple(y[..., 0] for y in op(f, t[..., None], z[..., None]))
    else:
        options = dict(horizon=steps, max_condition=8) if guarded else {}
        plan = gb.plan_dense(a[None], fw, **options)
        if plan.dtype != a.dtype:
            a, b, load, w = [t.to(plan.dtype) if pt else t.astype(plan.dtype) for t in (a, b, load, w)]

        def solve(t, z):
            return tuple(y[0] for y in plan.apply(plan.factors, t[None], z[None]))

    for _ in range(steps):
        states.append(b)
        b = solve(b, w)[0] + DT * load
    loss = (w * b).sum()
    g = xp.zeros_like(a)
    for state in reversed(states):
        _, da, w = solve(state, w)
        g = g + da
    return loss, g, w


def problem(case, rng):
    n = dict(chain=16, dense=64, large=128, pivot=32, tridiagonal=137)[case]
    if case == "chain":
        limits = [(-2, 2), (-1, 1), (0.15, 0.35), (0.1, 0.8), (0.3, 1)]
        a = np.stack([rng.uniform(lo, hi, n) for lo, hi in limits], 1)
        b = rng.normal(size=n)
    else:
        b = rng.normal(size=(n, 2))
        if case == "tridiagonal":
            a = rng.uniform(-0.005, 0, (n, 3))
            a[:, 1] = 1.01
        elif case == "pivot":
            a = (1.01 * np.eye(n) + rng.normal(size=(n, n)) * 0.0005)[rng.permutation(n)]
        else:
            r = rng.normal(size=(n, n))
            a = 1.005 * np.eye(n) + 0.01 * (r @ r.T) / n
    return a, b, rng.normal(size=b.shape), rng.normal(size=(n, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=911)
    parser.add_argument("--steps", nargs="+", type=int, default=[12, 64, 256])
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    torch.set_float32_matmul_precision("highest")
    assert jax.default_backend() == "gpu" and torch.cuda.is_available()
    rng = np.random.default_rng(args.seed)
    with args.output.open("x") as out:
        for case in ("dense", "large", "pivot", "tridiagonal", "chain"):
            data = problem(case, rng)
            directions = [rng.normal(size=(8, *t.shape)) for t in data[:2]]
            for steps in args.steps:
                for dtype in ("float32", "float64"):
                    inputs = [t.astype(dtype) for t in data]
                    ref = [t.astype(float) for t in inputs]
                    exact = objective(case, *ref, steps)
                    targets = []
                    for i, group in enumerate(directions):
                        values = []
                        for d in group:
                            perturbed = ref.copy()
                            perturbed[i] = ref[i] + 1j * 1e-20 * d
                            values.append(objective(case, *perturbed, steps).imag / 1e-20)
                        targets.append(np.array(values))
                    modes = [False, True] if dtype == "float32" else [False]
                    for fw, guarded in ((fw, mode) for mode in modes for fw in ("torch", "jax")):
                        result = rollout(case, fw, inputs, steps, guarded)
                        compute = str(result[0].dtype)
                        loss, g, db = map(host, result)
                        errors = {"loss": float(abs(loss - exact) / max(abs(exact), 1))}
                        for key, grad, ds, target in zip(("da", "db"), (g, db), directions, targets):
                            projected = ds.reshape(8, -1) @ grad.ravel()
                            errors[key] = relative(projected, target)
                        row = dict(case=case, seed=args.seed, steps=steps, dtype=dtype, fw=fw, errors=errors)
                        row.update(guarded=guarded, compute=compute)
                        print(json.dumps(row, allow_nan=False), file=out, flush=True)
                        print(row, flush=True)
                        if guarded or dtype == "float64":
                            assert max(errors.values()) < (2e-12 if "64" in compute else 5e-6), row


if __name__ == "__main__":
    main()
