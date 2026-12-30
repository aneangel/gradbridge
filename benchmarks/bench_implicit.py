"""Synchronized CUDA solution and two-input VJP against compiled native solvers."""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jl
import numpy as np

import gradbridge as gb
from benchmarks.bench_physics import (
    POLICIES,
    host,
    problem,
    relative,
    reference,
    operation,
    jax_step,
    torch_step,
)


def native(case, framework):
    pt = framework == "torch"
    xp = torch if pt else jnp

    def run(a, b, w):
        original = a.dtype
        a = a.to(b.dtype) if pt else a.astype(b.dtype)
        if case == "pendulum":
            x = b
            for _ in range(3 if b.dtype == xp.float32 else 4):
                x = x - ((x - b) + a * xp.sin(x)) / (1 + a * xp.cos(x))
            v = w / (1 + a * xp.cos(x))
            g = -v * xp.sin(x)
        else:
            if case == "springs":
                eye = torch.eye(16, device=b.device, dtype=b.dtype) if pt else jnp.eye(16, dtype=b.dtype)
                a = eye - a
            if pt:
                lu, piv, _ = torch.linalg.lu_factor_ex(a)
                x = torch.linalg.lu_solve(lu, piv, b)
                v = torch.linalg.lu_solve(lu, piv, w, adjoint=True)
            else:
                factors = jl.lu_factor(a)
                x = jl.lu_solve(factors, b)
                v = jl.lu_solve(factors, w, trans=1)
            g = v @ x.mT
            if case == "solve":
                g = -g
        return x, g.to(original) if pt else g.astype(original), v

    return run


def limit(case, a, b, w):
    if case == "pendulum":
        x = b
        for _ in range(32):
            x = b - a * np.sin(x)
        v = w / (1 + a * np.cos(x))
        return x, -v * np.sin(x), v
    if case == "springs":
        x, g, v = reference("solve", np.eye(16) - a, b, w)
        return x, -g, v
    return reference(case, a, b, w)


def compiled(fn, framework, args):
    if framework == "jax":
        op = jax.jit(fn)
        return lambda: jax.block_until_ready(op(*args))
    op = torch.compile(fn, fullgraph=True, dynamic=False)

    def step():
        out = op(*args)
        torch.cuda.synchronize()
        return out

    return step


def bench(case, policy, seed, rounds, reps):
    storage, compute = POLICIES[policy]
    original = problem(case, seed)
    ts = tuple(torch.tensor(t, device="cuda", dtype=d) for t, d in zip(original, (storage, compute, compute)))
    js = tuple(jax.dlpack.from_dlpack(t) for t in ts)
    rounded = tuple(map(host, ts))
    exact = limit(case, *rounded)
    full = limit(case, *original)
    fixed = reference(case, *rounded)
    methods = {}
    for fw, args in (("jax", js), ("torch", ts)):
        f = operation(case, fw, compute)
        if fw == "jax":
            methods[fw + "_ad"] = jax_step(f, *args)
        else:
            a, b, w = args
            methods[fw + "_ad"] = torch_step(
                torch.compile(f, fullgraph=True, dynamic=False),
                a.detach().requires_grad_(),
                b.detach().requires_grad_(),
                w,
            )
        methods[fw + "_implicit"] = compiled(native(case, fw), fw, args)
        methods[fw + "_gb"] = compiled(gb.solver_vjp(case, fw), fw, args)
    metrics = {}
    for name, step in methods.items():
        outputs = step()
        metrics[name] = {}
        for i, (label, t) in enumerate(zip(("x", "da", "db"), outputs, strict=True)):
            like = (1, 0, 1)[i]
            if isinstance(t, torch.Tensor):
                assert t.is_cuda and t.dtype == ts[like].dtype
            else:
                assert t.device.platform == "gpu" and t.dtype == js[like].dtype
            val = host(t)
            ref = fixed[i] if name.endswith("_ad") else exact[i]
            assert np.isfinite(val).all() and val.shape == ref.shape
            error = relative(val, ref)
            tol = 2e-12 if compute == torch.float64 else 5e-6
            if i == 1:
                tol = max(tol, torch.finfo(storage).eps)
            assert error < tol, (name, label, error, tol)
            metrics[name][label] = dict(
                relative=error,
                original=relative(val, full[i]),
                converged=relative(val, exact[i]),
                max_abs=float(np.max(abs(val - ref))),
            )
    for _ in range(10):
        for step in methods.values():
            step()
    samples = {k: [] for k in methods}
    for i in range(rounds):
        order = list(methods)
        if i // len(order) % 2:
            order.reverse()
        offset = i % len(order)
        for k in order[offset:] + order[:offset]:
            start = time.perf_counter()
            for _ in range(reps):
                methods[k]()
            samples[k].append(1e6 * (time.perf_counter() - start) / reps)
    return dict(
        case=case,
        policy=policy,
        seed=seed,
        reps=reps,
        metrics=metrics,
        samples_us=samples,
        median_us={k: statistics.median(v) for k, v in samples.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--reps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=53)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    assert torch.cuda.is_available() and jax.default_backend() == "gpu"
    meta = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        torch=torch.__version__,
        jax=jax.__version__,
        gpu=torch.cuda.get_device_name(),
    )
    with args.output.open("x") as f:
        for case in ("solve", "springs", "pendulum"):
            for policy in args.policies:
                print(case, policy, flush=True)
                torch.compiler.reset()
                row = bench(case, policy, args.seed, args.rounds, args.reps)
                print(json.dumps(dict(meta, **row), allow_nan=False), file=f, flush=True)
                print(row["median_us"], flush=True)


if __name__ == "__main__":
    main()
