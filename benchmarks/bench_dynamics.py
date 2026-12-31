"""Compare recurrent CUDA steps, including local implicit VJPs and reusable factors."""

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
from benchmarks.bench_physics import host, relative

CASES = {
    "dense32": (256, 32),
    "dense64": (128, 64),
    "dense128": (64, 128),
    "tridiagonal": (2048, 128),
    "chain": (1024, 16),
}
DT = 0.002
DENSE_CONTROLS = ("combined", "chol", "map", "chol_map", "outer", "chol_outer")


def data(case, seed):
    rng = np.random.default_rng(seed)
    m, n = CASES[case]
    if case == "chain":
        a = np.stack(
            [
                rng.uniform(lo, hi, (m, n))
                for lo, hi in ((-1, 1), (-0.8, 0.8), (0.12, 0.25), (0.2, 0.6), (0.5, 1))
            ],
            -1,
        )
        shape = (m, n)
    elif case == "tridiagonal":
        a = rng.uniform(-0.12, -0.02, (n, 3, m))
        a[0, 0] = a[-1, 2] = 0
        a[:, 1] = 1.05 - a[:, 0] - a[:, 2]
        shape = (n, 2, m)
    else:
        r = rng.normal(size=(m, n, n))
        a = 1.05 * np.eye(n) + 0.075 * (r @ r.swapaxes(-1, -2)) / n
        shape = (m, n, 2)
    return a, *rng.normal(size=(3, *shape))


def symmetric_dense(pt, mode):
    xp = torch if pt else jnp

    def prepare(a):
        if mode in ("map", "outer", "chol_map", "chol_outer"):
            matrix = a.double() if pt else a.astype(xp.float64)
            if mode in ("chol_map", "chol_outer"):
                factor = xp.linalg.cholesky(matrix)
                n = matrix.shape[-1]
                if pt:
                    eye = torch.eye(n, device=a.device, dtype=matrix.dtype).expand_as(matrix)
                    return torch.cholesky_solve(eye, factor)
                eye = jnp.broadcast_to(jnp.eye(n, dtype=matrix.dtype), matrix.shape)
                return jl.cho_solve((factor, True), eye)
            return xp.linalg.inv(matrix)
        if mode == "chol":
            return xp.linalg.cholesky(a)
        return torch.linalg.lu_factor(a) if pt else jl.lu_factor(a)

    def apply(f, b, w):
        pair = xp.concatenate((b, w), -1)
        if mode in ("map", "chol_map", "outer", "chol_outer"):
            y = (f @ pair.double()).to(b.dtype) if pt else (f @ pair.astype(xp.float64)).astype(b.dtype)
        elif mode == "chol":
            y = torch.cholesky_solve(pair, f) if pt else jl.cho_solve((f, True), pair)
        else:
            y = torch.linalg.lu_solve(*f, pair) if pt else jl.lu_solve(f, pair)
        x, v = y[..., :2], y[..., 2:]
        if mode in ("outer", "chol_outer"):
            da = -v[..., :1] * x[:, None, :, 0] - v[..., 1:] * x[:, None, :, 1]
            return x, da, v
        return x, -v @ x.mT, v

    return prepare, apply


def dense(pt):
    def prepare(a):
        if pt:
            return torch.linalg.lu_factor(a)
        return jl.lu_factor(a)

    def apply(f, b, w):
        if pt:
            x = torch.linalg.lu_solve(*f, b)
            v = torch.linalg.lu_solve(*f, w, adjoint=True)
        else:
            x = jl.lu_solve(f, b)
            v = jl.lu_solve(f, w, trans=1)
        return x, -v @ x.mT, v

    return prepare, apply


def bands(pt, direct=False):
    xp = torch if pt else jnp

    def roll(x, k):
        return xp.roll(x, k, 0)

    def prepare(a):
        lower, d, u = a[:, 0], a[:, 1], a[:, 2]
        if direct:
            return lower, d, u
        lower, u = xp.stack((lower, roll(u, 1)), 1), xp.stack((u, roll(lower, -1)), 1)
        d = xp.stack((d, d), 1)
        levels = []
        k = 1
        while k < a.shape[0]:
            p = -lower / roll(d, k)
            q = -u / roll(d, -k)
            levels.append((p, q))
            d = d + p * roll(u, k) + q * roll(lower, -k)
            lower, u = p * roll(lower, k), q * roll(u, -k)
            k *= 2
        return levels, d

    def apply(f, b, w):
        if direct:
            lower, d, u = f

            def solve(lo, up, rhs):
                return jax.lax.linalg.tridiagonal_solve(lo.T, d.T, up.T, rhs.transpose(2, 0, 1)).transpose(
                    1, 2, 0
                )

            x = solve(lower, u, b)
            v = solve(roll(u, 1), roll(lower, -1), w)
        else:
            levels, d = f
            y = xp.stack((b, w), 1)
            for i, (p, q) in enumerate(levels):
                y = y + p[:, :, None] * roll(y, 2**i) + q[:, :, None] * roll(y, -(2**i))
            y = y / d[:, :, None]
            x, v = y[:, 0], y[:, 1]
        diag = -(v * x).sum(1)
        lower = -(v * roll(x, 1)).sum(1)
        upper = -(v * roll(x, -1)).sum(1)
        zero = xp.zeros_like(diag[:1])
        cat = xp.cat if pt else xp.concatenate
        return x, xp.stack((cat((zero, lower[1:])), diag, cat((upper[:-1], zero))), 1), v

    return prepare, apply


def chain(pt):
    xp = torch if pt else jnp

    def run(a, b, w):
        q, v, length, m, j = (a[..., i] for i in range(5))
        tail = xp.flip(xp.cumsum(xp.flip(m, (1,)), 1), (1,))
        mass = xp.minimum(tail[:, :, None], tail[:, None, :])
        angle = q[:, :, None] - q[:, None, :]
        c, s = xp.cos(angle), xp.sin(angle)
        d = mass * length[:, :, None] * length[:, None, :]
        eye = torch.eye(16, device=b.device, dtype=b.dtype) if pt else jnp.eye(16, dtype=b.dtype)
        matrix = d * c + j[:, :, None] * eye
        rhs = b - 9.81 * tail * length * xp.sin(q) - (d * s * (v * v)[:, None, :]).sum(2)
        pair = xp.linalg.solve(matrix, xp.stack((rhs, w), -1))
        x, z = pair[..., 0], pair[..., 1]
        h = c * x[:, None, :] + s * (v * v)[:, None, :]
        dh = -s * x[:, None, :] + c * (v * v)[:, None, :]
        t = d * z[:, :, None]
        gravity = 9.81 * z * tail
        dq = (t * dh).sum(1) - (t * dh).sum(2) - gravity * length * xp.cos(q)
        dv = -2 * v * (t * s).sum(1)
        dl = -((t * h).sum(1) + (t * h).sum(2)) / length - gravity * xp.sin(q)
        co, si = xp.cos(q) * length, xp.sin(q) * length
        dm = -xp.cumsum(z * co, 1) * xp.cumsum(co * x - si * v * v, 1) - xp.cumsum(z * si, 1) * (
            9.81 + xp.cumsum(si * x + co * v * v, 1)
        )
        return x, xp.stack((dq, dv, dl, dm, -z * x), -1), z

    return run


def chain_reference(a, b, w):
    # Differentiate endpoint kinematics directly, without the tail-mass formulas.
    state, torque = (torch.tensor(t, dtype=torch.float64, requires_grad=True) for t in (a, b))
    q, v, length, m, j = state.unbind(-1)
    mask = torch.ones(16, 16, dtype=q.dtype).tril()
    hx, hy = length * q.cos(), length * q.sin()
    dx, dy = hx[:, None, :] * mask, hy[:, None, :] * mask
    matrix = dx.mT @ (m[..., None] * dx) + dy.mT @ (m[..., None] * dy) + torch.diag_embed(j)
    ax = (-hy * v * v).cumsum(-1)
    ay = (hx * v * v).cumsum(-1) + 9.81
    rhs = torque - (dx * (m * ax)[..., None] + dy * (m * ay)[..., None]).sum(1)
    x = torch.linalg.solve(matrix, rhs[..., None])[..., 0]
    return tuple(host(t) for t in (x, *torch.autograd.grad(x, (state, torque), torch.tensor(w))))


def reference(case, a, b, w):
    if case == "chain":
        return chain_reference(a, b, w)
    if case == "tridiagonal":
        from scipy.linalg import solve_banded

        lo, d, up = a[:, 0], a[:, 1], a[:, 2]

        def solve(lower, u, rhs):
            band = np.stack((np.roll(u, 1, 0), d, np.roll(lower, -1, 0)), 1).transpose(2, 1, 0)
            return np.stack(
                [solve_banded((1, 1), mat, r) for mat, r in zip(band, rhs.transpose(2, 0, 1))], -1
            )

        x = solve(lo, up, b)
        v = solve(np.roll(up, 1, 0), np.roll(lo, -1, 0), w)
        g = np.stack([-(v * np.roll(x, k, 0)).sum(1) for k in (1, 0, -1)], 1)
        g[0, 0] = g[-1, 2] = 0
        return x, g, v
    x = np.linalg.solve(a, b)
    v = np.linalg.solve(a.swapaxes(1, 2), w)
    return x, -v @ x.swapaxes(1, 2), v


def advance(xp, state, x, load, art):
    if art:
        v = state[..., 1] + DT * x
        cat = xp.cat if xp is torch else xp.concatenate
        return cat(((state[..., 0] + DT * v)[..., None], v[..., None], state[..., 2:]), -1)
    return x + DT * load


def method(case, fw, mode, args):
    pt = fw == "torch"
    xp = torch if pt else jnp
    art = case == "chain"
    a, b, w, load = args

    def compile_fn(f):
        return torch.compile(f, fullgraph=True, dynamic=False) if pt else jax.jit(f)

    def sync(t):
        if pt:
            torch.cuda.synchronize()
        else:
            jax.block_until_ready(t)

    setup = []
    strategy = mode
    if art:
        op = chain(pt) if mode == "native" else gb.solver_vjp(case, fw)
        factors = None
    elif mode == "auto":
        for i in range(13):
            start = time.perf_counter()
            plan = gb.plan_dense(a, fw)
            sync(plan.factors)
            if i:
                setup.append(1e6 * (time.perf_counter() - start))
        factors, op = plan.factors, plan.apply
        strategy = plan.strategy
        print(plan.strategy, plan.condition_bound, flush=True)
    else:
        if mode in DENSE_CONTROLS:
            prep, op = symmetric_dense(pt, mode)
        elif mode == "gb":
            prep, op = gb.factorized_vjp("dense" if case.startswith("dense") else case, fw)
        else:
            prep, op = dense(pt) if case.startswith("dense") else bands(pt, mode == "direct")
        prepare = compile_fn(prep)
        factors = prepare(a)
        sync(factors)
        for _ in range(12):
            start = time.perf_counter()
            factors = prepare(a)
            sync(factors)
            setup.append(1e6 * (time.perf_counter() - start))

    def step(f, state, b, w, load):
        x, g, v = op(state, b, w) if art else op(f, state, w)
        return advance(xp, state, x, load, art), x, g, v

    run = compile_fn(step)
    initial = a if art else b

    def rollout(count, check=None, rebuild=False):
        state = initial
        current = factors
        if rebuild:
            current = gb.plan_dense(a, fw).factors if mode == "auto" else prepare(a)
        for i in range(count):
            out = run(current, state, b, w, load)
            sync(out)
            state = out[0]
            if check is not None:
                check(i, out)

    return rollout, setup, strategy


def bench(case, dtype, seed, steps, rounds, direct):
    ts = tuple(torch.tensor(t, device="cuda", dtype=dtype) for t in data(case, seed))
    js = tuple(jax.dlpack.from_dlpack(t) for t in ts)
    a, b, w, load = map(host, ts)
    art = case == "chain"
    state = a if art else b
    refs = []
    for _ in range(steps):
        x, g, v = reference(case, state if art else a, b if art else state, w)
        state = advance(np, state, x, load, art)
        refs.append((state, x, g, v))
    methods = {}
    strategies = {}
    setup = {}
    errors = {}
    for fw, args in (("jax", js), ("torch", ts)):
        modes = ["native", "gb"]
        if case.startswith("dense"):
            assert np.array_equal(a, a.swapaxes(-1, -2))
            np.linalg.cholesky(a)
            modes = [*DENSE_CONTROLS, "auto"]
        if direct and case == "tridiagonal" and fw == "jax":
            modes.append("direct")
        for mode in modes:
            name = fw + "_" + mode
            print(case, dtype, name, flush=True)
            run, setup[name], strategies[name] = method(case, fw, mode, args)
            methods[name] = run
            metrics = {}

            def check(i, out, metrics=metrics, name=name):
                for k, (value, ref) in enumerate(zip(out, refs[i], strict=True)):
                    if isinstance(value, torch.Tensor):
                        assert value.is_cuda and value.dtype == dtype
                    else:
                        assert value.device.platform == "gpu" and value.dtype == js[0].dtype
                    val = host(value)
                    assert val.shape == ref.shape and np.isfinite(val).all()
                    label = ("state", "x", "da", "db")[k]
                    parts = (
                        list(zip("qvlmj", val.transpose(2, 0, 1), ref.transpose(2, 0, 1)))
                        if art and k == 2
                        else [(label, val, ref)]
                    )
                    for key, actual, target in parts:
                        err = relative(actual, target)
                        metrics[key] = max(metrics.get(key, 0), err)
                        assert err < (2e-12 if dtype == torch.float64 else 5e-6), (name, i, key, err)

            run(steps, check)
            if case.startswith("dense"):
                run(steps, check, rebuild=True)
            errors[name] = metrics
    samples = {k: [] for k in methods}
    totals = {k: [] for k in methods} if case.startswith("dense") else {}
    for i in range(rounds):
        keys = list(methods)
        if (i // len(keys)) % 2:
            keys.reverse()
        j = i % len(keys)
        order = (True, False) if i % 2 else (False, True)
        for key in keys[j:] + keys[:j]:
            for rebuild in order if totals else (False,):
                start = time.perf_counter()
                methods[key](steps, rebuild=rebuild)
                elapsed = 1e6 * (time.perf_counter() - start)
                if rebuild:
                    totals[key].append(elapsed)
                else:
                    samples[key].append(elapsed / steps)
    comparisons = {}
    rng = np.random.default_rng(seed)
    idx = rng.integers(rounds, size=(4000, rounds))
    for fw in ("jax", "torch"):
        target = fw + ("_auto" if case.startswith("dense") else "_gb")
        for key, values in samples.items():
            if not key.startswith(fw) or key == target:
                continue
            a, b = np.asarray(values), np.asarray(samples[target])
            ratios = np.median(a[idx], 1) / np.median(b[idx], 1)
            comparisons[key] = dict(
                target=target,
                speedup=np.median(a) / np.median(b),
                interval=np.quantile(ratios, [0.025, 0.975]).tolist(),
            )
        if case.startswith("dense"):
            candidates = [fw + "_" + mode for mode in DENSE_CONTROLS]
            native = [np.asarray(samples[key]) for key in candidates]
            b = np.asarray(samples[target])
            ratios = np.minimum.reduce([np.median(a[idx], 1) for a in native]) / np.median(b[idx], 1)
            best = min(candidates, key=lambda key: statistics.median(samples[key]))

            def total(key):
                return statistics.median(totals[key])

            elapsed = [np.median(np.asarray(totals[k])[idx], 1) for k in candidates]
            full = np.minimum.reduce(elapsed) / np.median(np.asarray(totals[target])[idx], 1)

            comparisons[fw + "_best"] = dict(
                target=target,
                baseline=best,
                speedup=statistics.median(samples[best]) / np.median(b),
                interval=np.quantile(ratios, [0.025, 0.975]).tolist(),
                including_setup=min(map(total, candidates)) / total(target),
                setup_baseline=min(candidates, key=total),
                setup_interval=np.quantile(full, [0.025, 0.975]).tolist(),
            )
    return dict(
        comparisons=comparisons,
        strategies=strategies,
        case=case,
        shape=CASES[case],
        dtype=str(dtype),
        seed=seed,
        steps=steps,
        errors=errors,
        setup_us=setup,
        total_us=totals,
        samples_us=samples,
        median_us={k: statistics.median(v) for k, v in samples.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--direct", action="store_true")
    p.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--rounds", type=int, default=40)
    p.add_argument("--seed", type=int, default=53)
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    # One compiled step per control, with distinct first and recurrent input aliases.
    torch._dynamo.config.recompile_limit = max(32, torch._dynamo.config.recompile_limit)
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    assert jax.default_backend() == "gpu" and torch.cuda.is_available()
    meta = dict(
        torch=torch.__version__,
        jax=jax.__version__,
        gpu=torch.cuda.get_device_name(),
        dirty=bool(subprocess.check_output(["git", "status", "--porcelain"])),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    )
    with args.output.open("x") as f:
        for case in args.cases:
            for dtype in (torch.float32, torch.float64):
                torch.compiler.reset()
                row = bench(case, dtype, args.seed, args.steps, args.rounds, args.direct)
                print(json.dumps(dict(meta, **row), allow_nan=False), file=f, flush=True)
                print(row["median_us"], flush=True)


if __name__ == "__main__":
    main()
