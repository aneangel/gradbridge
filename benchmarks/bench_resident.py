"""Compare complete FP64 dense trajectories with one wait per timed group."""

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jl
import numpy as np

import gradbridge as gb
from benchmarks.bench_physics import host, relative


def inputs(batch, n, steps, seed):
    rng = np.random.default_rng(seed)
    r = rng.normal(size=(batch, n, n))
    a = 1.005 * np.eye(n) + (0.012 / n) * (r @ r.swapaxes(-1, -2))
    b, w = rng.normal(size=(2, batch, n, 2))
    return a, b, rng.normal(scale=0.002, size=(batch, steps, n, 2)), w


def reference(a, b, inc, w):
    # Separate forward and reverse sweeps, with explicit transpose solves.
    from scipy.linalg import lu_factor, lu_solve

    out = []
    for m, s, loads, g in zip(a, b, inc, w, strict=True):
        lu = lu_factor(m)
        xs = []
        for load in loads:
            x = lu_solve(lu, s)
            s = x + load
            xs.append(x)
        da = np.zeros_like(m)
        di = []
        for x in reversed(xs):
            di.append(g)
            g = lu_solve(lu, g, trans=1)
            da -= g @ x.T
        out.append((s, da, g, di[::-1]))
    return tuple(np.stack(v) for v in zip(*out, strict=True))


def native(fw, mode, symmetric=True):
    pt = fw == "torch"
    xp = torch if pt else jnp

    chunk = int(mode.split("_")[-1]) if mode.startswith(("block_", "time_")) else 0

    def prepare(a):
        if chunk or mode in ("inverse", "compiled"):
            return torch.linalg.inv_ex(a)[0] if pt else jnp.linalg.inv(a)
        if mode == "cholesky":
            if pt:
                l = torch.linalg.cholesky_ex(a)[0]
                eye = torch.eye(a.shape[1], device=a.device, dtype=a.dtype).expand_as(a)
                y = torch.linalg.solve_triangular(l, eye, upper=False)
                return torch.linalg.solve_triangular(l.mT, y, upper=True)
            eye = jnp.broadcast_to(jnp.eye(a.shape[1], dtype=a.dtype), a.shape)
            return jl.cho_solve((jnp.linalg.cholesky(a), True), eye)
        return torch.linalg.cholesky_ex(a)[0] if pt else jnp.linalg.cholesky(a)

    def multiply(matrix, state):
        if symmetric:
            return matrix @ state
        return xp.concatenate((matrix @ state[..., :2], matrix.swapaxes(1, 2) @ state[..., 2:]), -1)

    if pt and mode == "compiled":

        @torch.compile(fullgraph=True, dynamic=False)
        def compiled_step(matrix, state, load):
            y = multiply(matrix, state)
            return torch.cat((y[..., :2] + load, y[..., 2:]), -1), y

    if pt and chunk:

        @torch.compile(fullgraph=True, dynamic=False)
        def compiled_block(matrix, state, loads):
            values = []
            for k in range(loads.shape[1]):
                y = multiply(matrix, state)
                state = y + loads[:, k]
                values.append(y)
            return state, torch.stack(values, 1)

    def rollout(f, b, inc, w):
        def step(pair, load):
            if mode == "triangular":
                if pt:
                    y = torch.linalg.solve_triangular(f, pair, upper=False)
                    y = torch.linalg.solve_triangular(f.mT, y, upper=True)
                else:
                    y = jl.cho_solve((f, True), pair)
            else:
                y = multiply(f, pair)
            return xp.concatenate((y[..., :2] + load, y[..., 2:]), -1), y

        pair = xp.concatenate((b, w), -1)
        if pt and chunk:
            loads = torch.cat((inc, torch.zeros_like(inc)), -1)
            values = []
            for k in range(0, inc.shape[1], chunk):
                pair, y = compiled_block(f, pair, loads[:, k:k + chunk])
                values.append(y)
            history = torch.cat(values, 1)
        elif pt:
            values = []
            for k in range(inc.shape[1]):
                if mode == "compiled":
                    pair, y = compiled_step(f, pair, inc[:, k])
                else:
                    pair, y = step(pair, inc[:, k])
                values.append(y)
            history = torch.stack(values, 1)
        else:
            pair, values = jax.lax.scan(step, pair, inc.swapaxes(0, 1), unroll=chunk or (4 if mode == "compiled" else 1))
            if mode.startswith("time_"):
                v = values[::-1, ..., 2:]
                da = -jnp.einsum("tbik,tbjk->bij", v, values[..., :2])
                di = jnp.concatenate((v[1:].swapaxes(0, 1), w[:, None]), 1)
                return pair[..., :2], da, pair[..., 2:], di
            history = values.swapaxes(0, 1)
        x = history[..., :2]
        v = xp.flip(history[..., 2:], (1,))
        da = -xp.einsum("btik,btjk->bij", v, x)
        return pair[..., :2], da, pair[..., 2:], xp.concatenate((v[:, 1:], w[:, None]), 1)

    return prepare, rollout


def build(fw, mode, args, rebuild, symmetric=True):
    if mode in ("resident", "checked"):
        prep, run = gb.resident_dense(fw, diagnostics=mode == "checked")
    else:
        prep, run = native(fw, mode, symmetric)
    a, b, inc, w = args

    def complete(a, b, inc, w):
        return run(prep(a), b, inc, w)

    fn = complete if rebuild else run
    if not rebuild:
        args = (prep(a), b, inc, w)
    if fw == "jax":
        compiled = jax.jit(fn).lower(*args).compile()
        jax.block_until_ready(compiled(*args))

        def invoke():
            return compiled(*args)

        return invoke

    # Capture the complete native and custom workloads on the same stream.
    for _ in range(3):
        fn(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = fn(*args)

    # Captured graphs retain addresses. Keep every input, including prepared factors, alive.
    def replay(inputs=args):
        graph.replay()
        return result

    return replay


def bench(fw, arrays, refs, rounds, group, seed):
    pt = fw == "torch"
    args = tuple(torch.tensor(t, device="cuda") if pt else jax.device_put(t) for t in arrays)
    batch, steps, n, _ = args[2].shape
    methods = {}
    errors = {}
    per_system = {}
    modes = ["inverse", "cholesky", "triangular", "compiled", "resident"]
    symmetric = np.array_equal(arrays[0], arrays[0].swapaxes(1, 2))
    if not symmetric:
        modes = ["inverse", "compiled", "resident"]
    if pt:
        modes += ["block_4", "block_12"] if steps == 12 else ["block_4", "block_8", "block_16"]
    else:
        modes += [f"{layout}_{k}" for layout in ("block", "time") for k in (8, 16, 32)]
    for mode in modes:
        for rebuild in (True, False):
            key = mode + ("_total" if rebuild else "_reuse")
            fn = build(fw, mode, args, rebuild, symmetric)
            methods[key] = fn
            values = fn()
            actual = tuple(host(x) for x in values)
            metrics = [relative(x, y) for x, y in zip(actual, refs, strict=True)]
            peak = max(relative(u, v) for x, y in zip(actual, refs, strict=True)
                       for u, v in zip(x, y, strict=True))
            assert np.isfinite(peak) and peak < 2e-12, (key, peak)
            per_system[key] = peak
            assert max(metrics) < 2e-12 and np.isfinite(metrics).all(), (key, metrics)
            errors[key] = metrics

    samples = {key: [] for key in methods}
    for i in range(rounds):
        keys = list(methods)
        if i // len(keys) % 2:
            keys.reverse()
        k = i % len(keys)
        for key in keys[k:] + keys[:k]:
            start = time.perf_counter()
            values = [methods[key]() for _ in range(group)]
            if pt:
                torch.cuda.current_stream().synchronize()
            else:
                jax.block_until_ready(values)
            samples[key].append((time.perf_counter() - start) * 1e6 / group)
            del values
    # Exercise the graphs again after the allocator has seen all other variants.
    for key, fn in methods.items():
        metrics = [relative(host(x), y) for x, y in zip(fn(), refs, strict=True)]
        assert max(metrics) < 2e-12 and np.isfinite(metrics).all(), (key, metrics)
    medians = {k: statistics.median(v) for k, v in samples.items()}
    comparisons = {}
    idx = np.random.default_rng(seed).integers(rounds, size=(4000, rounds))
    for suffix in ("total", "reuse"):
        keys = [k for k in methods if k.endswith(suffix) and not k.startswith("resident")]
        target = "resident_" + suffix
        baseline = min(keys, key=medians.get)
        native_samples = [np.median(np.asarray(samples[k])[idx], 1) for k in keys]
        ratios = np.minimum.reduce(native_samples) / np.median(np.asarray(samples[target])[idx], 1)
        comparisons[suffix] = dict(
            baseline=baseline,
            speedup=medians[baseline] / medians[target],
            interval=np.quantile(ratios, [0.025, 0.975]).tolist(),
        )
    return dict(
        fw=fw,
        seed=seed,
        batch=batch,
        n=n,
        steps=steps,
        group=group,
        errors=errors,
        per_system=per_system,
        median_us=medians,
        samples_us=samples,
        comparisons=comparisons,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--family", choices=["standard", "pivoted", "ill", "growing"], default="standard")
    parser.add_argument("--seed", type=int, default=1091)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--group", type=int, default=2)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["256x32x12", "128x64x12", "64x128x12", "32x64x64", "128x64x64", "512x64x64", "32x64x256"],
    )
    args = parser.parse_args()
    torch._dynamo.config.recompile_limit = 32
    torch.set_float32_matmul_precision("highest")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    assert jax.default_backend() == "gpu" and torch.cuda.is_available()
    stream = torch.cuda.Stream()
    with args.output.open("x") as out, torch.cuda.stream(stream):
        for case in args.cases:
            torch.compiler.reset()
            arrays = inputs(*map(int, case.split("x")), args.seed)
            a = arrays[0]
            if args.family == "pivoted":
                a[:, [0, 1]] = a[:, [1, 0]]
            elif args.family == "ill":
                a[:, 0, 0] = 1e8
            elif args.family == "growing":
                a *= 0.91
            refs = reference(*arrays)
            for fw in ("torch", "jax"):
                print(case, fw, flush=True)
                row = bench(fw, arrays, refs, args.rounds, args.group, args.seed)
                row["family"] = args.family
                print(json.dumps(row, allow_nan=False), file=out, flush=True)
                print(row["median_us"], flush=True)


if __name__ == "__main__":
    main()
