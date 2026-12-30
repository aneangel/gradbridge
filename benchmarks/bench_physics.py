"""Compare lowered and native compiled physics values and VJPs with independent FP64 references."""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
import jax
import jax.numpy as jnp
import numpy as np

import gradbridge as gb
from benchmarks.bench_interop import jax_step, torch_step

STEPS = 12
POLICIES = {
    "fp32": (torch.float32, torch.float32),
    "fp64": (torch.float64, torch.float64),
    "fp16": (torch.float16, torch.float32),
    "bf16": (torch.bfloat16, torch.float32),
}
CASES = ("reduction", "matmul", "solve", "springs", "pendulum")


def problem(case, seed):
    rng = np.random.default_rng(seed)
    if case == "reduction":
        a, b = rng.normal(size=(2, 2048, 256))
        shape = (len(a),)
    elif case == "matmul":
        a, b = rng.normal(size=(2, 16, 128, 128)) / 8
        shape = b.shape
    elif case == "pendulum":
        shape = (131072,)
        a = rng.uniform(0.02, 0.15, shape)
        b = rng.uniform(-2, 2, shape)
    else:
        # Unit masses coupled by springs with fixed endpoints. A = I + dt^2 K.
        n = 16
        d = np.diff(np.eye(n + 2)[:, 1:-1], axis=0)
        stiffness = rng.uniform(0.02, 0.04, size=(256, n + 1, 1))
        k = d.T @ (stiffness * d)
        a = np.eye(n) + k if case == "solve" else -k
        b = rng.normal(size=(len(a), n, 2))
        shape = b.shape
    return a, b, rng.normal(size=shape)


def operation(case, framework, dtype):
    is_torch = framework == "torch"
    cast = (
        (lambda a: a.to(dtype))
        if is_torch
        else (lambda a: a.astype(jnp.float64 if dtype == torch.float64 else jnp.float32))
    )
    xp = torch if is_torch else jnp

    def run(a, b):
        a = cast(a)
        if case == "reduction":
            return (a * b).sum(-1)
        if case == "matmul":
            return a.mT @ b
        if case == "solve":
            return xp.linalg.solve(a, b)
        x = b
        for _ in range(STEPS):
            if case == "springs":
                x = b + a @ x
            else:
                x = b - a * xp.sin(x)
        return x

    return run


def reference(case, a, b, w):
    if case == "reduction":
        return (a * b).sum(-1), w[:, None] * b, w[:, None] * a
    if case == "matmul":
        return a.swapaxes(-2, -1) @ b, b @ w.swapaxes(-2, -1), a @ w
    if case == "solve":
        x = np.linalg.solve(a, b)
        v = np.linalg.solve(a.swapaxes(-2, -1), w)
        return x, -v @ x.swapaxes(-2, -1), v
    if case == "pendulum":
        x, da, db = b, 0.0, 1.0
        for _ in range(STEPS):
            s = a * np.cos(x)
            da, db = -np.sin(x) - s * da, 1 - s * db
            x = b - a * np.sin(x)
        return x, w * da, w * db
    states = [b]
    for _ in range(STEPS):
        states.append(b + a @ states[-1])
    da, db, v = np.zeros_like(a), np.zeros_like(b), w
    for x in reversed(states[:-1]):
        da += v @ x.swapaxes(-2, -1)
        db += v
        v = a.swapaxes(-2, -1) @ v
    return states[-1], da, db + v


def host(x):
    if isinstance(x, torch.Tensor):
        return x.detach().double().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


def relative(x, y):
    return float(np.linalg.norm(x - y) / np.linalg.norm(y))


def benchmark(case, policy, seed, rounds, reps):
    storage, compute = POLICIES[policy]
    original = problem(case, seed)
    a, b, w = [torch.tensor(t, device="cuda", dtype=d) for t, d in zip(original, (storage, compute, compute))]
    ar, br, wr = map(host, (a, b, w))
    exact = reference(case, *original)
    rounded = reference(case, ar, br, wr)
    tfun, jfun = (operation(case, lib, compute) for lib in ("torch", "jax"))
    examples = (a, b)
    jop = gb.to_jax(gb.from_torch(tfun), native=True, example_inputs=examples)
    top = gb.to_torch(gb.from_jax(jfun), native=True, example_inputs=examples)
    jargs = [jax.dlpack.from_dlpack(t) for t in (a, b, w)]
    a.requires_grad_()
    b.requires_grad_()
    methods = {
        "jax_native": jax_step(jfun, *jargs),
        "torch_to_jax": jax_step(jop, *jargs),
        "torch_native": torch_step(torch.compile(tfun, fullgraph=True, dynamic=False), a, b, w),
        "jax_to_torch": torch_step(torch.compile(top, fullgraph=True, dynamic=False), a, b, w),
    }
    metrics = {}
    baseline = {}
    for key, step in methods.items():
        for _ in range(4):
            values = step()
        for i, t in enumerate(values):
            expected = (compute, storage, compute)[i]
            if isinstance(t, torch.Tensor):
                assert t.is_cuda and t.dtype == expected
            else:
                assert t.device.platform == "gpu" and t.dtype.name == str(expected).split(".")[-1]
        results = tuple(map(host, values))
        consumer = "jax" if key in ("jax_native", "torch_to_jax") else "torch"
        if key.endswith("_native"):
            baseline[consumer] = results
        metrics[key] = {}
        for i, label in enumerate(("value", "da", "db")):
            value, native = results[i], baseline[consumer][i]
            assert np.isfinite(value).all()
            metric = dict(
                max_abs_native=float(np.max(np.abs(native - value))),
                relative_rounded=relative(value, rounded[i]),
                relative_original=relative(value, exact[i]),
            )
            metrics[key][label] = metric
            np.testing.assert_array_equal(value, native, err_msg=f"{case} {policy} {key} {label}")
            tol = 2e-12 if compute == torch.float64 else 5e-6
            if i == 1:
                tol = max(tol, torch.finfo(storage).eps)
            assert metric["relative_rounded"] < tol, (case, policy, key, label, metric)
    for _ in range(8):
        for step in methods.values():
            step()
    samples = {k: [] for k in methods}
    for i in range(rounds):
        keys = list(methods)
        if (i // len(keys)) % 2:
            keys.reverse()
        for k in keys[i % len(keys) :] + keys[: i % len(keys)]:
            start = time.perf_counter()
            for _ in range(reps):
                methods[k]()
            samples[k].append(1e6 * (time.perf_counter() - start) / reps)
    row = dict(
        case=case,
        policy=policy,
        storage=str(storage),
        compute=str(compute),
        seed=seed,
        shapes=[list(x.shape) for x in examples],
        metrics=metrics,
        samples_us=samples,
        median_us={k: statistics.median(v) for k, v in samples.items()},
        reps=reps,
    )
    if case in ("springs", "pendulum"):
        row["iterations"] = STEPS
    if case in ("springs", "solve"):
        matrix = ar if case == "solve" else np.eye(ar.shape[-1]) - ar
        row["max_condition"] = float(np.linalg.cond(matrix).max())
    if case == "springs":
        x = np.linalg.solve(matrix, br)
        v = np.linalg.solve(matrix.swapaxes(-1, -2), wr)
        limit = (x, v @ x.swapaxes(-1, -2), v)
    elif case == "pendulum":
        x = br
        for _ in range(6):
            x = x - (x + ar * np.sin(x) - br) / (1 + ar * np.cos(x))
        v = wr / (1 + ar * np.cos(x))
        limit = (x, -v * np.sin(x), v)
    if case in ("springs", "pendulum"):
        errors = [relative(t, ref) for t, ref in zip(rounded, limit, strict=True)]
        row["iteration_error"] = dict(zip(("value", "da", "db"), errors))
        assert max(errors) < 1e-9, errors
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--cases", choices=CASES, nargs="+", default=CASES)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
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
        matmul_precision="highest",
    )
    with args.output.open("x") as f:
        for case in args.cases:
            for policy in args.policies:
                print(case, policy, flush=True)
                torch.compiler.reset()
                row = benchmark(case, policy, 53, args.rounds, args.reps)
                print(json.dumps(dict(meta, **row), allow_nan=False), file=f, flush=True)
                print(row["median_us"], flush=True)


if __name__ == "__main__":
    main()
