"""Deterministic PyTorch/Warp sensitivity and lifetime probes. Run with python -m benchmarks.stability."""

import argparse
import json
import math
import platform
import subprocess
from importlib.metadata import distributions
from itertools import product
from pathlib import Path

import numpy as np
import torch
import warp as wp

import gradbridge as gb

F16, BF16, F32, F64 = torch.float16, torch.bfloat16, torch.float32, torch.float64
Q = np.array([[0.6, -0.8], [0.8, 0.6]])
X = np.array([1.25, -0.5])
W = np.array([0.75, 1.5])


def errors(value, ref):
    absolute = np.linalg.norm(value - ref)
    scale = np.linalg.norm(ref)
    return dict(absolute=float(absolute), relative=float(absolute / scale) if scale else None)


def host(x):
    return x.detach().double().cpu().numpy().copy()


def compare(fn, b, weight):
    x = b.clone().requires_grad_()
    y = fn(x)
    (g,) = torch.autograd.grad(y, x, weight)
    native = host(y), host(g)
    op = gb.to_warp(gb.from_torch(fn))
    wp.init()
    wb = wp.from_torch(b, requires_grad=True)
    with wp.Tape() as tape:
        wy = op(wb)
    assert isinstance(wy, wp.array) and wy.device == wb.device and wy.dtype == wb.dtype
    tape.backward(grads={wy: wp.from_torch(weight)})
    return native, (host(wp.to_torch(wy)), host(wp.to_torch(wb.grad)))


def sensitivity(device, storage, accum, boundary, k=None):
    row = dict(
        device=device,
        storage=str(storage),
        accumulation=str(accum),
        boundary=str(boundary),
        kappa=k,
        operation="solve" if k else "reduction",
        cache="warp tape",
    )
    if k:
        a = Q @ np.diag([1.0, 1.0 / k]) @ Q.T
        b, w = a @ X, W
        original = X, Q @ np.diag([1.0, k]) @ Q.T @ w
    else:
        a = np.tile([32768.0, 1.001, -32768.0, -1.0], 1024)
        b, w = np.ones_like(a), np.ones(1)
        original = np.array([math.fsum(a)]), a
    coeff = torch.tensor(a, device=device, dtype=storage)
    rhs = torch.tensor(b, device=device, dtype=boundary)
    weight = torch.tensor(w, device=device, dtype=boundary)
    stored = host(coeff)
    ar, br, wr = host(coeff.to(accum)), host(rhs.to(accum)), host(weight.to(accum))
    row.update(
        overflow=bool(np.isinf(ar).any() or np.isinf(br).any()),
        underflow=bool(((a != 0) & (ar == 0)).any() or ((b != 0) & (br == 0)).any()),
    )
    if k:
        eig = np.linalg.eigvalsh(ar)
        det = ar[0, 0] * ar[1, 1] - ar[0, 1] ** 2
        row.update(min_eigenvalue=float(eig[0]), condition=float(np.linalg.cond(ar)) if det else None)
        if det <= 0 or eig[0] <= 0:
            return dict(row, status="singular" if det == 0 else "indefinite")
        rounded = np.linalg.solve(ar, br), np.linalg.solve(ar.T, wr)
    else:
        rounded = np.array([math.fsum(ar * br)]), ar * wr[0]

    if k and np.linalg.det(stored) > 0:
        storage_ref = np.linalg.solve(stored, b), np.linalg.solve(stored.T, w)
    elif not k:
        storage_ref = np.array([math.fsum(stored)]), stored
    else:
        storage_ref = None
    if storage_ref is not None:
        for name, val, ref in zip(("value", "grad"), storage_ref, original):
            row["storage_" + name] = errors(val, ref)

    for ref in rounded:
        cast = host(torch.as_tensor(ref, dtype=boundary, device=device))
        row["overflow"] |= bool(np.isinf(cast).any())
        row["underflow"] |= bool(((ref != 0) & (cast == 0)).any())

    def source(x):
        assert x.dtype == boundary and x.device == rhs.device
        mat, v = coeff.to(accum), x.to(accum)
        result = torch.linalg.solve(mat, v) if k else (mat * v).sum().reshape(1)
        return result.to(boundary)

    try:
        native, bridge = compare(source, rhs, weight)
    except (TypeError, RuntimeError, ValueError, KeyError) as exc:
        if boundary in (F16, BF16) and ("support" in str(exc).lower() or "dtype" in str(exc).lower()):
            return dict(row, status="unsupported", reason=str(exc))
        raise
    row["status"] = "ok" if all(np.array_equal(a, b) for a, b in zip(native, bridge)) else "failed"
    for label, pair in (("native", native), ("bridge", bridge)):
        for name, value, ref, rounded_ref, expected in zip(
            ("value", "grad"), pair, original, rounded, native
        ):
            if not np.isfinite(value).all():
                row["status"] = "nonfinite"
                row["overflow"] |= bool(np.isinf(value).any())
                continue
            if not np.isfinite(expected).all():
                continue
            row[label + "_" + name] = dict(
                original=errors(value, ref),
                rounded=errors(value, rounded_ref),
                native=errors(value, expected),
            )
            if label == "bridge":
                row["rounding_" + name] = errors(rounded_ref, ref)
        if k and np.isfinite(pair[0]).all():
            row[label + "_residual"] = float(
                np.linalg.norm(ar @ pair[0] - br)
                / (np.linalg.norm(ar, 2) * np.linalg.norm(pair[0]) + np.linalg.norm(br))
            )
    return row


@wp.kernel
def _decay(x: wp.array(dtype=float), r: float, out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = x[i] * r


@wp.kernel
def _square(x: wp.array(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = x[i] * x[i]


def simulator(n, r, reuse):
    buffers = {}

    def simulate(x):
        key = (str(x.device), x.shape)
        if not reuse or key not in buffers:
            stages = [wp.empty_like(x, requires_grad=True) for _ in range(n)]
            if reuse:
                buffers[key] = stages
        else:
            stages = buffers[key]
        for stage in stages:
            wp.launch(_decay, dim=x.size, inputs=[x, r], outputs=[stage], device=x.device)
            x = stage
        out = wp.empty_like(x, requires_grad=True)
        wp.launch(_square, dim=x.size, inputs=[x], outputs=[out], device=x.device)
        return out

    return simulate


def rollout(device, n, r, reuse, cache, graph=False):
    wp.init()
    sim = simulator(n, r, reuse)
    op = gb.to_torch(gb.from_warp(sim, device=device, capture=graph), cache_residuals=cache)
    base = torch.tensor([0.5, -1.25, 2.0], device=device, dtype=F32)
    weights = (base, base.flip(0) * -2)
    if graph:
        for _ in range(3):
            z = base.clone().requires_grad_()
            torch.autograd.grad(op(z), z, weights[0])
    xs = [base.clone().requires_grad_(), (base * -3).requires_grad_()]
    ys = [op(x) for x in xs]
    rows = []
    for i, (x, y) in enumerate(zip(xs, ys)):
        wx = wp.from_torch(x.detach(), requires_grad=True)
        with wp.Tape() as tape:
            native = simulator(n, r, False)(wx)
        for j, weight in enumerate(weights):
            (grad,) = torch.autograd.grad(y, x, weight, retain_graph=j == 0)
            if j:
                tape.zero()
            tape.backward(grads={native: wp.from_torch(weight)})
            row = dict(
                operation="rollout",
                device=device,
                dtype="float32",
                horizon=n,
                decay=r,
                reuse=reuse,
                cache=cache,
                graph=graph,
                forward=i,
                backward=j,
                status="ok",
            )
            for name, value, direct, ref in (
                ("value", host(y), host(wp.to_torch(native)), host(x) ** 2 * r ** (2 * n)),
                ("grad", host(grad), host(wp.to_torch(wx.grad)), 2 * host(x) * host(weight) * r ** (2 * n)),
            ):
                row[name] = dict(
                    bridge=errors(value, ref), native=errors(direct, ref), discrepancy=errors(value, direct)
                )
                if not np.array_equal(value, direct) or not np.allclose(value, ref, rtol=5e-5, atol=0):
                    row["status"] = "failed"
            rows.append(row)
    return rows


def stream_batches(graph, cache):
    streams = [torch.cuda.Stream() for _ in range(2)]
    op = gb.to_torch(gb.from_warp(simulator(2, 0.5, True), capture=graph), cache_residuals=cache)

    def enqueue(i):
        size = (262144, 524288, 1048576)[i % 3]
        value = i % 7 + 1
        with torch.cuda.stream(streams[i % 2]):
            x = torch.full((size,), float(value), device="cuda", requires_grad=True)
            y = op(x)
            (g,) = torch.autograd.grad(y.sum(), x, retain_graph=True)
            (h,) = torch.autograd.grad((y * -2).sum(), x)
            del x
            for j in range(4):
                torch.full((size,), -32.0 - j, device="cuda")
            return torch.stack(
                [(y.detach() == value**2 / 16).all(), (g == value / 8).all(), (h == -value / 4).all()]
            )

    for batch in range(-1, 16):
        torch.cuda.reset_peak_memory_stats()
        checks = [enqueue(i + 24 * (batch + 1)) for i in range(24)]
        torch.cuda.synchronize()
        failed = [(i, check.tolist()) for i, check in enumerate(checks) if not check.all().item()]
        del checks
        torch.cuda.synchronize()
        yield dict(
            operation="streams",
            device="cuda",
            dtype="float32",
            batch=batch,
            cache=cache,
            graph=graph,
            warmup=batch < 0,
            failed=failed,
            status="failed" if failed else "ok",
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            peak=torch.cuda.max_memory_allocated(),
            free=torch.cuda.mem_get_info()[0],
        )


def sweep(device, suite):
    if suite == "precision":
        policies = list(product((F16, BF16, F32, F64), (F32, F64), (F32, F64)))
        policies.extend((F32, F32, d) for d in (F16, BF16))
        for policy in policies:
            for k in (1, 32, 256, 1024, 8192, 65536, None):
                yield sensitivity(device, *policy, k)
        return
    if suite == "streams" and device == "cpu":
        yield dict(operation="streams", status="unsupported", reason="requires CUDA")
        return
    for graph, cache in product((False, True) if device == "cuda" else (False,), (False, True)):
        if suite == "streams":
            yield from stream_batches(graph, cache)
            continue
        horizons = (16384,) if suite == "stress" else (64, 512, 2048, 4096)
        for n in horizons:
            for r, reuse in product((511 / 512, 1 - 1 / n) if n != 512 else (511 / 512,), (False, True)):
                yield from rollout(device, n, r, reuse, cache, graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["precision", "rollout", "stress", "streams"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    wp.init()
    torch.manual_seed(0)
    if args.device == "cuda" and not (torch.cuda.is_available() and wp.get_cuda_device_count()):
        parser.error("CUDA required for both Torch and Warp")
    meta = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        python=platform.python_version(),
        seed=0,
        device=args.device,
        hardware=torch.cuda.get_device_name() if args.device == "cuda" else platform.machine(),
        versions={
            d.name: d.version
            for d in distributions()
            if d.name in ("torch", "numpy", "warp-lang", "tensorflow", "jax", "newton")
        },
    )
    replays = 0
    launch = wp.capture_launch

    def counted(*args, **kwargs):
        nonlocal replays
        replays += 1
        return launch(*args, **kwargs)

    wp.capture_launch = counted
    failed = False
    previous = 0
    first_failure = None
    with args.output.open("x") as f:
        for row in sweep(args.device, args.suite):
            if row.get("graph") and (args.suite == "streams" or (row["forward"], row["backward"]) == (0, 0)):
                row["replays"] = replays - previous
                if replays == previous:
                    row["status"] = "failed"
            previous = replays
            if row["status"] == "failed" and "horizon" in row:
                first_failure = min(first_failure or row["horizon"], row["horizon"])
            print(json.dumps({**meta, **row}, allow_nan=False), file=f, flush=True)
            failed |= row["status"] in ("failed", "nonfinite")
    wp.capture_launch = launch
    if args.suite in ("rollout", "stress"):
        print(json.dumps({"first_failed_horizon": first_failure}))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
