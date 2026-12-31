"""Synchronized component costs for fixed dense batches, in microseconds."""

import json
import statistics
import time

import torch
import jax
import jax.numpy as jnp

import gradbridge as gb
from gradbridge.solvers import _dominance, _jax_dominance
from benchmarks.bench_dynamics import data, symmetric_dense


def profile(case, dtype, fw):
    pt = fw == "torch"
    tensors = [torch.tensor(t, device="cuda", dtype=dtype) for t in data(case, 421)]
    a, b, w, _ = tensors if pt else map(jax.dlpack.from_dlpack, tensors)

    def compile_fn(fn):
        return torch.compile(fn, fullgraph=True, dynamic=False) if pt else jax.jit(fn)

    def measure(fn, *args):
        samples = []
        for i in range(25):
            start = time.perf_counter()
            out = fn(*args)
            if pt:
                torch.cuda.synchronize()
            else:
                jax.block_until_ready(out)
            if i >= 5:
                samples.append(1e6 * (time.perf_counter() - start))
        return statistics.median(samples)

    prep, apply = symmetric_dense(pt, "map")
    prepare = compile_fn(prep)
    f = prepare(a)
    pair = torch.cat((b, w), -1).double() if pt else jnp.concatenate((b, w), -1).astype(jnp.float64)
    plan = gb.plan_dense(a, fw)
    inspect = (lambda t: _dominance(t, torch, True)) if pt else _jax_dominance()
    return dict(
        case=case,
        dtype=str(dtype),
        framework=fw,
        strategy=plan.strategy,
        inspection=measure(inspect, a),
        native_inverse=measure(prepare, a),
        planner=measure(lambda t: gb.plan_dense(t, fw).factors, a),
        multiply=measure(compile_fn(lambda m, rhs: m @ rhs), f, pair),
        outer=measure(compile_fn(lambda x, v: -v @ x.mT), b, w),
        native_apply=measure(compile_fn(apply), f, b, w),
        planned_apply=measure(compile_fn(plan.apply), plan.factors, b, w),
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    assert jax.default_backend() == "gpu"
    for n in (128, 64, 32):
        for dtype in (torch.float32, torch.float64):
            torch.compiler.reset()
            for fw in ("jax", "torch"):
                print(json.dumps(profile(f"dense{n}", dtype, fw)), flush=True)
