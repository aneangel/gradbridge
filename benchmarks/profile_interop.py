"""Warm all routes, then trace synchronized value-and-VJP calls in named NVTX ranges."""

import argparse
import cProfile
from pathlib import Path

import torch
import jax
import numpy as np
import gradbridge as gb
from benchmarks.bench_interop import workload, torch_step, jax_step


def routes(n, name, lowered):
    rng = np.random.default_rng(0)
    args = [rng.uniform(-1, 1, n).astype("f4") for _ in range(3)]
    t, j, ref = workload(name, *(a.astype("f8") for a in args))
    x, y, c = [torch.tensor(a, device="cuda") for a in args]
    x.requires_grad_()
    y.requires_grad_()
    a = tuple(jax.device_put(v) for v in args)
    methods = {
        "jax_native": jax_step(j, *a),
        "jax_callback": jax_step(gb.to_jax(gb.from_torch(t, capture=True)), *a),
        "torch_native": torch_step(torch.compile(t, fullgraph=True, dynamic=False), x, y, c),
        "torch_dlpack": torch_step(gb.to_torch(gb.from_jax(j)), x, y, c),
    }
    if lowered:
        methods["jax_lowered"] = jax_step(gb.to_jax(gb.from_torch(t), native=True, example_inputs=(x, y)), *a)
        op = gb.to_torch(gb.from_jax(j), native=True, example_inputs=(x, y))
        methods["torch_lowered"] = torch_step(torch.compile(op, fullgraph=True, dynamic=False), x, y, c)
    for key, step in methods.items():
        for _ in range(6):
            result = step()
        for val, expected in zip(result, ref, strict=True):
            actual = val.cpu().numpy() if isinstance(val, torch.Tensor) else np.asarray(val)
            np.testing.assert_allclose(actual, expected, rtol=5e-6, atol=2e-6)
        yield f"{name}/{n}/{key}", step


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--lowered", action="store_true")
    opts = parser.parse_args()
    opts.folder.mkdir(parents=True, exist_ok=True)
    steps = dict(
        item
        for n in (1024, 1048576)
        for name in ("oscillator", "sin_mul")
        for item in routes(n, name, opts.lowered)
    )
    # Revisit every specialization after all sizes have been compiled.
    for step in steps.values():
        for _ in range(3):
            step()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for label, step in steps.items():
        with torch.cuda.nvtx.range(label):
            for _ in range(30):
                step()
    torch.cuda.cudart().cudaProfilerStop()
    for label, step in steps.items():
        pr = cProfile.Profile()
        with pr:
            for _ in range(60):
                step()
        pr.dump_stats(str(opts.folder / (label.replace("/", "_") + ".prof")))
