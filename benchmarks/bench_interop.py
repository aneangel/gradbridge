"""GPU value and VJP comparisons with wrap-torch2jax and jax2torch."""

import argparse
import importlib
import json
import statistics
import subprocess
import time
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import torch
import jax
import jax.numpy as jnp
import numpy as np

import gradbridge as gb


def oscillator(x, v):
    """32 symplectic Euler steps of a unit-mass oscillator with stiffness 4."""
    for _ in range(32):
        v = v - 0.125 * x
        x = x + 0.03125 * v
    return x


def workload(name, x, y, c):
    if name == "oscillator":
        a, b = np.linalg.matrix_power([[1 - 0.125 / 32, 1 / 32], [-0.125, 1.0]], 32)[0]
        return oscillator, oscillator, (a * x + b * y, a * c, b * c)
    return (
        (lambda x, y: torch.sin(x) * y),
        (lambda x, y: jnp.sin(x) * y),
        (np.sin(x) * y, np.cos(x) * y * c, np.sin(x) * c),
    )


def torch_step(fn, x, y, c):
    def step():
        out = fn(x, y)
        grads = torch.autograd.grad(out, (x, y), c)
        torch.cuda.synchronize()
        return (out.detach(), *grads)

    return step


def jax_step(fn, x, y, c):
    @jax.jit
    def run(x, y, c):
        out, pullback = jax.vjp(fn, x, y)
        return out, *pullback(c)

    def step():
        return jax.block_until_ready(run(x, y, c))

    return step


def methods(direction, tfun, jfun, args):
    import wrap_torch2jax

    x, y, c = (torch.tensor(a, device="cuda") for a in args)
    if direction == "torch_to_jax":
        inputs = tuple(jax.device_put(a) for a in args)
        captured = gb.from_torch(tfun, capture=True)
        steps = {
            key: jax_step(fn, *inputs)
            for key, fn in {
                "native": jfun,
                "gradbridge_lowered": gb.to_jax(gb.from_torch(tfun), native=True, example_inputs=(x, y)),
                "gradbridge": gb.to_jax(gb.from_torch(tfun)),
                "gradbridge_graph": gb.to_jax(captured),
                "wrap-torch2jax": wrap_torch2jax.torch2jax(tfun, x, y, depth=1),
            }.items()
        }
        steps["gradbridge_graph"]()
        steps["gradbridge_graph"]()
        for source in (captured, captured.vjp_function):
            assert any(entry is not None for entry in source._cuda_callback.graphs.values())
        return steps
    x.requires_grad_()
    y.requires_grad_()
    module = importlib.import_module("jax2torch.jax2torch")
    compiled = jax.jit(jfun)
    external = module.jax2torch(compiled)
    lowered = gb.to_torch(gb.from_jax(jfun), native=True, example_inputs=(x, y))
    return {
        key: torch_step(fn, x, y, c)
        for key, fn in {
            "native": tfun,
            "native_compiled": torch.compile(tfun, fullgraph=True, dynamic=False),
            "gradbridge_lowered": torch.compile(lowered, fullgraph=True, dynamic=False),
            "gradbridge": gb.to_torch(gb.from_jax(jfun)),
            "jax2torch": external,
        }.items()
    }


def measure(steps, reference, rounds, reps):
    errors = {}
    samples = {key: [] for key in steps}
    for key, step in steps.items():
        for _ in range(5):
            result = step()
        errors[key] = []
        for value, ref in zip(result, reference, strict=True):
            if isinstance(value, torch.Tensor):
                assert value.is_cuda and value.dtype == torch.float32
                a = value.cpu().numpy()
            else:
                assert value.device.platform == "gpu" and value.dtype == jnp.float32
                a = np.asarray(value)
            np.testing.assert_allclose(a, ref, rtol=5e-6, atol=2e-6)
            errors[key].append(float(np.max(np.abs(a - ref))))
    native = steps.get("native_compiled", steps["native"])()
    lowered = steps["gradbridge_lowered"]()
    prior = steps.get("gradbridge_graph", steps["gradbridge"])()
    delta = []
    for a, b, old in zip(native, lowered, prior, strict=True):
        if isinstance(a, torch.Tensor):
            assert torch.equal(a, b)
            delta.append(float((b - old).abs().max()))
        else:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            delta.append(float(np.max(np.abs(np.asarray(b) - np.asarray(old)))))
    if "gradbridge_graph" in steps:
        eager = steps["gradbridge"]()
        replay = steps["gradbridge_graph"]()
        for a, b in zip(eager, replay, strict=True):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    for i in range(rounds):
        keys = list(steps)
        if (i // len(keys)) % 2:
            keys.reverse()
        for key in keys[i % len(keys) :] + keys[: i % len(keys)]:
            start = time.perf_counter()
            for _ in range(reps):
                steps[key]()
            samples[key].append(1000 * (time.perf_counter() - start) / reps)
    return dict(
        ms={k: statistics.median(s) for k, s in samples.items()},
        samples_ms=samples,
        max_abs_value_dx_dy=errors,
        lowered_vs_prior_max_abs=delta,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--reps", type=int, default=20)
    args = parser.parse_args()
    assert jax.default_backend() == "gpu"
    meta = dict(
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        gpu=torch.cuda.get_device_name(),
        seed=0,
        dtype="float32",
        reps=args.reps,
        versions={p: version(p) for p in ("jax", "torch", "wrap-torch2jax", "jax2torch")},
    )
    with args.output.open("x") as f:
        for n in (1024, 1048576):
            rng = np.random.default_rng(0)
            inputs = tuple(rng.uniform(-1, 1, n).astype("f4") for _ in range(3))
            for name in ("sin_mul", "oscillator"):
                tfun, jfun, ref = workload(name, *(a.astype("f8") for a in inputs))
                for direction in ("torch_to_jax", "jax_to_torch"):
                    steps = methods(direction, tfun, jfun, inputs)
                    row = dict(meta, direction=direction, n=n, workload=name)
                    if direction == "jax_to_torch":
                        try:
                            steps["jax2torch"]()
                        except (AttributeError, TypeError, BufferError) as exc:
                            # jax2torch 0.0.7 uses the old raw capsule API. Keep its AD code intact.
                            if "dlpack" not in str(exc).lower():
                                raise
                            row["compatibility"] = str(exc)
                            module = importlib.import_module("jax2torch.jax2torch")
                            with patch.multiple(
                                module,
                                j2t=torch.from_dlpack,
                                t2j=lambda t: jax.dlpack.from_dlpack(t.detach().contiguous()),
                            ):
                                result = measure(steps, ref, args.rounds, args.reps)
                        else:
                            result = measure(steps, ref, args.rounds, args.reps)
                    else:
                        result = measure(steps, ref, args.rounds, args.reps)
                    print(json.dumps(dict(row, **result)), file=f, flush=True)
                    print(n, name, direction, result["ms"], flush=True)


if __name__ == "__main__":
    main()
