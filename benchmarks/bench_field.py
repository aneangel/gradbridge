"""Independent comparisons with Mosaic/PhiFlow, Tesseract, JAXopt and Enzyme-JAX."""

import argparse
import json
import statistics
import time
from types import ModuleType
from importlib.metadata import version
from pathlib import Path

import torch
import jax
import jax.numpy as jnp
import numpy as np

import gradbridge as gb
from benchmarks.bench_physics import host, relative, reference, operation, problem


def measure(methods, ref, rtol, rounds, reps):
    samples = {k: [] for k in methods}
    errors = {}
    for key, fn in methods.items():
        print(key, flush=True)
        for _ in range(3):
            results = fn()
        errors[key] = []
        for t, r in zip(results, ref, strict=True):
            if isinstance(t, torch.Tensor):
                assert t.is_cuda
            else:
                assert t.device.platform == "gpu"
            a = host(t)
            assert a.shape == r.shape and np.isfinite(a).all()
            err = relative(a, r)
            print(err, flush=True)
            assert err < rtol, (key, err)
            errors[key].append(err)
    for i in range(rounds):
        keys = list(methods)
        if i // len(keys) % 2:
            keys.reverse()
        j = i % len(keys)
        for key in keys[j:] + keys[:j]:
            start = time.perf_counter()
            for _ in range(reps):
                methods[key]()
            samples[key].append(1e6 * (time.perf_counter() - start) / reps)
    return dict(
        errors=errors,
        samples_us=samples,
        reps=reps,
        median_us={k: statistics.median(v) for k, v in samples.items()},
    )


def value_pull(fn):
    def step(*args):
        x, pull = jax.vjp(fn, *args[:-1])
        return x, *pull(args[-1])

    return step


def compiled(fn, *args):
    op = jax.jit(fn)
    return lambda: jax.block_until_ready(op(*args))


def enzyme(dtype):
    from enzyme_ad.jax import enzyme_jax_ir

    t = torch.float64 if dtype == jnp.float64 else torch.float32
    args = tuple(jnp.asarray(x, dtype=dtype) for x in problem("pendulum", 53))
    source = operation("pendulum", "torch", t)
    examples = tuple(torch.empty(x.shape, device="cuda", dtype=t) for x in args[:2])
    lowered = gb.to_jax(gb.from_torch(source), native=True, example_inputs=examples)
    f = operation("pendulum", "jax", t)
    methods = {
        k: compiled(value_pull(fn), *args)
        for k, fn in (("jax", f), ("gradbridge", lowered), ("enzyme", enzyme_jax_ir()(f)))
    }
    return measure(
        methods, reference("pendulum", *map(host, args)), 2e-12 if t == torch.float64 else 5e-6, 18, 25
    )


def jaxopt_case(dtype):
    from jaxopt.linear_solve import solve_lu
    from benchmarks.bench_dynamics import data

    a, b, w = (jnp.asarray(x, dtype=dtype) for x in data("dense64", 53)[:3])

    def solve(m, rhs):
        return jax.vmap(lambda r: solve_lu(lambda v: m @ v, r), in_axes=1, out_axes=1)(rhs)

    prepare, apply = gb.factorized_vjp("dense", "jax")
    factors = jax.block_until_ready(jax.jit(prepare)(a))
    methods = {
        "jaxopt": compiled(value_pull(jax.vmap(solve)), a, b, w),
        "jax": compiled(value_pull(jnp.linalg.solve), a, b, w),
        "gradbridge_fresh": compiled(gb.solver_vjp("dense", "jax"), a, b, w),
        "gradbridge_reuse": compiled(apply, factors, b, w),
    }
    return measure(
        methods, reference("solve", *map(host, (a, b, w))), 2e-12 if dtype == jnp.float64 else 5e-6, 16, 15
    )


def flow(n, steps):
    import tesseract_api as api
    from pydantic import create_model
    from mosaic_shared.problems.navier_stokes_grid import make_vortex_ic
    from tesseract_core import Tesseract
    from tesseract_torch import apply_tesseract

    x = make_vortex_ic(N=n, seed=42)
    w = np.random.default_rng(83).normal(size=x.shape).astype("f4")
    params = dict(viscosity=np.array([0.01], dtype="f4"), dt=np.array([0.001], dtype="f4"), steps=steps)
    schema = api.InputSchema(v0=x, **params)

    def f(u):
        return api.periodic_fwd(
            u, float(params["viscosity"][0]), float(params["dt"][0]), steps, schema.domain_extent
        )["result"]

    direct = compiled(value_pull(f), jnp.asarray(x), jnp.asarray(w))
    ref = tuple(map(host, direct()))
    tx = torch.tensor(x, device="cuda", requires_grad=True)
    tw = torch.tensor(w, device="cuda")

    def torch_step(op):
        def run():
            y = op(tx)
            (v,) = torch.autograd.grad(y, tx, tw)
            torch.cuda.synchronize()
            return y.detach(), v

        return run

    bridge = gb.to_torch(gb.from_jax(f))
    # In-process device transport hands the JAX solver PyTorch tensors.
    # Adapt just the endpoint arrays with DLPack, keeping Mosaic's solver intact.
    adapted = ModuleType("mosaic_phiflow_dlpack")
    adapted.InputSchema = api.InputSchema
    # Periodic flows omit the optional obstacle force output.
    result = api.OutputSchema.model_fields["result"]
    adapted.OutputSchema = create_model("PeriodicOutput", result=(result.annotation, result))
    adapted.abstract_eval = api.abstract_eval

    def convert(t):
        return jax.dlpack.from_dlpack(t.detach()) if isinstance(t, torch.Tensor) else t

    def apply(inputs):
        return api.apply(inputs.model_copy(update={"v0": convert(inputs.v0)}))

    def vector_jacobian_product(inputs, vjp_inputs, vjp_outputs, cotangent_vector):
        return api.vector_jacobian_product(
            inputs.model_copy(update={"v0": convert(inputs.v0)}),
            vjp_inputs,
            vjp_outputs,
            {k: convert(v) for k, v in cotangent_vector.items()},
        )

    adapted.apply = apply
    adapted.vector_jacobian_product = vector_jacobian_product
    with (
        Tesseract.from_tesseract_api(adapted, gpu_transport="cuda_ipc") as client,
        Tesseract.from_tesseract_api(adapted, gpu_transport="none") as original,
    ):

        def standard(u):
            return apply_tesseract(original, dict(v0=u, **params))["result"].to(u.device)

        def wrapped(u):
            return apply_tesseract(client, dict(v0=u, **params))["result"]

        methods = {
            "phiflow_jax": direct,
            "gradbridge_torch": torch_step(bridge),
            "tesseract_dlpack": torch_step(wrapped),
            "tesseract_host": torch_step(standard),
        }
        return measure(methods, ref, 5e-6, 12, 3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=("flow", "enzyme", "jaxopt"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    jax.config.update("jax_enable_x64", args.case != "flow")
    jax.config.update("jax_default_matmul_precision", "highest")
    assert torch.cuda.is_available() and jax.default_backend() == "gpu"
    meta = dict(
        gpu=torch.cuda.get_device_name(), torch=torch.__version__, jax=jax.__version__, case=args.case
    )
    with args.output.open("x") as out:
        if args.case == "flow":
            meta.update({k: version(k) for k in ("phiflow", "phiml", "tesseract-core", "tesseract-torch")})
            cases = {"32x32_2": lambda: flow(32, 2), "64x64_4": lambda: flow(64, 4)}
        else:
            meta["version"] = version("enzyme-ad" if args.case == "enzyme" else "jaxopt")
            fn = enzyme if args.case == "enzyme" else jaxopt_case
            cases = {"fp32": lambda: fn(jnp.float32), "fp64": lambda: fn(jnp.float64)}
        for label, run in cases.items():
            result = run()
            print(result["median_us"], flush=True)
            print(json.dumps(dict(meta, label=label, **result), allow_nan=False), file=out, flush=True)


if __name__ == "__main__":
    main()
