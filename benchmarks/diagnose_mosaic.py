"""Use Mosaic's finite-difference sweep on its original periodic PhiFlow Tesseract."""

import json

import torch
import jax
import numpy as np
import tesseract_api as api
from mosaic_shared.problems.navier_stokes_grid import make_vortex_ic
from mosaic.benchmarks.problems.shared.gradient import fd_eps_sweep
from mosaic.benchmarks.core.experiment import random_direction
from tesseract_core import Tesseract

import gradbridge as gb


def main():
    assert torch.cuda.is_available() and jax.default_backend() == "gpu"
    x = make_vortex_ic(N=32, seed=42)
    params = dict(viscosity=np.array([0.01], dtype="f4"), dt=np.array([0.001], dtype="f4"), steps=2)
    keys = jax.random.split(jax.random.PRNGKey(83), 8)
    dirs = np.stack([np.asarray(random_direction(x.shape, k)) for k in keys])
    scale = float(np.sqrt(np.mean(x * x)))
    with Tesseract.from_tesseract_api(api) as client:

        def velocity(z):
            return np.asarray(client.apply(dict(v0=z, **params))["result"])

        # Call endpoints directly to avoid re-entering JAX from a GPU callback.
        gradient = np.asarray(
            client.vector_jacobian_product(
                dict(v0=x, **params), ["v0"], ["result"], {"result": 2 * velocity(x)}
            )["v0"]
        )
        native = np.array([np.sum(gradient * d, dtype=np.float64) for d in dirs])
        fd = {}
        for eps in (5.0, 1.0, 0.1, 0.01, 0.001, 0.0001):
            h = eps * scale
            fd[eps] = np.array(
                [
                    np.sum(velocity(x + h * d) ** 2 - velocity(x - h * d) ** 2, dtype=np.float64) / (2 * h)
                    for d in dirs
                ]
            )

    def f(u):
        return api.periodic_fwd(u, float(params["viscosity"][0]), float(params["dt"][0]), 2, 2 * np.pi)[
            "result"
        ]

    op = gb.to_torch(gb.from_jax(f))
    u = torch.tensor(x, device="cuda", requires_grad=True)
    (g,) = torch.autograd.grad(op(u).square().sum(), u)
    actual = g.detach().cpu().numpy()
    projected = np.array([np.sum(actual * d, dtype=np.float64) for d in dirs])
    relative = float(np.linalg.norm(actual - np.asarray(gradient)) / np.linalg.norm(np.asarray(gradient)))
    print(
        json.dumps(
            dict(
                gradient_relative=relative,
                scale=scale,
                gradbridge_projections=projected.tolist(),
                mosaic_projections=native.tolist(),
                gradbridge=fd_eps_sweep(projected, fd),
                mosaic=fd_eps_sweep(native, fd),
            ),
            allow_nan=False,
        )
    )
    assert relative < 5e-6


if __name__ == "__main__":
    main()
