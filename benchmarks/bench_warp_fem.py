"""Compare Warp FEM variations and bridged tape gradients on a unit Q1 cell."""

import sys

import numpy as np
import torch
import warp as wp
from warp import fem
from warp.tests.fem.test_fem_energy_differentiation import (
    _dense,
    _has_old_nvrtc,
    mixed_energy,
    scalar_energy,
)

import gradbridge as gb
from benchmarks.warp_measure import measure


@fem.integrand
def vector_energy(s: fem.Sample, u: fem.Field):
    grad = fem.grad(u, s)
    norm = wp.trace(wp.transpose(grad) * grad)
    return wp.float64(0.5) * norm + wp.float64(0.25) * norm * norm


def reference(kind, data):
    # Independently integrate bilinear basis functions on [0,1]^2.
    nodes, weights = np.polynomial.legendre.leggauss(3)

    def energy(x):
        result = 0
        for r, wr in zip((nodes + 1) / 2, weights / 2):
            for s, ws in zip((nodes + 1) / 2, weights / 2):
                basis = x.new_tensor([(1 - r) * (1 - s), (1 - r) * s, r * (1 - s), r * s])
                u = basis @ x[:4]
                if kind == "vector":
                    grad = x.new_tensor([[s - 1, -s, 1 - s, s], [r - 1, 1 - r, -r, r]]) @ x.reshape(4, 2)
                    norm = (grad * grad).sum()
                    y = 0.5 * norm + 0.25 * norm**2
                elif kind == "mixed":
                    y = u * u * (basis @ x[4:])
                else:
                    y = 0.5 * u * u + u**3 / 3
                result = result + wr * ws * y
        return result

    x = torch.tensor(data, requires_grad=True)
    value = energy(x)
    return (
        value.item(),
        torch.autograd.grad(value, x)[0].detach().numpy(),
        torch.autograd.functional.hessian(energy, x).numpy(),
    )


def test(kind, device):
    vector, mixed = kind == "vector", kind == "mixed"
    integrand = {"vector": vector_energy, "scalar": scalar_energy, "mixed": mixed_energy}[kind]
    dtype = wp.vec2d if vector else wp.float64
    geo = fem.Grid2D(res=wp.vec2i(1), scalar_type=wp.float64)
    domain = fem.Cells(geo)
    quad = fem.RegularQuadrature(domain, order=4)
    space = fem.make_polynomial_space(geo, degree=1, dtype=dtype)
    test, trial = fem.make_test(space, domain=domain), fem.make_trial(space, domain=domain)
    data = np.array([0.2, 0.4, 0.8, 1.1, -0.4, 0.1, 0.3, 0.7])[: 8 if mixed or vector else 4]
    value, residual, tangent = reference(kind, data)
    names = ["u", "p"] if mixed else ["u"]

    def fields(args):
        result = {}
        for name, arg in zip(names, args, strict=True):
            field = space.make_field()
            field.dof_values = arg
            result[name] = field
        return result

    def total(*args):
        out = wp.zeros(1, dtype=wp.float64, requires_grad=True)
        fem.integrate(integrand, domain=domain, quadrature=quad, fields=fields(args), output=out)
        return out

    op = gb.to_torch(gb.from_warp(total, n_inputs=len(names), in_dtypes=[dtype] * len(names), device=device))
    x = torch.tensor(data, device=device, requires_grad=True)

    def args(t):
        return (t.reshape(4, 2),) if vector else t.chunk(len(names))

    def evaluate(t):
        y = op(*args(t))
        return y, torch.autograd.grad(y.sum(), t)[0]

    y, g = measure(
        kind + " " + device + " bridged tape", lambda: evaluate(x), lambda _: wp.synchronize_device(device)
    )
    eps = 1e-5
    h = (
        torch.stack(
            [
                (evaluate(x + e)[1] - evaluate(x - e)[1]) / (2 * eps)
                for e in eps * torch.eye(len(x), device=device, dtype=x.dtype)
            ],
            1,
        )
        .cpu()
        .numpy()
    )
    print(
        kind,
        device,
        "bridge errors E/R/H/sym",
        abs(y.item() - value),
        np.max(abs(g.cpu().numpy() - residual)),
        np.max(abs(h - tangent)),
        np.max(abs(h - h.T)),
        flush=True,
    )
    np.testing.assert_allclose(y.item(), value, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(g.cpu().numpy(), residual, atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(h, h.T, atol=2e-8, rtol=2e-8)
    np.testing.assert_allclose(h, tangent, atol=2e-8, rtol=2e-8)
    u = fields([wp.array(t.detach().cpu().numpy(), dtype=dtype) for t in args(x)])
    for backend in ("jets", "finite_difference", "reverse_over_forward"):
        if backend == "reverse_over_forward" and _has_old_nvrtc():
            print("skipping CUDA reverse_over_forward per upstream NVRTC guard")
            continue

        def assemble(backend=backend):
            options = {"test_step": 0.0003, "trial_step": 0.0004} if backend == "finite_difference" else None
            kw = {"quadrature": quad, "differentiation": backend, "differentiation_options": options}
            bound = dict(u, u=fem.bind(u["u"], test=test))
            r = fem.integrate(integrand, fields=bound, **kw)
            if vector and backend == "jets":
                return r, None
            if mixed:
                bound["p"] = fem.bind(u["p"], trial=trial)
            else:
                bound["u"] = fem.bind(u["u"], test=test, trial=trial)
            return r, fem.integrate(integrand, fields=bound, **kw)

        r, k = measure(
            kind + " " + device + " " + backend, assemble, lambda _: wp.synchronize_device(device), 8
        )
        rv = r.numpy().ravel()
        tol = 2e-6 if backend == "finite_difference" else 2e-12
        print("residual", np.max(abs(rv - residual[: len(rv)])), flush=True)
        np.testing.assert_allclose(rv, residual[: len(rv)], atol=tol, rtol=tol)
        if k is not None:
            result = _dense(k)
            ref = tangent[:4, 4:] if mixed else tangent
            print(
                "tangent",
                np.max(abs(result - ref)),
                "sym",
                np.max(abs(result - result.T)) if not mixed else "mixed block",
            )
            if not mixed:
                np.testing.assert_allclose(result, result.T, atol=tol, rtol=tol)
            np.testing.assert_allclose(result, ref, atol=tol, rtol=tol)


if __name__ == "__main__":
    wp.init()
    for device in ("cpu", "cuda:0"):
        with wp.ScopedDevice(device):
            for kind in sys.argv[1:] or ["scalar", "mixed", "vector"]:
                test(kind, device)
