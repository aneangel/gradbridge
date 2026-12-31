"""Check the public Warp matrix energy on both sides of the bridge."""

import jax
import jax.numpy as jnp
import numpy as np
import torch
import warp as wp
from warp.tests.test_jet_matrix import energy_density

import gradbridge as gb
from benchmarks.warp_measure import measure

J = wp.JetSpace((wp.float64, wp.mat22d))
K = wp.JetSpace2((wp.float64, wp.mat22d))


@wp.kernel(module="unique", enable_backward=False)
def jets(x: wp.array2d[wp.float64], out: wp.array2d[wp.float64]):
    i = wp.tid()
    f = wp.mat22d(x[i, 1], x[i, 2], x[i, 3], x[i, 4])
    a, b = J.seed(x[i, 0], f)
    c, d = K.seed(x[i, 0], f)
    first = energy_density(a, b)
    second = energy_density(c, d)
    out[i, 0] = second.value
    for j in range(5):
        out[i, 1 + j] = first.grad[j]
        out[i, 6 + j] = second.grad[j]
        for k in range(5):
            out[i, 11 + 5 * j + k] = second.hess[j, k]


@wp.kernel(module="unique")
def primal(x: wp.array2d[wp.float64], out: wp.array[wp.float64]):
    i = wp.tid()
    f = wp.mat22d(x[i, 1], x[i, 2], x[i, 3], x[i, 4])
    out[i] = energy_density(x[i, 0], f)


def evaluate(x):
    result = wp.empty((x.shape[0], 36), dtype=wp.float64, device=x.device)
    wp.launch(jets, dim=x.shape[0], inputs=[x], outputs=[result], device=x.device)
    return result


def energy(x):
    result = wp.empty(x.shape[0], dtype=wp.float64, device=x.device, requires_grad=True)
    wp.launch(primal, dim=x.shape[0], inputs=[x], outputs=[result], device=x.device)
    return result


def analytic(x):
    mu, f = x[0], x[1:]
    delta = np.linalg.det(f.reshape(2, 2))
    l = np.log(delta)
    a = (f @ f - 2) / 2 - l
    z = np.linalg.inv(f.reshape(2, 2)).T.ravel()
    h = np.zeros((5, 5))
    h[0, 1:] = h[1:, 0] = f - z
    outer = np.outer(z, z)
    dd = np.fliplr(np.diag([1.0, -1.0, -1.0, 1.0])) / delta - outer
    h[1:, 1:] = mu * np.eye(4) + 2 * outer + (2 * l - mu) * dd
    g = np.r_[a, mu * f + (2 * l - mu) * z]
    return np.r_[mu * a + l * l, g, g, h.ravel()]


def main():
    jax.config.update("jax_enable_x64", True)
    wp.init()
    x = np.array([[2.3, 1.3, 0.2, -0.4, 0.9], [1.0, 1.0, 0.0, 0.0, 1.0], [0.6, 0.35, 0.4, 0.2, 1.2]])
    ref = np.stack([analytic(v) for v in x])
    for device in ["cpu", "cuda:0"]:
        with wp.ScopedDevice(device):
            run_device(device, x, ref)


def run_device(device, x, ref):
    tx = torch.tensor(x, device=device, requires_grad=True)
    wx = wp.array(x)
    forward = gb.to_torch(gb.from_warp(evaluate, device=device))

    def sync(_):
        wp.synchronize_device(device)

    direct = measure(device + " jets", lambda: evaluate(wx), sync).numpy()
    bridged = measure(device + " torch jets", lambda: forward(tx.detach()), sync).detach().cpu().numpy()
    for values in (direct, bridged):
        h = values[:, 11:].reshape(-1, 5, 5)
        print(
            device,
            "max error",
            np.max(abs(values - ref)),
            "symmetry",
            np.max(abs(h - h.transpose(0, 2, 1))),
        )
        np.testing.assert_allclose(h, h.transpose(0, 2, 1), atol=2e-12, rtol=2e-12)
        np.testing.assert_allclose(values, ref, atol=2e-12, rtol=2e-12)
    reverse = gb.to_torch(gb.from_warp(energy, device=device))

    def grad(t):
        return torch.autograd.grad(reverse(t).sum(), t)[0].detach().cpu().numpy()

    g = grad(tx)
    err = 1e-5
    fd = np.stack(
        [
            (grad(tx + e) - grad(tx - e)) / (2 * err)
            for e in torch.eye(5, device=device, dtype=tx.dtype) * err
        ],
        2,
    )
    print(device, "tape gradient", np.max(abs(g - ref[:, 1:6])), "FD Hessian", np.max(abs(fd - h)))
    np.testing.assert_allclose(g, ref[:, 1:6], atol=2e-12, rtol=2e-12)
    np.testing.assert_allclose(fd, h, atol=2e-7, rtol=2e-8)
    if device != "cpu":
        jf = gb.to_jax(gb.from_warp(evaluate, device=device))
        jx = jnp.asarray(x)
        result = measure("JAX jets", lambda: jf(jx), jax.block_until_ready)
        np.testing.assert_allclose(np.asarray(result), ref, atol=2e-12, rtol=2e-12)
        print("JAX max error", np.max(abs(np.asarray(result) - ref)))


if __name__ == "__main__":
    main()
