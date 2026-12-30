"""Fit stiffness through a Warp rollout with PyTorch. Run on CPU or pass --device cuda.

The target is synthetic. The analytic oracle solves the same discrete dynamics
using complex arithmetic, independently of the real-valued Warp recurrence.
"""
import argparse
import math

import torch
import warp as wp

import gradbridge as gb

STEPS = 10
H = 0.05


@wp.kernel
def _simulate(k: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    x, v = wp.float64(1.0), wp.float64(0.0)
    # FP64 ratio avoids first rounding the timestep to an FP32 literal.
    dt = wp.float64(1.0) / wp.float64(20.0)
    for _ in range(wp.static(STEPS)):
        x = (x + dt * v) / (wp.float64(1.0) + dt * dt * k[i])
        v = v - dt * k[i] * x
    out[i] = x


def rollout(k):
    x = wp.empty_like(k, requires_grad=True)
    wp.launch(_simulate, dim=k.shape[0], inputs=[k], outputs=[x], device=k.device)
    return x


def reference(k):
    # For a unit mass, z = x + i*v/sqrt(k) satisfies z_next = z/(1+i*h*sqrt(k)).
    omega = math.sqrt(k)
    base = 1 + 1j * H * omega
    return (base ** -STEPS).real, (-STEPS * base ** (-STEPS - 1) * 1j * H / (2 * omega)).real


def fit(device="cpu"):
    simulate = gb.to_torch(gb.from_warp(rollout, device=device))
    k = torch.tensor([2.0], device=device, dtype=torch.float64, requires_grad=True)
    target, _ = reference(4.0)
    # Local scalar Gauss-Newton updates. One observation cannot uniquely
    # identify stiffness over arbitrary ranges of oscillation frequencies.
    for _ in range(5):
        x = simulate(k)
        (sensitivity,) = torch.autograd.grad(x.sum(), k)
        ref_x, ref_grad = reference(k.item())
        torch.testing.assert_close(x, torch.full_like(x, ref_x), atol=1e-12, rtol=1e-10)
        torch.testing.assert_close(sensitivity, torch.full_like(k, ref_grad), atol=1e-12, rtol=1e-10)
        print(f"k={k.item():.9f}  x={x.item():.9f}  dx/dk={sensitivity.item():.9f}")
        with torch.no_grad():
            k.sub_((x - target) / sensitivity)
    torch.testing.assert_close(k, torch.full_like(k, 4.0), atol=1e-9, rtol=0)
    return k.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    fit(parser.parse_args().device)
