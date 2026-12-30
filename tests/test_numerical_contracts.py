"""Stress every supported first-order route against the same closed form."""

import jax
import numpy as np
import pytest
import tensorflow as tf
import warp as wp

import gradbridge as gb
from test_gpu import (
    GPU_SOURCES, DTYPES, _check, _run_jax_gpu, _run_tf_gpu, _run_torch_cuda,
    _run_warp_cuda, gpu_source, require_gpu,
)
from test_matrix import run_jax, run_numpy, run_tf, run_torch


def _cpu_warp(fn, x, y, c1, c2):
    inputs = [wp.array(a, device="cpu", requires_grad=True) for a in (x, y)]
    with wp.Tape() as tape:
        a, b = gb.to_warp(fn)(*inputs)
    tape.backward(grads={a: wp.array(c1, device="cpu"), b: wp.array(c2, device="cpu")})
    return (a, b), tuple(t.grad for t in inputs)


CPU = dict(torch=run_torch, jax=run_jax, tf=run_tf, numpy=run_numpy, warp=_cpu_warp)
GPU = dict(torch=_run_torch_cuda, jax=_run_jax_gpu, tf=_run_tf_gpu, warp=_run_warp_cuda)


@pytest.mark.parametrize("source", GPU_SOURCES)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device,consumer", [("cpu", c) for c in CPU] + [("cuda", c) for c in GPU])
def test_multiscale_reverse(source, dtype, device, consumer):
    # Exactly representable inputs. At x=0 the quadratic contributes zero.
    # At x=1024 the small seed on the reduction still contributes order one.
    d = dict(x=[0., 2.**-12, -0.75, 8., 1024.], y=[-2., 512., 0., 0.125, -4.],
             c1=[0.25, -1., 8., 0., 0.5], c2=[2.**-11])
    d = {k: np.asarray(v, dtype=dtype) for k, v in d.items()}
    if device == "cuda":
        require_gpu(source, consumer)
        results = GPU[consumer](gpu_source(source), d)
    else:
        with jax.default_device(jax.devices("cpu")[0]), tf.device("/CPU:0"), wp.ScopedDevice("cpu"):
            results = CPU[consumer](gpu_source(source), **d)
    _check(*results, d, dtype)


@pytest.mark.parametrize("source", ["tf", "torch"])
def test_incomplete_or_broadcast_seed_rejected(source):
    f = gpu_source(source)
    x = np.ones(3)
    _, res = f.fwd(x, x)
    for bad in [(x,), (x, x, x), (x, x), (x[:, None], x[:1])]:
        with pytest.raises(ValueError, match="cotangent"):
            f.bwd(res, *bad)
        with pytest.raises(ValueError, match="cotangent"):
            gb.to_numpy(f).vjp(x, x, cotangents=bad)


@pytest.mark.parametrize("bad", ["missing", "shape", "extra"])
def test_native_callback_rejects_invalid_layout_before_writing(bad):
    from gradbridge._native import NativeBridge

    x = np.arange(4.)
    a, b = np.full_like(x, -1), np.full_like(x, -2)

    def model(t):
        return {"missing": (t,), "shape": (t, t.reshape(2, 2)), "extra": (t, t, t)}[bad]

    def buffer(arr):
        return arr.ctypes.data, arr.shape, arr.dtype

    bridge = NativeBridge("test", {})
    with pytest.raises(ValueError, match="callback output"):
        bridge._torch_cpu_call(gb.from_torch(model), [buffer(x)], [buffer(a), buffer(b)])
    np.testing.assert_array_equal(a, -1)
    np.testing.assert_array_equal(b, -2)


def test_warp_rejects_short_adjoint_before_accumulating():
    x = wp.array(np.ones(4), device="cpu", requires_grad=True)
    f = gb.to_warp(gb.from_numpy(lambda t: t.copy(), vjp=lambda t, c: c[:1]))
    with wp.Tape() as tape:
        y = f(x)
    with pytest.raises(ValueError, match="VJP shape"):
        tape.backward(grads={y: wp.ones_like(y)})
    np.testing.assert_array_equal(x.grad.numpy(), 0.)


@pytest.mark.parametrize("source", ["numpy", "torch", "jax", "tf"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_adjoint_identity(source, dtype, device):
    """<J v, w> = <v, J^T w>, with an independent derivative for each output."""
    import torch

    if device == "cuda":
        require_gpu("torch", source)
    f = gb.to_torch(gpu_source(source))
    x, y, u, v, w, z = [
        torch.tensor(a, device=device, dtype=getattr(torch, dtype)) for a in (
            [0., -1., 4., 8.], [8., 0., -1., 0.25],
            [-0.25, 0., 1., -0.5], [1., 2., -0.25, 0.],
            [0.25, -8., 1., -1.], [0.5],
        )
    ]
    _, (j1, j2) = torch.func.jvp(f, (x, y), (u, v))
    a, b = x.requires_grad_(), y.requires_grad_()
    gx, gy = torch.autograd.grad(f(a, b), (a, b), (w, z))
    for t in (j1, j2, gx, gy):
        assert t.device == x.device and t.dtype == x.dtype
        assert torch.isfinite(t).all()
    p, q, r, s = [t.detach().cpu().double().numpy() for t in (x, y, u, v)]
    tol = 1e-5 if dtype == "float32" else 1e-9
    np.testing.assert_allclose(j1.cpu().numpy(), np.cos(p) * q * r + np.sin(p) * s, atol=tol, rtol=tol)
    np.testing.assert_allclose(j2.cpu().numpy(), [2 * p @ r], atol=tol, rtol=tol)
    lhs = j1.double() @ w.double() + j2.double() @ z.double()
    rhs = gx.double() @ u.double() + gy.double() @ v.double()
    torch.testing.assert_close(lhs, rhs, rtol=tol, atol=tol)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("precision", [32, 64])
def test_conditioned_solve(device, precision):
    from benchmarks.stability import F32, F64, sensitivity

    if device == "cuda":
        require_gpu("torch", "warp")
    dtype = F32 if precision == 32 else F64
    row = sensitivity(device, dtype, dtype, dtype, 256)
    assert row["status"] == "ok", row
    eps = np.finfo(f"float{precision}").eps
    for name in ("value", "grad"):
        metric = row["bridge_" + name]
        assert metric["native"]["absolute"] == 0
        assert metric["original"]["relative"] < 8 * row["condition"] * eps
        assert metric["rounded"]["relative"] < 8 * row["condition"] * eps
    assert row["bridge_residual"] < 8 * eps


@pytest.mark.parametrize("storage", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("accum", ["float32", "float64"])
def test_cancelling_reduction(storage, accum):
    import torch
    from benchmarks.stability import sensitivity

    row = sensitivity("cpu", getattr(torch, storage), getattr(torch, accum), torch.float64)
    assert row["status"] == "ok", row
    assert row["bridge_grad"]["rounded"]["absolute"] == 0
    if accum == "float64":
        assert row["bridge_value"]["rounded"]["absolute"] < 1e-7


def test_bfloat16_storage_can_destroy_positive_definiteness():
    from benchmarks.stability import BF16, F64, sensitivity

    row = sensitivity("cpu", BF16, F64, F64, 8192)
    assert row["status"] == "indefinite"
    assert row["min_eigenvalue"] < 0
