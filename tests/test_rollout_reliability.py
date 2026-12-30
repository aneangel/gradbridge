"""Compare Warp derivatives to an independent PyTorch reference over repeated rollouts."""

import pytest
import torch
import warp as wp

import gradbridge as gb


@wp.kernel
def _square(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    y[i] = x[i] * x[i]


def _duplicate(x):
    y = wp.empty_like(x, requires_grad=True)
    wp.launch(_square, dim=x.size, inputs=[x], outputs=[y], device=x.device)
    return y, y


@pytest.mark.parametrize("device,capture", [("cpu", False), ("cuda", False), ("cuda", True)])
def test_repeated_warp_output_sums_all_seeds(device, capture):
    if device == "cuda":
        from test_gpu import require_gpu
        require_gpu("torch", "warp")
    f = gb.to_torch(gb.from_warp(_duplicate, device=device, capture=capture))
    for i in range(4):
        x = torch.tensor([1., -2., 3.], device=device, dtype=torch.float64, requires_grad=True)
        a, b = f(x)
        for retain, scale in [(True, i + 1.), (False, -2.)]:
            u = torch.full_like(a, scale)
            v = torch.tensor([1., 2., -3.], device=device, dtype=x.dtype)
            dx, = torch.autograd.grad((a, b), x, (u, v), retain_graph=retain)
            torch.testing.assert_close(dx, 2 * x * (scale + v))
            torch.testing.assert_close(u, torch.full_like(a, scale))


def test_warp_cotangents_require_one_seed_per_output():
    import numpy as np
    f = gb.to_numpy(gb.from_warp(_duplicate, device="cpu"))
    x = np.ones(3)
    with pytest.raises(ValueError, match="cotangent"):
        f.vjp(x, cotangents=x)
    with pytest.raises(ValueError, match="shape"):
        f.vjp(x, cotangents=(x, np.ones((3, 1))))


@wp.kernel
def _decay(x: wp.array(dtype=wp.float64), y: wp.array(dtype=wp.float64)):
    i = wp.tid()
    y[i] = x[i] * wp.float64(0.998046875)  # exactly 511/512


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cache", [True, False])
def test_512_step_shared_state_repeated_backward(device, cache):
    if device == "cuda":
        from test_gpu import require_gpu
        require_gpu("torch", "warp")
    # Reusing simulation state between forwards must invalidate stale tapes.
    states = [wp.zeros(4, dtype=wp.float64, device=device, requires_grad=True) for _ in range(512)]

    def rollout(x):
        y = wp.empty_like(x, requires_grad=True)
        for state in states:
            wp.launch(_decay, dim=4, inputs=[x], outputs=[state], device=device)
            x = state
        wp.launch(_square, dim=4, inputs=[x], outputs=[y], device=device)
        return y

    f = gb.to_torch(gb.from_warp(rollout, device=device), cache_residuals=cache)
    a = torch.arange(1., 5., dtype=torch.float64, device=device, requires_grad=True)
    b = torch.tensor([-2., 4., 0., 8.], dtype=a.dtype, device=device, requires_grad=True)
    # The final square reads the last shared state in backward.
    u, v = f(a), f(b)
    factor = (511 / 512) ** 1024
    torch.testing.assert_close(u, a.square() * factor, rtol=1e-12, atol=1e-14)
    for i in range(5):
        ga, gb_ = torch.autograd.grad((u + (i + 1) * v).sum(), (a, b), retain_graph=i < 4)
        torch.testing.assert_close(ga, 2 * a * factor, rtol=1e-12, atol=1e-14)
        torch.testing.assert_close(gb_, 2 * b * factor * (i + 1), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
def test_mixed_precision_torch_source_to_numpy(dtype):
    import numpy as np
    # Lower precision storage, FP64 accumulation. The derivative of the
    # rounded operation is interpreted using PyTorch's cast convention.
    def energy(x):
        return (x.to(dtype).double() ** 2).sum()

    model = gb.to_numpy(gb.from_torch(energy))
    x = np.array([0.0023, -1.19, 5.123, 1024.125], dtype=np.float64)
    rounded = x.astype({torch.float16: 'f2', torch.float32: 'f4', torch.float64: 'f8'}[dtype]).astype('f8')
    np.testing.assert_allclose(model(x), np.dot(rounded, rounded), rtol=2e-15)
    np.testing.assert_array_equal(model.grad(x), 2 * rounded)


@pytest.mark.parametrize("device,graph", [("cpu", False), ("cuda", False), ("cuda", True)])
@pytest.mark.parametrize("n,reuse,cache", [(2048, False, False), (4096, True, True)])
def test_long_rollout(device, graph, n, reuse, cache, monkeypatch):
    from benchmarks.stability import rollout

    if device == "cuda":
        from test_gpu import require_gpu
        require_gpu("torch", "warp")
    launches = []
    launch = wp.capture_launch

    def counted(*args, **kwargs):
        launches.append(1)
        return launch(*args, **kwargs)

    monkeypatch.setattr(wp, "capture_launch", counted)
    rows = rollout(device, n, 1 - 1 / n if n == 2048 else 511 / 512, reuse, cache, graph)
    for row in rows:
        assert row["status"] == "ok", row
    assert bool(launches) == graph
