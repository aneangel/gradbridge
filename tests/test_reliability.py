"""Independent oracles for numerical fallbacks and the validation APIs."""

import numpy as np
import pytest

import gradbridge as gb


def test_transposed_input_gradient_and_bad_rule():
    x = np.arange(1., 7.).reshape(2, 3).T
    before = x.copy()

    def energy(x):
        return np.sum(x**2)

    with pytest.warns(UserWarning, match="finite differences"):
        actual = gb.to_numpy(gb.from_numpy(energy)).grad(x)
    np.testing.assert_allclose(actual, 2 * x)
    np.testing.assert_array_equal(x, before)
    wrong = gb.from_numpy(energy, vjp=lambda x, c: np.zeros_like(x))
    assert not gb.gradcheck(wrong, x)


@pytest.mark.parametrize("rule", [
    lambda x, y, c: (c,),
    lambda x, y, c: (c, c, c),
    lambda x, y, c: (c, c[:, None]),
])
def test_malformed_reverse_rule(rule):
    x = np.arange(3.)
    bad = gb.from_numpy(lambda x, y: x + y, vjp=rule)
    good = gb.from_numpy(lambda x, y: x + y, vjp=lambda x, y, c: (c, c))
    assert not gb.gradcheck(bad, x, x)
    assert not gb.compare(good, bad, x, x)
    assert not gb.compare(bad, bad, x, x)
    with pytest.raises(AssertionError):
        gb.gradcheck(bad, x, x, raise_on_fail=True)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_values_and_gradients_never_match(value):
    x = np.ones(3)
    for f in (
        gb.from_numpy(lambda x: np.full_like(x, value), vjp=lambda x, c: x * 0),
        gb.from_numpy(lambda x: x, vjp=lambda x, c: np.full_like(x, value)),
    ):
        assert not gb.compare(f, f, x)
        assert not gb.gradcheck(f, x)


def test_reused_scratch_cannot_mask_disagreement():
    buf = np.zeros(3)
    a = gb.from_numpy(lambda x: np.add(x, 1, out=buf), vjp=lambda x, c: c)
    b = gb.from_numpy(lambda x: np.add(x, 2, out=buf), vjp=lambda x, c: c)
    assert not gb.compare(a, b, np.ones(3))


def test_zero_absolute_tolerance_exact_zero():
    f = gb.from_numpy(lambda x: 0 * x, vjp=lambda x, c: 0 * c)
    with np.errstate(all="raise"):
        report = gb.gradcheck(f, np.ones(2), atol=0)
    assert report and report.inputs[0].max_rel_err == 0


def test_torch_check_does_not_train_or_clear_parameters():
    torch = pytest.importorskip("torch")
    weight = torch.nn.Parameter(torch.tensor(2., dtype=torch.float64))
    f = gb.from_torch(lambda x: weight * x)
    x = np.array([2., 3.])
    assert gb.gradcheck(f, x)
    assert weight.grad is None
    saved = weight.grad = torch.tensor(7., dtype=torch.float64)
    assert gb.compare(f, f, x)
    assert weight.grad is saved and weight.grad.item() == 7.
    gb.to_numpy(f).vjp(x, cotangents=np.ones_like(x))
    assert weight.grad.item() == 12.


def test_backward_euler_warp_to_torch():
    torch = pytest.importorskip("torch")
    wp = pytest.importorskip("warp")

    @wp.kernel
    def spring(k: wp.array(dtype=wp.float64), x: wp.array(dtype=wp.float64)):
        i = wp.tid()
        h = wp.float64(0.1)
        x[i] = wp.float64(1.) / (wp.float64(1.) + k[i] * h * h)

    def step(k):
        x = wp.empty_like(k, requires_grad=True)
        wp.launch(spring, dim=k.shape[0], inputs=[k], outputs=[x], device="cpu")
        return x

    f = gb.to_torch(gb.from_warp(step, device="cpu"))
    k = torch.tensor([1., 4., 16.], dtype=torch.float64, requires_grad=True)
    result = f(k)
    expected = 1 / (1 + .01 * k.detach())
    torch.testing.assert_close(result, expected, rtol=1e-12, atol=1e-14)
    result.sum().backward()
    torch.testing.assert_close(k.grad, -.01 * expected**2, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("eps", [0., -1., np.inf, np.nan, 1e-30])
def test_bad_or_unrepresentable_step(eps):
    f = gb.from_numpy(lambda x: x, vjp=lambda x, c: c)
    with pytest.raises(ValueError, match="eps"):
        gb.gradcheck(f, np.ones(2), eps=eps)


def test_diagnostic_checks_require_meaningful_inputs():
    f = gb.from_numpy(lambda x: x, vjp=lambda x, c: c)
    for x in [np.ones(2, dtype=int), np.empty(0), np.array([np.nan])]:
        with pytest.raises(ValueError):
            gb.gradcheck(f, x)
    with pytest.raises(TypeError, match="complex"):
        gb.compare(f, f, np.ones(1, complex))
    with pytest.raises(ValueError, match="order"):
        gb.gradcheck(f, np.ones(1), order=0)
    with pytest.raises(ValueError, match="tolerance"):
        gb.compare(f, f, np.ones(1), rtol=np.inf)


def test_numerical_fallback_is_identified():
    f = gb.from_numpy(lambda x: x**2)
    with pytest.warns(UserWarning, match="finite differences"):
        report = gb.gradcheck(f, np.arange(3.))
    assert report and "both sides" in report.note


def test_finite_difference_seeds_must_match():
    f = gb.to_numpy(gb.from_numpy(lambda x: (x, x**2)))
    x = np.ones(3)
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="one cotangent"):
        f.vjp(x, cotangents=x)
    with pytest.raises(ValueError, match="shape"):
        f.vjp(x, cotangents=(x, x[:, None]))
    with pytest.raises(ValueError, match="tangent"):
        f.jvp(x, tangents=x[:, None])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_jvp_respects_source_and_each_output_dtype(dtype):
    x = np.array([2., -3.], dtype=dtype)

    def model(a):
        assert a.dtype == dtype
        return a**2, a.astype(np.float64) * 3

    first, second = gb.to_numpy(gb.from_numpy(model)).jvp(x, tangents=np.ones_like(x))
    assert first.dtype == dtype and second.dtype == np.float64
    tol = 0.01 if dtype == np.float16 else 2e-5
    np.testing.assert_allclose(first, 2 * x, rtol=tol)
    np.testing.assert_allclose(second, 3., rtol=tol)


def test_jvp_large_inputs_and_unrepresentable_step():
    x = np.array([1.e15])
    f = gb.to_numpy(gb.from_numpy(lambda a: a))
    np.testing.assert_allclose(f.jvp(x, tangents=np.ones_like(x)), 1.)
    tiny = gb.to_numpy(gb.from_numpy(lambda a: a, fd_eps=1.e-10))
    with pytest.raises(ValueError, match="eps"):
        tiny.jvp(x, tangents=np.ones_like(x))


@pytest.mark.parametrize("dtype,tol", [(np.float32, 2e-5), (np.float64, 2e-9)])
def test_local_differences_on_oscillatory_functions(dtype, tol):
    x = np.array([-10000., 0., 100., 1000.], dtype=dtype)
    f = gb.to_numpy(gb.from_numpy(np.sin))
    reference = np.cos(x.astype(np.float64))
    np.testing.assert_allclose(f.jvp(x, tangents=np.ones_like(x)), reference, atol=tol)
    with pytest.warns(UserWarning, match="finite differences"):
        dx, = f.vjp(x, cotangents=np.ones_like(x))
    np.testing.assert_allclose(dx, reference, atol=tol)


def test_direction_cannot_drop_or_reassign_seeds():
    f = gb.to_numpy(gb.from_numpy(lambda x, y: x + y))
    x = np.ones(2)
    with pytest.raises(ValueError, match="tangent"):
        f.jvp(x, x, tangents=x)
    with pytest.raises(ValueError, match="resolved locally"):
        f.jvp(x, x * 1e15, tangents=(x, x))
