"""Regression checks for native callbacks and compiled forward-mode derivatives."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tensorflow as tf
import torch
import warp as wp

import gradbridge as gb

from conftest import make_source


def _require(device, *frameworks):
    if device == "cuda":
        from test_gpu import require_gpu

        require_gpu(*frameworks)


@pytest.mark.parametrize("consumer", ["jax", "tf"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("shape", [(), (3,), (2, 1, 2, 1, 3), (0, 3)])
def test_native_torch_callback_preserves_device_and_rank(consumer, device, shape, monkeypatch):
    _require(device, "torch", consumer)
    seen = []

    def source(x):
        if x.device.type != "meta":
            seen.append((x.device.type, tuple(x.shape)))
        return x * x + 2 * x

    def no_host_callback(*args, **kwargs):
        pytest.fail("a supported native callback fell back to a host callback")

    data = np.arange(np.prod(shape, dtype=int), dtype=np.float64).reshape(shape) / 10
    dfn = gb.from_torch(source)
    if consumer == "jax":
        monkeypatch.setattr(jax, "pure_callback", no_host_callback)
        target = jax.devices("gpu" if device == "cuda" else "cpu")[0]
        x = jax.device_put(data, target)
        f = gb.to_jax(dfn)
        out = jax.jit(f)(x)
        grad = jax.jit(jax.grad(lambda x: f(x).sum()))(x)
        assert out.devices() == grad.devices() == {target}
        out, grad = np.asarray(out), np.asarray(grad)
    else:
        monkeypatch.setattr(tf, "py_function", no_host_callback)
        target = "/GPU:0" if device == "cuda" else "/CPU:0"
        f = gb.to_tf(dfn)

        @tf.function(autograph=False)
        def step(x):
            with tf.GradientTape() as tape:
                tape.watch(x)
                out = f(x)
                loss = tf.reduce_sum(out)
            return out, tape.gradient(loss, x)

        with tf.device(target):
            out, grad = step(tf.constant(data))
        assert target[1:] in out.device and target[1:] in grad.device
        out, grad = out.numpy(), grad.numpy()
    np.testing.assert_allclose(out, data * data + 2 * data)
    np.testing.assert_allclose(grad, 2 * data + 2)
    assert seen and all(entry == (device, shape) for entry in seen)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_jax_batched_torch_callback_is_one_native_call(device):
    _require(device, "torch", "jax")
    seen = []

    def source(x, y):
        if x.device.type != "meta":
            seen.append((x.device.type, tuple(x.shape)))
        return torch.sin(x) * y

    dfn = gb.from_torch(source, batched=True)
    f = gb.to_jax(dfn)
    target = jax.devices("gpu" if device == "cuda" else "cpu")[0]
    xs = jax.device_put(np.arange(15, dtype=np.float64).reshape(5, 3) / 10, target)
    y = jax.device_put(np.array([0.2, 0.4, 0.6]), target)
    mapped = jax.jit(jax.vmap(f, in_axes=(0, None)))
    out = mapped(xs, y)
    jax.block_until_ready(out)
    assert seen == [(device, (5, 3))]
    np.testing.assert_allclose(out, jnp.sin(xs) * y)
    seen.clear()
    grad = jax.jit(jax.grad(lambda x: mapped(x, y).sum()))(xs)
    jax.block_until_ready(grad)
    np.testing.assert_allclose(grad, jnp.cos(xs) * y)
    assert seen and all(entry == (device, (5, 3)) for entry in seen)


@pytest.mark.parametrize("source", ["numpy", "jax", "tf"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_jvp_and_jacfwd(source, device, backend, data):
    _require(device, "torch", source)
    torch._dynamo.reset()
    f = gb.to_torch(make_source(source))
    x, y, v = (torch.tensor(data[k], device=device) for k in ("x", "y", "v"))

    @torch.compile(fullgraph=True, backend=backend)
    def step(x, v):
        return torch.func.jvp(lambda x: f(x, y), (x,), (v,))

    values, tangents = step(x, v)
    torch.testing.assert_close(values[0], torch.sin(x) * y)
    torch.testing.assert_close(values[1], (x * x).sum().reshape(1))
    torch.testing.assert_close(tangents[0], torch.cos(x) * y * v, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(tangents[1], (2 * x * v).sum().reshape(1), rtol=1e-5, atol=1e-7)
    jacobian = torch.compile(torch.func.jacfwd(lambda x: f(x, y)[0]), fullgraph=True, backend=backend)(x)
    torch.testing.assert_close(jacobian, torch.diag(torch.cos(x) * y), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_external_warp_mutation_invalidates_only_affected_tapes(device, monkeypatch):
    _require(device, "torch", "warp")
    from test_advanced import _square_kernel, _warp_square

    calls = [0, 0]
    buffers = [wp.empty(3, dtype=wp.float64, device=device, requires_grad=True) for _ in range(2)]

    def make(index):
        def source(x):
            calls[index] += 1
            wp.launch(_square_kernel, dim=3, inputs=[x], outputs=[buffers[index]], device=x.device)
            return _warp_square(buffers[index])

        return gb.to_torch(gb.from_warp(source, device=device))

    a, b = make(0), make(1)
    x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64, device=device, requires_grad=True)
    y = torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64, device=device, requires_grad=True)
    oa, ob = a(x), b(y)
    assert calls == [1, 1]
    buffers[0].fill_(99.0)

    def no_sync(*args, **kwargs):
        pytest.fail("mutation notification synchronized the GPU")

    with monkeypatch.context() as patch:
        patch.setattr(wp, "synchronize_device", no_sync)
        patch.setattr(wp, "synchronize_stream", no_sync)
        gb.invalidate_warp_residuals(buffers[0])
    (oa.sum() + ob.sum()).backward()
    assert calls == [2, 1]
    torch.testing.assert_close(x.grad, 4 * x.detach() ** 3, rtol=0, atol=0)
    torch.testing.assert_close(y.grad, 4 * y.detach() ** 3, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("source", ["torch", "jax", "warp"])
@pytest.mark.parametrize("graph", [False, True])
def test_tf_without_compiler_preserves_buffers(source, device, graph, data, monkeypatch):
    _require(device, "tf", source)
    from gradbridge import _convert, _tf_native

    monkeypatch.setattr(_tf_native, "load", lambda: None)
    f = gb.to_tf(make_source(source))

    def step(x, y):
        with tf.GradientTape() as tape:
            tape.watch([x, y])
            a, b = f(x, y)
            loss = tf.reduce_sum(a) + tf.reduce_sum(b)
        return a, b, *tape.gradient(loss, [x, y])

    if graph:
        step = tf.function(step, autograph=False)
    target = "/GPU:0" if device == "cuda" else "/CPU:0"
    with wp.ScopedDevice(device), tf.device(target):
        x, y = (tf.constant(data[k]) for k in ("x", "y"))
        step(x, y)  # cache shape inference before checking the steady-state path

        def no_numpy_copy(*args, **kwargs):
            pytest.fail("the compiler-free callback copied through NumPy")

        with monkeypatch.context() as patch:
            if device == "cuda":
                patch.setattr(_convert, "to_numpy", no_numpy_copy)
            a, b, gx, gy = step(x, y)
        assert all(target[1:] in t.device for t in (a, b, gx, gy))
    np.testing.assert_allclose(a.numpy(), np.sin(data["x"]) * data["y"], rtol=1e-9)
    np.testing.assert_allclose(b.numpy(), [np.sum(data["x"] ** 2)], rtol=1e-9)
    np.testing.assert_allclose(gx.numpy(), np.cos(data["x"]) * data["y"] + 2 * data["x"], rtol=1e-9)
    np.testing.assert_allclose(gy.numpy(), np.sin(data["x"]), rtol=1e-9)


def test_tf_python_callback_shares_gpu_pointers(monkeypatch):
    _require("cuda", "tf", "torch")
    from gradbridge import _convert, _tf_native

    seen = []

    fallback = _tf_native.NativeBridge(
        "test TensorFlow fallback", _tf_native._TF_DTYPES, fallback_warning=RuntimeWarning
    )

    def unavailable():
        raise FileNotFoundError("test compiler is unavailable")

    def source(x):
        out = x * x
        if x.device.type != "meta":
            seen.append((x.data_ptr(), out.data_ptr()))
        return out

    monkeypatch.setattr(_tf_native, "load", lambda: fallback.load(unavailable))
    f = gb.to_tf(gb.from_torch(source))
    with tf.device("/GPU:0"):
        x = tf.constant([0.2, 0.4], tf.float64)
        original = _convert.to_torch(x)
        with pytest.warns(RuntimeWarning, match="could not build"):
            out = f(x)
    returned = _convert.to_torch(out)
    assert seen == [(original.data_ptr(), returned.data_ptr())]
    torch.testing.assert_close(returned, original * original)


@pytest.mark.parametrize("consumer", ["tf", "warp"])
@pytest.mark.parametrize("source", ["torch", "jax", "tf", "numpy"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_explicit_jvp_rule_in_tf_and_warp(consumer, source, device, data):
    _require(device, consumer, source)
    rule = make_source(source).jvp_function
    target = "/GPU:0" if device == "cuda" else "/CPU:0"
    with wp.ScopedDevice(device), tf.device(target):
        if consumer == "tf":
            inputs = [tf.constant(data[k]) for k in ("x", "y", "v", "c1")]
            tangents = gb.to_tf(rule)(*inputs)
            assert all(target[1:] in t.device for t in tangents)
        else:
            inputs = [wp.array(data[k], dtype=wp.float64, device=device) for k in ("x", "y", "v", "c1")]
            tangents = gb.to_warp(rule, device=device)(*inputs)
            assert all(t.device == wp.get_device(device) for t in tangents)
    np.testing.assert_allclose(
        tangents[0].numpy(),
        np.cos(data["x"]) * data["y"] * data["v"] + np.sin(data["x"]) * data["c1"],
        rtol=1e-5,
        atol=1e-7,
    )
    np.testing.assert_allclose(tangents[1].numpy(), [np.sum(2 * data["x"] * data["v"])], rtol=1e-5, atol=1e-7)


def test_compiled_nested_jvp_rejects_instead_of_returning_zero():
    torch._dynamo.reset()
    f = gb.to_torch(gb.from_jax(lambda x: jnp.sin(x)))
    x = torch.tensor([0.2, 0.4])
    v = torch.ones_like(x)

    def first(x):
        return torch.func.jvp(f, (x,), (v,))[1]

    compiled = torch.compile(lambda x: torch.func.jvp(first, (x,), (v,))[1], fullgraph=True, backend="aot_eager")
    with pytest.raises(torch._dynamo.exc.Unsupported):
        compiled(x)


@wp.kernel
def _array_control(x: wp.array(dtype=wp.float64), scale: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
    i = wp.tid()
    out[i] = x[i] * scale[0]


def test_cuda_graph_control_values_can_change_as_arrays(monkeypatch):
    _require("cuda", "torch", "warp")
    launches = []
    launch = wp.capture_launch

    def counted(*args, **kwargs):
        launches.append(1)
        return launch(*args, **kwargs)

    def source(x, scale):
        out = wp.empty_like(x, requires_grad=True)
        wp.launch(_array_control, dim=x.shape[0], inputs=[x, scale], outputs=[out], device=x.device)
        return out

    monkeypatch.setattr(wp, "capture_launch", counted)
    f = gb.to_torch(gb.from_warp(source, capture=True))
    with wp.ScopedDevice("cuda"):
        for scale in (0.5, 0.5, 0.75, 0.25):
            x = torch.arange(1.0, 4.0, dtype=torch.float64, device="cuda", requires_grad=True)
            out = f(x, torch.tensor([scale], dtype=x.dtype, device=x.device))
            out.sum().backward()
            torch.testing.assert_close(out, x.detach() * scale, rtol=0, atol=0)
            torch.testing.assert_close(x.grad, torch.full_like(x, scale), rtol=0, atol=0)
    assert len(launches) >= 3


def test_warp_conversion_honors_explicit_device():
    _require("cuda", "warp")
    from gradbridge import _convert

    cpu = wp.array([1.0, 2.0, 3.0], device="cpu")
    assert _convert.to_warp(cpu) is cpu
    gpu = _convert.to_warp(cpu, device="cuda:0")
    assert gpu.device == wp.get_device("cuda:0")
    assert _convert.to_warp(gpu, device="cuda:0") is gpu
    back = _convert.to_warp(gpu, device="cpu")
    assert back.device == wp.get_device("cpu")
    np.testing.assert_array_equal(back.numpy(), cpu.numpy())


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("jit", [False, True])
def test_jax_native_tensorflow_graph_supports_xla(device, jit, data, monkeypatch):
    _require(device, "tf", "jax")
    f = gb.to_tf(make_source("jax"), native=True)

    def no_callback(*args, **kwargs):
        pytest.fail("native graph lowering executed a gradbridge callback")

    from gradbridge import _tf_native

    monkeypatch.setattr(_tf_native, "load", no_callback)
    monkeypatch.setattr(tf, "py_function", no_callback)

    def step(x, y):
        with tf.GradientTape() as outer:
            outer.watch(x)
            with tf.GradientTape() as inner:
                inner.watch(x)
                a, b = f(x, y)
                loss = tf.reduce_sum(a) + tf.reduce_sum(b)
            grad = inner.gradient(loss, x)
        return a, b, grad, outer.gradient(grad, x)

    call = tf.function(step, jit_compile=True, autograph=False) if jit else step
    target = "/GPU:0" if device == "cuda" else "/CPU:0"
    with tf.device(target):
        a, b, grad, hess = call(tf.constant(data["x"]), tf.constant(data["y"]))
    assert all(target[1:] in t.device for t in (a, b, grad, hess))
    np.testing.assert_allclose(a.numpy(), np.sin(data["x"]) * data["y"], rtol=1e-9)
    np.testing.assert_allclose(b.numpy(), [np.sum(data["x"] ** 2)], rtol=1e-9)
    np.testing.assert_allclose(grad.numpy(), np.cos(data["x"]) * data["y"] + 2 * data["x"], rtol=1e-9)
    np.testing.assert_allclose(hess.numpy(), -np.sin(data["x"]) * data["y"] + 2, rtol=1e-9)


def test_native_tensorflow_graph_rejects_unexportable_source():
    with pytest.raises(ValueError, match="JAX or TensorFlow source"):
        gb.to_tf(gb.from_numpy(lambda x: x * x), native=True)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_jax_tensorflow_callback_does_not_require_warp(device, monkeypatch):
    _require(device, "tf", "jax")
    import gradbridge.tf as gbtf
    from gradbridge import _tf_native

    def no_native_handler():
        pytest.fail("a JAX/TensorFlow-only bridge tried to use the Warp-based handler")

    monkeypatch.setattr(gbtf, "_HAS_WARP", False)
    monkeypatch.setattr(_tf_native, "load", no_native_handler)
    f = gb.to_tf(gb.from_jax(lambda x: jnp.sin(x)))
    target = "/GPU:0" if device == "cuda" else "/CPU:0"
    with tf.device(target):
        x = tf.constant([0.2, 0.4], tf.float64)
        with tf.GradientTape() as tape:
            tape.watch(x)
            out = f(x)
        grad = tape.gradient(out, x)
    np.testing.assert_allclose(out.numpy(), np.sin([0.2, 0.4]), rtol=1e-9)
    np.testing.assert_allclose(grad.numpy(), np.cos([0.2, 0.4]), rtol=1e-9)
    assert target[1:] in out.device and target[1:] in grad.device


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("consumer", ["torch", "jax"])
def test_native_elementwise_values_and_gradients(device, dtype, consumer):
    _require(device, "torch", "jax")
    examples = (torch.ones(17, dtype=dtype, device=device),) * 2
    if consumer == "jax":
        source = gb.from_torch(lambda x, y: (torch.sin(x) * y, x.square() - 0.5 * y))
        op = gb.to_jax(source, native=True, example_inputs=examples)
        target = jax.devices("gpu" if device == "cuda" else "cpu")[0]

        @jax.jit
        def run(x, y, u, v):
            out, vjp = jax.vjp(op, x, y)
            return (*out, *vjp((u, v)))
    else:
        source = gb.from_jax(lambda x, y: (jnp.sin(x) * y, jnp.square(x) - 0.5 * y))
        op = gb.to_torch(source, native=True, example_inputs=examples)
        compiled = torch.compile(op, fullgraph=True, backend="inductor" if device == "cuda" else "eager")

    rng = np.random.default_rng(37)
    for _ in range(3):
        x, y, u, v = rng.standard_normal((4, 17)).astype("f4" if dtype == torch.float32 else "f8")
        if consumer == "jax":
            outputs = run(*(jax.device_put(t, target) for t in (x, y, u, v)))
            assert all(t.devices() == {target} and t.dtype == x.dtype for t in outputs)
            values = tuple(map(np.asarray, outputs))
        else:
            a, b, c, d = (torch.tensor(t, device=device, requires_grad=True) for t in (x, y, u, v))
            out = compiled(a, b)
            outputs = (*out, *torch.autograd.grad(out, (a, b), (c, d)))
            assert all(t.device == a.device and t.dtype == dtype for t in outputs)
            values = tuple(t.detach().cpu().numpy() for t in outputs)
        x, y, u, v = (t.astype("f8") for t in (x, y, u, v))
        refs = (np.sin(x) * y, x**2 - 0.5 * y, np.cos(x) * y * u + 2 * x * v, np.sin(x) * u - 0.5 * v)
        tol = 1e-6 if dtype == torch.float32 else 1e-13
        for actual, expected in zip(values, refs, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize("consumer", ["torch", "jax"])
def test_native_elementwise_higher_derivatives_and_signature(consumer):
    examples = (torch.ones(3, dtype=torch.float64),)
    if consumer == "jax":
        op = gb.to_jax(gb.from_torch(lambda x: -torch.cos(x) + x**2), native=True, example_inputs=examples)
        x = jnp.arange(3, dtype=jnp.float64)
        h = jax.jit(jax.jacfwd(jax.grad(lambda a: op(a).sum())))(x)
        np.testing.assert_allclose(h, np.diag(2 + np.cos(np.arange(3))), atol=1e-13)
        other = x.astype(jnp.float32)
    else:
        op = gb.to_torch(gb.from_jax(lambda x: -jnp.cos(x) + x**2), native=True, example_inputs=examples)
        x = torch.arange(3, dtype=torch.float64)
        h = torch.func.hessian(lambda a: op(a).sum())(x)
        torch.testing.assert_close(h, torch.diag(2 + x.cos()), atol=1e-13, rtol=1e-13)
        other = x.float()
    for invalid in (x[:2], other):
        with pytest.raises(ValueError, match="shape or dtype"):
            op(invalid)


def test_native_lowering_rejects_unsupported_semantics():
    examples = (torch.ones(3),)
    for fn in (lambda x: x.detach() * x, lambda x: x.amax(), lambda x: (x, [x * x])):
        with pytest.raises(ValueError, match="unsupported|flat"):
            gb.to_jax(gb.from_torch(fn), native=True, example_inputs=examples)
    for fn in (jax.lax.stop_gradient, jnp.max, lambda x: x ** 3):
        with pytest.raises(ValueError, match="unsupported"):
            gb.to_torch(gb.from_jax(fn), native=True, example_inputs=examples)
    with pytest.raises(ValueError, match="example_inputs"):
        gb.to_torch(gb.from_jax(jnp.sin), native=True)
    with pytest.raises(TypeError, match="floating-point"):
        gb.to_jax(gb.from_torch(torch.sin), native=True, example_inputs=(torch.ones(3).long(),))


@pytest.mark.parametrize("consumer", ["torch", "jax"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("storage", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_native_batched_solve(device, consumer, storage):
    _require(device, "torch", "jax")
    dtype = torch.float64 if storage == torch.float64 else torch.float32
    examples = (
        torch.empty(2, 3, 3, device=device, dtype=storage),
        torch.empty(2, 3, 2, device=device, dtype=dtype),
    )
    if consumer == "jax":
        source = gb.from_torch(lambda a, b: torch.linalg.solve(a.to(dtype), b))
        op = gb.to_jax(source, native=True, example_inputs=examples)
        target = jax.devices("gpu" if device == "cuda" else "cpu")[0]

        @jax.jit
        def run(a, b, w):
            out, pull = jax.vjp(op, a, b)
            return out, *pull(w)
    else:
        source = gb.from_jax(lambda a, b: jnp.linalg.solve(a.astype(b.dtype), b))
        op = gb.to_torch(source, native=True, example_inputs=examples)

    rng = np.random.default_rng(58)
    for _ in range(2):
        a = torch.tensor(np.eye(3) + rng.normal(size=(2, 3, 3)) / 9, dtype=storage)
        b, w = torch.tensor(rng.normal(size=(2, 2, 3, 2)), dtype=dtype)
        if consumer == "jax":
            inputs = [
                jax.device_put(t.double().numpy(), target).astype(str(t.dtype).split(".")[-1])
                for t in (a, b, w)
            ]
            values = tuple(np.asarray(t, dtype=np.float64) for t in run(*inputs))
        else:
            x, y = (t.to(device).requires_grad_() for t in (a, b))
            out = op(x, y)
            values = tuple(
                t.detach().double().cpu().numpy()
                for t in (out, *torch.autograd.grad(out, (x, y), w.to(device)))
            )
        ar, br, wr = (t.detach().double().numpy() for t in (a, b, w))
        solution = np.linalg.solve(ar, br)
        v = np.linalg.solve(ar.swapaxes(-1, -2), wr)
        for actual, expected, dt in zip(
            values, (solution, -v @ solution.swapaxes(-1, -2), v), (dtype, storage, dtype), strict=True
        ):
            tol = max(torch.finfo(dt).eps, 1e-12 if dtype == torch.float64 else 2e-6)
            np.testing.assert_allclose(actual, expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("consumer", ["torch", "jax"])
def test_native_fixed_iterations_and_reductions(consumer):
    examples = (torch.eye(3, dtype=torch.float64) / 8, torch.ones(3, 2, dtype=torch.float64))

    def steps(a, b):
        x = b
        for _ in range(4):
            x = b + a.mT @ x
        return x.mean(-1, keepdim=True).square().sum()

    def scan(a, b):
        x, _ = jax.lax.scan(lambda x, _: (b + a.mT @ x, None), b, None, length=4)
        return jnp.square(jnp.mean(x, -1, keepdims=True)).sum()

    if consumer == "torch":
        op = gb.to_torch(gb.from_jax(scan), native=True, example_inputs=examples)
        run = torch.func.grad_and_value(op, argnums=(0, 1))
    else:
        op = gb.to_jax(gb.from_torch(steps), native=True, example_inputs=examples)
        run = jax.jit(jax.value_and_grad(op, argnums=(0, 1)))
    for scale in (0.1, -0.3):
        a = torch.arange(9, dtype=torch.float64).reshape(3, 3) * scale / 10
        b = torch.arange(6, dtype=torch.float64).reshape(3, 2) + scale
        grads, ref = torch.func.grad_and_value(steps, argnums=(0, 1))(a, b)
        if consumer == "torch":
            actual, value = run(a, b)
        else:
            value, actual = run(jnp.asarray(a.numpy()), jnp.asarray(b.numpy()))
        for x, y in zip((value, *actual), (ref, *grads), strict=True):
            np.testing.assert_allclose(x, y, atol=1e-12, rtol=1e-12)


def test_native_solver_rejections():
    examples = (torch.eye(3), torch.ones(3))

    @jax.jit
    def solve(a, b):
        return a @ b

    with pytest.raises(ValueError, match="unsupported"):
        gb.to_torch(gb.from_jax(solve), native=True, example_inputs=examples)
    with pytest.raises(ValueError, match="carry-only"):
        source = gb.from_jax(lambda a, b: jax.lax.scan(lambda x, y: (x + y, None), b, a)[0])
        gb.to_torch(source, native=True, example_inputs=examples)
