"""GPU coverage: inputs live on the device and outputs/gradients must come back on it, in the input dtype.

Every test runs in float32 and float64. Each test calls ``require_gpu`` with the frameworks it
touches and is skipped only when one of those has no GPU, so e.g. a CPU-only TensorFlow build
skips the TensorFlow tests and nothing else.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import tensorflow as tf
import torch
import warp as wp

import gradbridge as gb

from conftest import make_source, ref_values, ref_vjp

HAS_GPU = {
    "torch": torch.cuda.is_available(),
    "jax": any(d.platform == "gpu" for d in jax.devices()),
    "tf": bool(tf.config.list_physical_devices("GPU")),
    "warp": wp.get_cuda_device_count() > 0,
    "numpy": True,  # host-only by design; its inputs and outputs are converted by the consumer
}


def require_gpu(*frameworks):
    """Skip unless every framework this test touches can run on the GPU."""
    missing = sorted({fw for fw in frameworks if not HAS_GPU[fw]})
    if missing:
        pytest.skip(f"no GPU for {', '.join(missing)}")

GPU_SOURCES = ["numpy", "torch", "jax", "tf", "warp"]
DTYPES = ["float32", "float64"]
# float32 tolerances sit a few ulps above machine epsilon (1.2e-7); float64 matches test_matrix.
TOLS = {"float32": dict(rtol=1e-5, atol=1e-6), "float64": dict(rtol=1e-9, atol=1e-11)}


def gpu_device():
    return [d for d in jax.devices() if d.platform == "gpu"][0]


# ----------------------------------------------------------------------------- Warp source per dtype
@wp.kernel
def _warp_kernel32(
    x: wp.array(dtype=wp.float32),
    y: wp.array(dtype=wp.float32),
    out1: wp.array(dtype=wp.float32),
    out2: wp.array(dtype=wp.float32),
):
    i = wp.tid()
    out1[i] = wp.sin(x[i]) * y[i]
    wp.atomic_add(out2, 0, x[i] * x[i])


@wp.kernel
def _warp_kernel64(
    x: wp.array(dtype=wp.float64),
    y: wp.array(dtype=wp.float64),
    out1: wp.array(dtype=wp.float64),
    out2: wp.array(dtype=wp.float64),
):
    i = wp.tid()
    out1[i] = wp.sin(x[i]) * y[i]
    wp.atomic_add(out2, 0, x[i] * x[i])


def _warp_fn(x, y):
    kernel = _warp_kernel32 if x.dtype == wp.float32 else _warp_kernel64
    out1 = wp.zeros(x.shape, dtype=x.dtype, requires_grad=True, device=x.device)
    out2 = wp.zeros(1, dtype=x.dtype, requires_grad=True, device=x.device)
    wp.launch(kernel, dim=x.shape[0], inputs=[x, y], outputs=[out1, out2], device=x.device)
    return out1, out2


def gpu_source(name):
    """Like ``conftest.make_source`` but the Warp source dispatches on the input dtype."""
    if name == "warp":
        return gb.from_warp(_warp_fn, name="F_warp_any")
    return make_source(name)


@pytest.fixture(params=DTYPES)
def dtype(request):
    return request.param


@pytest.fixture
def gdata(data, dtype):
    return {k: v.astype(dtype) for k, v in data.items()}


# ----------------------------------------------------------------------------- checks
def _np(a):
    return np.asarray(gb._convert.to_numpy(a))


def _check(vals, grads, d, dtype):
    """Values and gradients match the float64 reference and keep the input dtype."""
    d64 = {k: v.astype(np.float64) for k, v in d.items()}
    assert len(vals) == len(grads) == 2
    for got, want in zip(vals, ref_values(d64["x"], d64["y"])):
        got = _np(got)
        assert got.dtype == np.dtype(dtype), f"output dtype {got.dtype} != {dtype}"
        assert np.shape(got) == np.shape(want)
        np.testing.assert_allclose(got, want, **TOLS[dtype])
    for got, want in zip(grads, ref_vjp(d64["x"], d64["y"], d64["c1"], d64["c2"])):
        got = _np(got)
        assert got.dtype == np.dtype(dtype), f"gradient dtype {got.dtype} != {dtype}"
        assert np.shape(got) == np.shape(want)
        np.testing.assert_allclose(got, want, **TOLS[dtype])


# ----------------------------------------------------------------------------- consumer runners
def _run_torch_cuda(dfn, d, **kw):
    f = gb.to_torch(dfn, **kw)
    tx = torch.tensor(d["x"], device="cuda", requires_grad=True)
    ty = torch.tensor(d["y"], device="cuda", requires_grad=True)
    o1, o2 = f(tx, ty)
    assert o1.device.type == "cuda" and o2.device.type == "cuda", "outputs left the GPU"
    c1, c2 = torch.tensor(d["c1"], device="cuda"), torch.tensor(d["c2"], device="cuda")
    ((o1 * c1).sum() + (o2 * c2).sum()).backward()
    assert tx.grad.device.type == "cuda" and ty.grad.device.type == "cuda", "gradients left the GPU"
    return (o1.detach(), o2.detach()), (tx.grad, ty.grad)


def _run_jax_gpu(dfn, d, jit=False):
    f = gb.to_jax(dfn)
    gpu = gpu_device()
    x, y = jax.device_put(d["x"], gpu), jax.device_put(d["y"], gpu)
    c1, c2 = jnp.asarray(d["c1"]), jnp.asarray(d["c2"])

    def loss(x, y):
        o1, o2 = f(x, y)
        return jnp.sum(o1 * c1) + jnp.sum(o2 * c2)

    vals = f(x, y)
    g = jax.grad(loss, argnums=(0, 1))
    if jit:
        g = jax.jit(g)
    gx, gy = g(x, y)
    assert all(v.devices() == {gpu} for v in vals), "outputs left the GPU"
    assert gx.devices() == {gpu} and gy.devices() == {gpu}, "gradients left the GPU"
    return tuple(vals), (gx, gy)


def _run_warp_cuda(dfn, d):
    f = gb.to_warp(dfn)
    wx = wp.array(d["x"], requires_grad=True, device="cuda:0")
    wy = wp.array(d["y"], requires_grad=True, device="cuda:0")
    tape = wp.Tape()
    with tape:
        o1, o2 = f(wx, wy)
    assert str(o1.device) == "cuda:0" and str(o2.device) == "cuda:0", "outputs left the GPU"
    # Seeding the outputs with the cotangents makes tape.backward compute the VJP directly.
    tape.backward(grads={o1: wp.array(d["c1"], device="cuda:0"), o2: wp.array(d["c2"], device="cuda:0")})
    assert str(wx.grad.device) == "cuda:0" and str(wy.grad.device) == "cuda:0", "gradients left the GPU"
    return (o1, o2), (wx.grad, wy.grad)


def _run_tf_gpu(dfn, d, graph=False):
    f = gb.to_tf(dfn)

    def step(tx, ty):
        with tf.GradientTape() as tape:
            tape.watch([tx, ty])
            o1, o2 = f(tx, ty)
            loss = tf.reduce_sum(o1 * d["c1"]) + tf.reduce_sum(o2 * d["c2"])
        gx, gy = tape.gradient(loss, [tx, ty])
        return o1, o2, gx, gy

    with tf.device("/GPU:0"):
        if graph:
            spec = tf.TensorSpec([3], tf.as_dtype(d["x"].dtype))
            step = tf.function(step, input_signature=[spec, spec])
        o1, o2, gx, gy = step(tf.constant(d["x"]), tf.constant(d["y"]))
    for t in (o1, o2, gx, gy):
        assert "GPU" in t.device, f"TF result left the GPU: {t.device}"
    return (o1, o2), (gx, gy)


# ----------------------------------------------------------------------------- tests
@pytest.mark.parametrize("source", GPU_SOURCES)
def test_torch_cuda_consumer(source, gdata, dtype):
    require_gpu("torch", source)
    _check(*_run_torch_cuda(gpu_source(source), gdata), gdata, dtype)


@pytest.mark.parametrize("source", GPU_SOURCES)
def test_torch_cuda_cache_residuals(source, gdata, dtype):
    require_gpu("torch", source)
    _check(*_run_torch_cuda(gpu_source(source), gdata, cache_residuals=True), gdata, dtype)


@pytest.mark.parametrize("source", GPU_SOURCES)
def test_jax_gpu_consumer(source, gdata, dtype):
    require_gpu("jax", source)
    _check(*_run_jax_gpu(gpu_source(source), gdata), gdata, dtype)


@pytest.mark.parametrize("source", GPU_SOURCES)
def test_jax_gpu_jit(source, gdata, dtype):
    require_gpu("jax", source)
    _check(*_run_jax_gpu(gpu_source(source), gdata, jit=True), gdata, dtype)


@pytest.mark.parametrize("source", GPU_SOURCES)
def test_tf_gpu_consumer(source, gdata, dtype):
    require_gpu("tf", source)
    _check(*_run_tf_gpu(gpu_source(source), gdata), gdata, dtype)


@pytest.mark.parametrize("source", GPU_SOURCES)
def test_tf_function_gpu_consumer(source, gdata, dtype):
    require_gpu("tf", source)
    _check(*_run_tf_gpu(gpu_source(source), gdata, graph=True), gdata, dtype)


@pytest.mark.parametrize("source", GPU_SOURCES)
def test_warp_cuda_consumer(source, gdata, dtype):
    require_gpu("warp", source)
    _check(*_run_warp_cuda(gpu_source(source), gdata), gdata, dtype)


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
@pytest.mark.parametrize("source", GPU_SOURCES)
def test_torch_compile_cuda(source, backend, gdata, dtype):
    require_gpu("torch", source)
    torch._dynamo.reset()
    f = gb.to_torch(gpu_source(source))
    c1, c2 = torch.tensor(gdata["c1"], device="cuda"), torch.tensor(gdata["c2"], device="cuda")

    @torch.compile(fullgraph=True, backend=backend)
    def loss_fn(x, y):
        o1, o2 = f(x, y)
        return (o1 * c1).sum() + (o2 * c2).sum(), o1, o2

    tx = torch.tensor(gdata["x"], device="cuda", requires_grad=True)
    ty = torch.tensor(gdata["y"], device="cuda", requires_grad=True)
    loss, o1, o2 = loss_fn(tx, ty)
    loss.backward()
    _check((o1.detach(), o2.detach()), (tx.grad, ty.grad), gdata, dtype)


# ----------------------------------------------------------------------------- execution-device probes
def test_warp_source_runs_on_cuda_kernel(gdata, dtype):
    """A Warp source called with a CUDA torch tensor must launch its kernel on cuda."""
    require_gpu("torch", "warp")
    seen = []

    def fn(x, y):
        seen.append(str(x.device))
        return _warp_fn(x, y)

    _check(*_run_torch_cuda(gb.from_warp(fn), gdata), gdata, dtype)
    assert seen and all("cuda" in dev for dev in seen), f"Warp ran on {set(seen)}"


@pytest.mark.parametrize("consumer", ["torch", "jax", "warp"])
def test_tf_source_executes_on_gpu(consumer, gdata, dtype):
    """A TensorFlow source called from another framework must run its ops on the GPU."""
    require_gpu("tf", consumer)
    seen = []

    def fn(x, y):
        # Symbolic tensors from the shape-inference trace have no device; only eager calls execute ops.
        seen.append((tf.executing_eagerly(), x.device))
        return tf.sin(x) * y, tf.reshape(tf.reduce_sum(x**2), [1])

    run = {"torch": _run_torch_cuda, "jax": _run_jax_gpu, "warp": _run_warp_cuda}[consumer]
    _check(*run(gb.from_tf(fn, name="F_tf_probe"), gdata), gdata, dtype)
    eager = [dev for is_eager, dev in seen if is_eager]
    assert eager and all("GPU" in dev for dev in eager), f"TF source ran on: {set(eager)}"


# ----------------------------------------------------------------------------- regressions
def test_misaligned_gpu_view_into_jax(dtype):
    """A detached CUDA view starting mid-allocation goes to XLA zero-copy and must be realigned.

    torch.func.vmap hands sources exactly such views (x.select(0, b)); XLA needs 16-byte alignment.
    Tensors that require grad never hit this: PyTorch refuses to export them over DLPack.
    """
    require_gpu("torch", "jax")
    full = torch.arange(1, 10, dtype=getattr(torch, dtype), device="cuda")
    view = full[1:]
    assert view.data_ptr() % 16 and not view.requires_grad, "test setup: must exercise the zero-copy path"
    f = gb.to_torch(gb.from_jax(lambda x: jnp.sin(x) * 2))
    out = f(view)
    ref = 2 * np.sin(np.arange(2, 10, dtype=np.float64))
    assert out.device.type == "cuda" and out.dtype == view.dtype
    np.testing.assert_allclose(_np(out), ref, **TOLS[dtype])
    # The view must not have been modified by the realignment copy.
    np.testing.assert_array_equal(_np(full), np.arange(1, 10, dtype=dtype))


# ----------------------------------------------------------------------------- zero-copy
def _cuda_memcpys(fn):
    """Count device<->host memcpys issued by any framework (CUPTI sees the whole process)."""
    from torch.profiler import ProfilerActivity, profile

    fn()  # warm-up: compilation and caches
    torch.cuda.synchronize()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Profiler clears events")
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
    names = [e.name for e in prof.events() if "Memcpy" in e.name]
    return sum("DtoH" in n for n in names), sum("HtoD" in n for n in names)


ZERO_COPY_PAIRS = [
    ("jax", "torch", False),
    ("jax", "torch", True),
    ("warp", "torch", False),
    ("warp", "torch", True),
    ("torch", "warp", False),
    ("jax", "warp", False),
    ("warp", "warp", False),
    ("tf", "torch", False),
    ("tf", "torch", True),
    ("tf", "warp", False),
    ("torch", "jax", False),
    ("tf", "jax", False),
    ("warp", "jax", False),
    ("jax", "jax", False),
    ("torch", "tf", False),
    ("jax", "tf", False),
    ("warp", "tf", False),
    ("tf", "tf", False),
]


@pytest.mark.parametrize("source,consumer,cache_residuals", ZERO_COPY_PAIRS)
def test_zero_copy_on_gpu(source, consumer, cache_residuals, dtype):
    """Forward and backward stay on the GPU: no device<->host copy, and correct gradients."""
    require_gpu(source, consumer)
    n = 1 << 16
    rng = np.random.default_rng(0)
    x_np, y_np = rng.standard_normal(n).astype(dtype), rng.standard_normal(n).astype(dtype)

    if consumer == "torch":
        f = gb.to_torch(gpu_source(source), cache_residuals=cache_residuals)
        x = torch.tensor(x_np, device="cuda", requires_grad=True)
        y = torch.tensor(y_np, device="cuda", requires_grad=True)

        def step():
            x.grad = y.grad = None
            o1, o2 = f(x, y)
            (o1.sum() + o2.sum()).backward()

        get_grad = lambda: x.grad  # noqa: E731
    elif consumer == "jax":
        f = gb.to_jax(gpu_source(source))
        x, y = jax.device_put(x_np, gpu_device()), jax.device_put(y_np, gpu_device())
        # Under jit, as JAX code runs in practice; an un-jitted grad retraces on every call.
        grad_fn = jax.jit(jax.grad(lambda x, y: sum(jnp.sum(o) for o in f(x, y)), argnums=0))
        result = {}

        def step():
            result["g"] = jax.block_until_ready(grad_fn(x, y))

        get_grad = lambda: result["g"]  # noqa: E731
    elif consumer == "tf":
        f = gb.to_tf(gpu_source(source))
        with tf.device("/GPU:0"):
            x, y = tf.identity(tf.constant(x_np)), tf.identity(tf.constant(y_np))
        result = {}

        def step():
            with tf.device("/GPU:0"):
                with tf.GradientTape() as tape:
                    tape.watch(x)
                    loss = sum(tf.reduce_sum(o) for o in f(x, y))
                result["g"] = tape.gradient(loss, x)
            # Wait for TF's work without copying the gradient to the host inside the profile.
            tf.test.experimental.sync_devices()

        get_grad = lambda: result["g"]  # noqa: E731
    else:
        f = gb.to_warp(gpu_source(source))
        x = wp.array(x_np, device="cuda:0", requires_grad=True)
        y = wp.array(y_np, device="cuda:0", requires_grad=True)
        ones_n, ones_1 = wp.ones(n, dtype=x.dtype, device="cuda:0"), wp.ones(1, dtype=x.dtype, device="cuda:0")

        def step():
            x.grad.zero_()
            y.grad.zero_()
            tape = wp.Tape()
            with tape:
                o1, o2 = f(x, y)
            tape.backward(grads={o1: ones_n, o2: ones_1})

        get_grad = lambda: x.grad  # noqa: E731

    with warnings.catch_warnings():
        warnings.simplefilter("error", gb.HostCopyWarning)
        dtoh, htod = _cuda_memcpys(step)
    assert (dtoh, htod) == (0, 0), f"{dtoh} device->host and {htod} host->device copies"
    x64, y64 = x_np.astype(np.float64), y_np.astype(np.float64)
    np.testing.assert_allclose(_np(get_grad()), np.cos(x64) * y64 + 2 * x64, **TOLS[dtype])


@pytest.mark.parametrize("direction", ["warp->torch", "torch->warp"])
def test_large_zero_copy_output_on_side_stream(direction):
    """A consumer on a non-default torch stream reading a 16M-element zero-copy result sees final values.

    Zero-copy hands over a pointer while the producer's kernel may still be running on its own
    stream; DLPack's stream handshake is what orders the consumer after it. ``x + 1`` on integers
    below 2**24 is exact in float32, so any mismatch is stale data, not rounding (Warp may fuse
    ``a*b + c`` into one FMA where PyTorch rounds twice). A non-default stream is used because
    PyTorch's default is CUDA's legacy stream, which waits on Warp's stream implicitly.

    Not a reliable race detector: with Warp 1.19 on an RTX 5090, the unordered ``wp.to_torch`` also
    passed 300/300 trials. It guards correctness of the large-array, side-stream path.
    """
    require_gpu("torch", "warp")
    n = 1 << 24

    @wp.kernel
    def _affine(x: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32)):
        i = wp.tid()
        out[i] = x[i] + 1.0

    @wp.kernel
    def _slow_affine(x: wp.array(dtype=wp.float32), iters: int, out: wp.array(dtype=wp.float32)):
        # Same exact result as _affine, but slow enough (runtime-length loop) to open a race window.
        i = wp.tid()
        acc = float(0.0)
        for _k in range(iters):
            acc = acc + 1.0
        out[i] = x[i] + acc / float(iters)

    @wp.kernel
    def _absdiff(a: wp.array(dtype=wp.float32), b: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32)):
        i = wp.tid()
        wp.atomic_add(out, 0, wp.abs(a[i] - b[i]))

    def warp_affine(x):
        out = wp.empty(x.shape, dtype=wp.float32, requires_grad=True, device=x.device)
        wp.launch(_slow_affine, dim=x.shape[0], inputs=[x, 1024], outputs=[out], device=x.device)
        return out

    side = torch.cuda.Stream()
    if direction == "warp->torch":
        f = gb.to_torch(gb.from_warp(warp_affine))
        x = torch.arange(n, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        with torch.cuda.stream(side):
            for _ in range(3):
                out = f(x)
                assert torch.equal(out, x + 1.0)
    else:
        f = gb.to_warp(gb.from_torch(lambda t: t + 1.0))
        x = wp.array(np.arange(n, dtype=np.float32), device="cuda:0")
        check = wp.empty_like(x)
        wp.launch(_affine, dim=n, inputs=[x], outputs=[check], device="cuda:0")
        wp.synchronize()
        with torch.cuda.stream(side):
            for _ in range(3):
                out = f(x)
                # Read on Warp's stream: must observe torch's finished write.
                diff = wp.zeros(1, dtype=wp.float32, device="cuda:0")
                wp.launch(_absdiff, dim=n, inputs=[out, check], outputs=[diff], device="cuda:0")
                assert diff.numpy()[0] == 0.0


def test_misaligned_warp_view_into_jax(dtype):
    """Warp arrays now reach JAX zero-copy too, so a mid-allocation Warp view must be realigned."""
    require_gpu("warp", "jax")
    full = wp.array(np.arange(1, 10, dtype=dtype), device="cuda:0", requires_grad=True)
    view = full[1:]
    assert view.ptr % 16, "test setup: the view must be misaligned"
    f = gb.to_warp(gb.from_jax(lambda x: jnp.sin(x) * 2))
    tape = wp.Tape()
    with tape:
        out = f(view)
    tape.backward(grads={out: wp.ones(out.shape, dtype=out.dtype, device="cuda:0")})
    ref = np.arange(2, 10, dtype=np.float64)
    np.testing.assert_allclose(_np(out), 2 * np.sin(ref), **TOLS[dtype])
    np.testing.assert_allclose(_np(view.grad), 2 * np.cos(ref), **TOLS[dtype])


@pytest.mark.parametrize("cache_residuals", [False, True])
def test_inplace_change_between_forward_and_backward_is_caught(cache_residuals):
    """JAX now aliases the torch input; PyTorch's saved-tensor version check must still fire."""
    require_gpu("torch", "jax")
    f = gb.to_torch(gpu_source("jax"), cache_residuals=cache_residuals)
    leaf = torch.randn(8, device="cuda", requires_grad=True)
    x = leaf * 1.0
    o1, o2 = f(x, torch.ones(8, device="cuda"))
    with torch.no_grad():
        x.add_(1.0)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        (o1.sum() + o2.sum()).backward()


# ----------------------------------------------------------------------------- Warp tape ownership
def test_to_warp_records_only_the_bridge_on_the_callers_tape():
    """The bridged function is opaque: its own kernels must not be replayed by the caller's tape.

    device= keeps the source on the bridged path (without it, Warp-from-Warp composes natively).
    """
    require_gpu("warp")
    f = gb.to_warp(gb.from_warp(_warp_fn, device="cuda:0"))
    x = wp.array(np.linspace(0.1, 1.0, 8), device="cuda:0", requires_grad=True)
    y = wp.array(np.ones(8), device="cuda:0", requires_grad=True)
    tape = wp.Tape()
    with tape:
        f(x, y)
    assert len(tape.launches) == 1, f"caller's tape recorded {len(tape.launches)} entries, expected 1"


@pytest.mark.parametrize("source", ["warp", "torch", "jax"])
def test_to_warp_gradient_adds_to_existing_grad(source):
    """x feeds a native Warp kernel and the bridge on one tape; both gradient contributions must survive.

    The bridge's backward runs after the native kernel's, so x.grad already holds a value when the
    bridge zeroes its internal tape and accumulates its own contribution.
    """
    require_gpu("warp", source)

    @wp.kernel
    def _double(x: wp.array(dtype=wp.float64), out: wp.array(dtype=wp.float64)):
        i = wp.tid()
        out[i] = wp.float64(2.0) * x[i]

    f = gb.to_warp(gpu_source(source))
    x_np = np.linspace(0.1, 1.0, 8)
    x = wp.array(x_np, device="cuda:0", requires_grad=True)
    y = wp.array(np.ones(8), device="cuda:0", requires_grad=True)
    doubled = wp.zeros(8, dtype=wp.float64, device="cuda:0", requires_grad=True)
    tape = wp.Tape()
    with tape:
        o1, o2 = f(x, y)  # recorded first, so its backward runs last
        wp.launch(_double, dim=8, inputs=[x], outputs=[doubled], device="cuda:0")
    ones8 = wp.ones(8, dtype=wp.float64, device="cuda:0")
    tape.backward(grads={o1: ones8, o2: wp.ones(1, dtype=wp.float64, device="cuda:0"), doubled: ones8})
    # d/dx [sin(x) * 1 + sum(x^2) + 2x] = cos(x) + 2x + 2
    np.testing.assert_allclose(x.grad.numpy(), np.cos(x_np) + 2 * x_np + 2.0, rtol=1e-9)


def test_misaligned_gpu_view_into_tf(dtype):
    """TensorFlow's Eigen kernels abort the process on data not aligned to 64 bytes; views are realigned.

    Elementwise ops tolerate misalignment; the reduction's gradient (a ``tile``) is what checks it.
    """
    require_gpu("torch", "tf")
    full = torch.arange(1, 10, dtype=getattr(torch, dtype), device="cuda", requires_grad=True)
    view = full.detach()[1:]
    assert view.data_ptr() % 64, "test setup: the view must be misaligned"
    view.requires_grad_(True)
    seen = []

    def fn(x):
        seen.append(x.device)
        return tf.sin(x) * tf.reduce_sum(x)

    f = gb.to_torch(gb.from_tf(fn))
    out = f(view)
    out.sum().backward()
    x = np.arange(2, 10, dtype=np.float64)
    assert out.device.type == "cuda" and out.dtype == view.dtype
    np.testing.assert_allclose(_np(out), np.sin(x) * x.sum(), **TOLS[dtype])
    np.testing.assert_allclose(_np(view.grad), np.cos(x) * x.sum() + np.sin(x).sum(), **TOLS[dtype])
    assert any("GPU" in d for d in seen), f"TF ran on {set(seen)}"


@pytest.mark.parametrize("cache_residuals", [None, False, True])
def test_buffer_reusing_warp_source(cache_residuals):
    """Simulators reuse preallocated state buffers; here several calls share one before one backward.

    Every mode must give exact gradients: recomputation by construction, caching because a later
    call touching the shared buffer marks earlier cached tapes stale. The adjoint of _square_out
    reads the shared buffer, so a stale cached tape would give wrong gradients.
    """
    require_gpu("torch", "warp")
    state = wp.zeros(4, dtype=wp.float32, device="cuda:0", requires_grad=True)  # shared across calls

    @wp.kernel
    def _square_into(x: wp.array(dtype=wp.float32), s: wp.array(dtype=wp.float32)):
        i = wp.tid()
        s[i] = x[i] * x[i]

    @wp.kernel
    def _square_out(s: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32)):
        i = wp.tid()
        out[i] = s[i] * s[i]  # its adjoint reads s: the shared buffer

    def sim(x):
        wp.launch(_square_into, dim=4, inputs=[x], outputs=[state], device=x.device)
        out = wp.empty(4, dtype=wp.float32, requires_grad=True, device=x.device)
        wp.launch(_square_out, dim=4, inputs=[state], outputs=[out], device=x.device)
        return out

    f = gb.to_torch(gb.from_warp(sim), cache_residuals=cache_residuals)
    xs = [torch.full((4,), v, device="cuda", requires_grad=True) for v in (1.0, 2.0, 3.0)]
    sum(f(x).sum() for x in xs).backward()
    assert [x.grad[0].item() for x in xs] == [4.0, 32.0, 108.0]  # d/dx x^4 = 4x^3


# ----------------------------------------------------------------------------- JAX consumer via XLA FFI
def test_jax_ffi_large_output_exact():
    """16M elements through the FFI path, repeated: values must be final and exact on every call.

    Exercises the stream handshakes (torch reads XLA's buffers, XLA receives torch's result) and the
    end-of-call wait that keeps the result alive until XLA's stream has copied it.
    """
    require_gpu("torch", "jax")
    n = 1 << 24
    f = jax.jit(gb.to_jax(gb.from_torch(lambda t: t + 1.0)))
    x = jax.device_put(jnp.arange(n, dtype=jnp.float32), gpu_device())
    for _ in range(5):
        out = f(x)
        assert bool(jnp.array_equal(out, x + 1.0))


def test_jax_consumer_scalar_output_uses_native_buffers(dtype):
    """A scalar output from PyTorch stays on the native path, including its reverse-mode rule."""
    require_gpu("torch", "jax")
    f = gb.to_jax(gb.from_torch(lambda t: (t**2).sum()))
    x = jax.device_put(np.linspace(0.1, 1.0, 5).astype(dtype), gpu_device())
    val, g = jax.jit(jax.value_and_grad(f))(x)
    x64 = np.linspace(0.1, 1.0, 5)
    np.testing.assert_allclose(float(val), np.sum(x64**2), **TOLS[dtype])
    np.testing.assert_allclose(np.asarray(g, dtype=np.float64), 2 * x64, **TOLS[dtype])


def test_warp_from_warp_composes_natively():
    """A Warp source called from Warp runs on the caller's tape directly: same kernels, no bridge."""
    require_gpu("warp")
    f = gb.to_warp(gpu_source("warp"))
    x = wp.array(np.linspace(0.1, 1.0, 8), device="cuda:0", requires_grad=True)
    y = wp.array(np.ones(8), device="cuda:0", requires_grad=True)
    tape = wp.Tape()
    with tape:
        o1, o2 = f(x, y)
    assert all(isinstance(e, list) for e in tape.launches), "expected only native kernel launches"
    tape.backward(grads={o1: wp.ones(8, dtype=wp.float64, device="cuda:0"), o2: wp.ones(1, dtype=wp.float64, device="cuda:0")})
    x64 = np.linspace(0.1, 1.0, 8)
    np.testing.assert_allclose(x.grad.numpy(), np.cos(x64) + 2 * x64, rtol=1e-9)


# ----------------------------------------------------------------------------- TF consumer op
def test_tf_consumer_propagates_the_bridged_exception():
    """An error inside the bridged function surfaces as itself, not as TensorFlow's InternalError."""
    require_gpu("torch", "tf")

    def broken(x):
        raise ValueError("boom from the bridged function")

    f = gb.to_tf(gb.from_torch(broken, n_inputs=1))
    with tf.device("/GPU:0"):
        x = tf.ones([4])
    with pytest.raises(Exception, match="boom from the bridged function"):
        f(x)


def test_tf_consumer_falls_back_without_the_op(monkeypatch):
    """Without the compiled op (e.g. no compiler), calls from TensorFlow still work via py_function."""
    require_gpu("torch", "tf")
    from gradbridge import _tf_native

    monkeypatch.setattr(_tf_native, "load", lambda: None)
    f = gb.to_tf(gb.from_torch(lambda a, b: torch.sin(a) * b))
    with tf.device("/GPU:0"):
        x, y = tf.constant(np.linspace(0.1, 1.0, 5)), tf.constant(np.full(5, 2.0))
        with tf.GradientTape() as tape:
            tape.watch(x)
            out = f(x, y)
        g = tape.gradient(out, x)
    x64 = np.linspace(0.1, 1.0, 5)
    np.testing.assert_allclose(out.numpy(), 2 * np.sin(x64), rtol=1e-12)
    np.testing.assert_allclose(g.numpy(), 2 * np.cos(x64), rtol=1e-12)


def test_captured_parameters_through_jax_ffi_survive_dce():
    """GPU (XLA FFI) path: a discarded backward under jit still trains the captured network."""
    require_gpu("torch", "jax")
    torch.manual_seed(0)
    net = torch.nn.Linear(3, 2).double().cuda()
    xn = np.random.default_rng(0).standard_normal((5, 3))
    net(torch.tensor(xn, device="cuda")).sum().backward()
    ref = net.weight.grad.clone()
    net.zero_grad()
    f = gb.to_jax(gb.from_torch(lambda a: net(a)))

    @jax.jit
    def step(x):
        jax.grad(lambda a: jnp.sum(f(a)))(x)
        return jnp.zeros(())

    step(jax.device_put(xn, gpu_device())).block_until_ready()
    assert net.weight.grad is not None, "the backward was dropped as dead code"
    torch.testing.assert_close(net.weight.grad, ref)


def test_warp_storage_release_waits_for_last_torch_alias(monkeypatch):
    """The last alias can disappear while a side stream still reads the allocation."""
    from gradbridge import _convert

    require_gpu("torch", "warp")
    side = torch.cuda.Stream()
    owner = wp.ones(1024, device="cuda", dtype=wp.float32)
    producer = wp.get_stream(owner.device)
    waits = []
    wait = wp.Stream.wait_stream

    def record(stream, other, *args, **kwargs):
        waits.append((stream.cuda_stream, other.cuda_stream))
        return wait(stream, other, *args, **kwargs)

    monkeypatch.setattr(wp.Stream, "wait_stream", record)
    with torch.cuda.stream(side):
        alias = _convert.wp_to_torch(owner).detach()
        assert alias.data_ptr() == owner.ptr
        del owner
        result = alias.sum()
        release = (producer.cuda_stream, side.cuda_stream)
        assert release not in waits
        del alias
        assert release in waits
    side.synchronize()
    assert result.item() == 1024


@pytest.mark.parametrize("framework", ["jax", "torch"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", ["solve", "springs", "pendulum"])
def test_solver_vjp(framework, dtype, case):
    require_gpu(framework)
    op = gb.solver_vjp(case, framework)
    if framework == "jax":
        op = jax.jit(op)

    def run(*args):
        if framework == "jax":
            inputs = [jax.device_put(t, gpu_device()) for t in args]
            return tuple(map(np.asarray, op(*inputs)))
        inputs = [torch.tensor(t, device="cuda") for t in args]
        return tuple(t.cpu().numpy() for t in op(*inputs))

    rng = np.random.default_rng(78)
    for _ in range(2):
        if case == "pendulum":
            a = rng.uniform(-0.5, 0.5, 513).astype(dtype)
            b, w = rng.normal(size=(2, 513)).astype(dtype)
        else:
            a = rng.normal(size=(3, 16, 16)) / 60
            if case == "solve":
                a += np.eye(16)
            a = a.astype(dtype)
            b, w = rng.normal(size=(2, 3, 2, 16)).astype(dtype).swapaxes(2, 3)
        values = run(a, b, w)
        ar, br, wr = (t.astype("f8") for t in (a, b, w))
        if case == "pendulum":
            x = br
            for _ in range(64):
                x = br - ar * np.sin(x)
            v = wr / (1 + ar * np.cos(x))
            g = -v * np.sin(x)
        else:
            matrix = ar if case == "solve" else np.eye(16) - ar
            x = np.linalg.solve(matrix, br)
            v = np.linalg.solve(matrix.swapaxes(1, 2), wr)
            g = v @ x.swapaxes(1, 2)
            if case == "solve":
                g = -g
        for actual, expected in zip(values, (x, g, v), strict=True):
            assert actual.dtype == dtype
            np.testing.assert_allclose(actual, expected, **TOLS[dtype])
    a[0] = 1
    for value in run(a, b, w):
        assert np.isnan(value[0]).all()
        assert np.isfinite(value[1:]).all()
    with pytest.raises(ValueError, match="matching"):
        run(a, b, w[:-1])


@pytest.mark.parametrize("framework", ["jax", "torch"])
@pytest.mark.parametrize("case", ["dense", "tridiagonal"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_reusable_solver_factors(framework, case, dtype):
    require_gpu(framework)
    prepare, apply = gb.factorized_vjp(case, framework)
    if framework == "jax":
        prepare, apply = jax.jit(prepare), jax.jit(apply)

    def put(t):
        if framework == "jax":
            return jax.device_put(t, gpu_device())
        return torch.tensor(t, device="cuda")

    def pack(m):
        if case == "dense":
            return m
        return np.stack(
            [np.pad(m.diagonal(k, 1, 2), ((0, 0), (max(-k, 0), max(k, 0)))) for k in (-1, 0, 1)],
            axis=1,
        ).transpose(2, 1, 0)

    def layout(t):
        return t if case == "dense" else t.transpose(1, 2, 0)

    rng = np.random.default_rng(61)
    for n in ((7, 47, 128) if case == "dense" else (7, 47, 128, 137)):
        a = np.eye(n) + rng.normal(size=(2, n, n)) * 0.01
        if case == "dense":
            a = a[:, ::-1, :].copy()
        else:
            a *= np.abs(np.subtract.outer(np.arange(n), np.arange(n))) <= 1
        a = a.astype(dtype)
        source = put(pack(a))
        factors = prepare(source)
        if framework == "torch":
            source.mul_(2)
        for scale in (1, 1, 2):
            b, w = rng.normal(size=(2, 2, n, 2)).astype(dtype)
            if scale == 2:
                factors = prepare(put(pack(a * scale)))
            values = apply(factors, put(layout(b)), put(layout(w)))
            m = a.astype("f8") * scale
            x = np.linalg.solve(m, b)
            v = np.linalg.solve(m.swapaxes(1, 2), w)
            refs = (layout(x), pack(-v @ x.swapaxes(1, 2)), layout(v))
            for actual, expected in zip(values, refs, strict=True):
                value = np.asarray(actual) if framework == "jax" else actual.cpu().numpy()
                np.testing.assert_allclose(value, expected, **TOLS[dtype])
    with pytest.raises(ValueError, match="matching"):
        apply(factors, put(layout(b)), put(layout(w[:-1])))


@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_chain_gradcheck(framework):
    require_gpu(framework)
    op = gb.solver_vjp("chain", framework)
    if framework == "jax":
        op = jax.jit(op)

    def run(*args):
        if framework == "jax":
            return tuple(map(np.asarray, op(*(jax.device_put(t, gpu_device()) for t in args))))
        return tuple(t.cpu().numpy() for t in op(*(torch.tensor(t, device="cuda") for t in args)))

    rng = np.random.default_rng(19)
    a = rng.uniform(0.2, 0.6, (1, 16, 5))
    b = rng.normal(size=(1, 16))
    fn = gb.from_numpy(lambda a, b: run(a, b, np.zeros_like(b))[0], vjp=lambda a, b, w: run(a, b, w)[1:])
    assert gb.gradcheck(fn, a, b, eps=1e-5, atol=1e-7, rtol=1e-6, raise_on_fail=True)


@pytest.mark.parametrize("framework", ["jax", "torch"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_dense_plan(framework, dtype):
    require_gpu(framework)

    def put(t):
        if framework == "jax":
            return jax.device_put(t, gpu_device())
        return torch.tensor(t, device="cuda")

    def host(t):
        return np.asarray(t) if framework == "jax" else t.cpu().numpy()

    rng = np.random.default_rng(73)
    for n in (1, 17, 32, 33, 64, 128, 129):
        r = rng.normal(size=(2, n, n))
        a = (np.eye(n) + 0.01 * (r @ r.swapaxes(-1, -2)) / n).astype(dtype)
        source = put(a)
        plan = gb.plan_dense(source, framework)
        if n in (32, 64, 128):
            assert plan.strategy == "sweep"
            inv = host(plan.factors)
            np.testing.assert_allclose(inv @ a.astype(float), np.broadcast_to(np.eye(n), a.shape), atol=2e-12)
        elif n < 32:
            assert plan.strategy == "fused_cholesky"
        elif n > 128:
            assert plan.dtype == put(a.astype(float)).dtype
            assert plan.strategy == "combined_lu"
        else:
            assert plan.strategy == "symmetric_map"
        if framework == "torch":
            source.zero_()
        b, w = rng.normal(size=(2, 2, n, 2)).astype(dtype)
        x, v = [np.linalg.solve(a.astype(float), t) for t in (b, w)]
        result = plan.apply(plan.factors, put(b), put(w))
        for t, ref in zip(result, (x, -v @ x.swapaxes(-1, -2), v), strict=True):
            assert t.dtype == plan.dtype
            np.testing.assert_allclose(host(t), ref, **TOLS["float64" if n > 128 else dtype])
        if n <= 64:
            fused = gb.plan_dense(put(a), framework, strategy="fused")
            assert fused.strategy == "fused_cholesky"
            result = fused.apply(fused.factors, put(b), put(w))
            for t, ref in zip(result, (x, -v @ x.swapaxes(-1, -2), v), strict=True):
                np.testing.assert_allclose(host(t), ref, **TOLS[dtype])
        with pytest.raises(ValueError, match="matching"):
            plan.apply(plan.factors, put(b), put(w[:1]))


@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_dense_plan_fallback(framework):
    require_gpu(framework)

    def put(t):
        if framework == "jax":
            return jax.device_put(t, gpu_device())
        return torch.tensor(t, device="cuda")

    a = np.eye(3, dtype="f4")[None]
    b = put(np.arange(6, dtype="f4").reshape(1, 3, 2))
    assert gb.plan_dense(put(a), framework, horizon=64).dtype == put(a.astype(float)).dtype
    for strategy in ("native", "auto"):
        for m in (
            np.diag([1, 1, 1e-6]),
            np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]]),
            np.array([[1, 0.1, 0], [0, 1, 0], [0, 0, 1]]),
        ):
            coeff = m.astype("f4")[None]
            plan = gb.plan_dense(put(coeff), framework, strategy=strategy)
            if m[2, 2] < 1:
                assert plan.dtype == put(a.astype(float)).dtype
            x, da, v = plan.apply(plan.factors, b, b)
            rhs = np.arange(6).reshape(3, 2)
            xx = np.linalg.solve(coeff[0].astype(float), rhs)
            vv = np.linalg.solve(coeff[0].astype(float).T, rhs)
            for t, ref in zip((x, da, v), (xx, -vv @ xx.T, vv), strict=True):
                value = np.asarray(t) if framework == "jax" else t.cpu().numpy()
                np.testing.assert_allclose(value[0], ref, **TOLS["float32"])
    for bad in (a * np.nan, a * 0):
        with pytest.raises(ValueError):
            gb.plan_dense(put(bad), framework)


@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_sweep_batch_fallback(framework):
    require_gpu(framework)

    def put(t):
        if framework == "jax":
            return jax.device_put(t, gpu_device())
        return torch.tensor(t, device="cuda")

    def host(t):
        return np.asarray(t) if framework == "jax" else t.cpu().numpy()

    rng = np.random.default_rng(981)
    for n in (32, 64, 128):
        a = np.broadcast_to(np.eye(n, dtype="f4"), (3, n, n)).copy()
        b, w = rng.normal(size=(2, 3, n, 2)).astype("f4")
        a[1, -1, -1] = 1 / 16
        plan = gb.plan_dense(put(a), framework, horizon=4)
        assert plan.strategy == "sweep" and plan.condition_bound == 16
        assert plan.dtype == put(a.astype(float)).dtype
        for row in (0, 1, 2):
            m = a.copy()
            m[row, 0, -1] = 0.25
            plan = gb.plan_dense(put(m), framework)
            assert plan.strategy in ("fused_lu", "native_lu")
            x = np.linalg.solve(m.astype(float), b)
            v = np.linalg.solve(m.astype(float).swapaxes(-1, -2), w)
            result = plan.apply(plan.factors, put(b), put(w))
            for value, ref in zip(result, (x, -v @ x.swapaxes(-1, -2), v), strict=True):
                np.testing.assert_allclose(host(value), ref, **TOLS["float32"])
        a[-1, -1, -1] = 1 / 64
        plan = gb.plan_dense(put(a), framework)
        assert plan.strategy != "sweep" and plan.dtype == put(a.astype(float)).dtype
        a[-1, -1, -1] = np.nan
        with pytest.raises(ValueError, match="finite"):
            gb.plan_dense(put(a), framework)


@pytest.mark.parametrize("framework", ["jax", "torch"])
@pytest.mark.parametrize("n", [32, 64, 128])
def test_resident_dense(framework, n):
    require_gpu(framework)
    prepare, rollout = gb.resident_dense(framework)
    rng = np.random.default_rng(43)
    a = np.broadcast_to(np.eye(n), (5, n, n)).copy()
    a[0] *= 1.1
    a[1] = a[1, ::-1] + 0.002 * rng.normal(size=(n, n))
    a[2, 0, 0] = 64
    a[3] = 0
    a[4, 0, 1] = 0.13
    b, w = rng.normal(size=(2, 5, n, 2))
    inc = rng.normal(scale=0.01, size=(5, 7, n, 2))

    def run(m, s, loads, g):
        f = prepare(m)
        return f.status, rollout(f, s, loads, g)

    if framework == "jax":
        args = [jax.device_put(t, gpu_device()) for t in (a, b, inc, w)]
        execute = jax.jit(run)
        execute(*args)
        with jax.transfer_guard("disallow"):
            status, outputs = execute(*args)
        status = np.asarray(status)
        outputs = [np.asarray(v) for v in outputs]
    else:
        args = [torch.tensor(t, device="cuda") for t in (a, b, inc, w)]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            status, outputs = run(*args)
        graph.replay()
        status = status.cpu().numpy()
        outputs = [v.cpu().numpy() for v in outputs]
    np.testing.assert_array_equal(status, [1, 0, 0, -1, 0])
    for value in outputs:
        assert np.isnan(value[3]).all()
    for i in (0, 1, 2, 4):
        s, g = b[i], w[i]
        xs, di = [], []
        da = np.zeros_like(a[i])
        for load in inc[i]:
            x = np.linalg.solve(a[i], s)
            xs.append(x)
            s = x + load
        for x in reversed(xs):
            di.append(g)
            g = np.linalg.solve(a[i].T, g)
            da -= g @ x.T
        for value, ref in zip(outputs, (s, da, g, di[::-1]), strict=True):
            np.testing.assert_allclose(value[i], ref, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_resident_dense_reuse(framework):
    require_gpu(framework)
    prepare, rollout = gb.resident_dense(framework)

    def put(t):
        return jax.device_put(t, gpu_device()) if framework == "jax" else torch.tensor(t, device="cuda")

    a = put(np.eye(32, dtype="f4")[None])
    f = prepare(a)
    if framework == "torch":
        a.zero_()
    b = put(np.ones((1, 32, 2), dtype="f4"))
    for count in (1, 256):
        inc = put(np.zeros((1, count, 32, 2), dtype="f4"))
        values = rollout(f, b, inc, b)
        for t, ref in zip(values, (1, -2 * count, 1, 1), strict=True):
            val = np.asarray(t) if framework == "jax" else t.cpu().numpy()
            assert val.dtype == np.float64
            np.testing.assert_array_equal(val, ref)
    with pytest.raises(ValueError, match="increments"):
        rollout(f, b, inc[:, :0], b)
    with pytest.raises(ValueError, match="matching"):
        rollout(f, b, inc, b[:, :1])


@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_resident_dense_diagnostics(framework):
    require_gpu(framework)
    prepare, rollout = gb.resident_dense(framework, diagnostics=True)

    def check(a, b, inc, w):
        return rollout(prepare(a), b, inc, w)

    def run(*arrays):
        if framework == "jax":
            args = [jax.device_put(x, gpu_device()) for x in arrays]
            compiled = jax.jit(check)
            compiled(*args)
            with jax.transfer_guard("disallow"):
                out, info = compiled(*args)
            return jax.tree.map(np.asarray, (out, info))
        args = [torch.tensor(x, device="cuda") for x in arrays]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            check(*args)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out, info = check(*args)
            graph.replay()
            return jax.tree.map(lambda x: x.cpu().numpy(), (out, info))

    a = np.tile(np.eye(32), (8, 1, 1))
    a[0, :2, :2] = [[3, 3], [1, 1]]
    a[1, :2, :2] = [[7, 7], [5, 5]]
    a[2, 0, 1] = 0.25
    a[3, 0, 0] = 2.0**-30
    b = np.zeros((8, 32, 2))
    b[:, :, 0] = 1
    w = b.copy()
    inc = np.zeros((8, 5, 32, 2))
    # Exact integer states [H, 0, 1, 0, -H] give a matrix gradient of -1.
    h = 2**54
    b[4, :, 0] = h
    inc[4, :, :, 0] = np.array([-h, 1, -1, -h, h])[:, None]
    inc[5, :2, :, 0] = np.array([h, -h])[:, None]
    for i, value in enumerate((1e100, 1e200), 6):
        b[i] = value
        w[i] = [value, -value]
    (s, da, db, di), info = run(a, b, inc, w)
    np.testing.assert_array_equal(info.status, [-1, -1, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(info.finite, [False, False] + [True] * 6)
    for value in (s, da, db, di):
        assert np.isnan(value[:2]).all()
    np.testing.assert_array_equal(da[4], -1)
    np.testing.assert_array_equal(s[4], 0)
    np.testing.assert_array_equal(s[5, :, 0], 1)
    np.testing.assert_array_equal(da[6:], 0)
    np.testing.assert_array_equal(di[2:, -1], w[2:])
    assert info.primal[2:5].max() < 2e-12
    assert info.adjoint[2:].max() < 2e-12

    a = np.array([0.5, 2.0, 1.0])[:, None, None] * np.eye(32)
    _, info = run(a, b[:3], np.zeros((3, 1100, 32, 2)), w[:3])
    np.testing.assert_array_equal(info.finite, [False, True, True])
    np.testing.assert_array_equal(info.underflow, [False, True, False])


@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_resident_dense_large_batch(framework):
    require_gpu(framework)
    prepare, rollout = gb.resident_dense(framework)
    a = np.tile(np.eye(64), (512, 1, 1))
    a[0, 0, 0] = 0
    a[1, 0, 1] = 0.5
    a[2, :2, :2] = [[1.5, -0.5], [-0.5, 1.5]]
    b = np.ones((512, 64, 2))
    inc = np.zeros((512, 64, 64, 2))
    inc[:, -1] = 2
    if framework == "jax":
        m, s, d = [jax.device_put(t, gpu_device()) for t in (a, b, inc)]
        outputs = jax.jit(rollout)(prepare(m), s, d, s)
        final, da, db, di = map(np.asarray, outputs)
    else:
        m, s, d = [torch.tensor(t, device="cuda") for t in (a, b, inc)]
        outputs = rollout(prepare(m), s, d, s)
        final, da, db, di = [x.cpu().numpy() for x in outputs]
    for value in (final, da, db, di):
        assert np.isnan(value[0]).all()
    np.testing.assert_array_equal(final[1, 0], 3 - 64 * 0.5)
    np.testing.assert_array_equal(db[1, 1], 1 - 64 * 0.5)
    for value, ref in zip((final, da, db, di), (3, -128, 1, 1), strict=True):
        np.testing.assert_allclose(value[2:], ref, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("framework", ["jax", "torch"])
@pytest.mark.parametrize("n", [32, 64, 128])
def test_resident_pivot_permutation(framework, n):
    require_gpu(framework)
    prepare, rollout = gb.resident_dense(framework, diagnostics=True)
    # The two equal pivots straddle a warp boundary for orders above 32.
    # A cyclic permutation makes the gather and scatter orders distinct.
    p = np.roll(np.eye(n), 1, axis=0)
    block = np.eye(n)
    block[np.ix_([0, n-2], [0, n-2])] = [[1, 1], [1, -1]]
    a = (p @ block)[None]
    block[[0, n-2]] *= 0.5
    inverse = block @ p.T
    rng = np.random.default_rng(n)
    b, w = rng.integers(-4, 5, (2, 1, n, 2)).astype(np.float64)
    loads = rng.integers(-3, 4, (1, 11, n, 2)).astype(np.float64)
    state, grad = b, w
    xs, di = [], []
    da = np.zeros_like(a)
    for load in loads[0]:
        xs.append(inverse @ state)
        state = xs[-1] + load
    for x in reversed(xs):
        di.append(grad)
        grad = inverse.T @ grad
        da -= grad @ x.swapaxes(1, 2)

    if framework == "jax":
        args = [jax.device_put(t, gpu_device()) for t in (a, b, loads, w)]
        out, info = jax.jit(rollout)(prepare(args[0]), *args[1:])
        out, info = jax.tree.map(np.asarray, (out, info))
    else:
        args = [torch.tensor(t, device="cuda") for t in (a, b, loads, w)]
        out, info = rollout(prepare(args[0]), *args[1:])
        out, info = jax.tree.map(lambda x: x.cpu().numpy(), (out, info))
    np.testing.assert_array_equal(info.status, 0)
    np.testing.assert_array_equal(info.primal, 0)
    np.testing.assert_array_equal(info.adjoint, 0)
    for value, ref in zip(out, (state, da, grad, np.stack(di[::-1], 1)), strict=True):
        np.testing.assert_array_equal(value, ref)


@pytest.mark.parametrize("framework", ["jax", "torch"])
def test_resident_tiled_contraction(framework):
    require_gpu(framework)
    prepare, rollout = gb.resident_dense(framework)
    a = np.tile(np.eye(32), (3, 1, 1))
    b = np.zeros((3, 32, 2))
    w = np.zeros_like(b)
    w[:, :, 0] = 1
    inc = np.zeros((3, 129, 32, 2))
    # Recover the small correction after cancellation across slices.
    h = 2.0**54
    b[0, :, 0] = h
    inc[0, [0, 1, 2, 63, 64], :, 0] = np.array([-h, 1, -1, -h, h])[:, None]
    # The second slice sums to 2**1024. The full sum fits in FP64.
    big = 2.0**1023
    b[1, :, 0] = -big
    inc[1, [0, 31, 33], :, 0] = np.array([big, big, -big])[:, None]
    # Include the trailing step when the history does not divide evenly.
    inc[2, -2, :, 0] = 3
    if framework == "jax":
        m, s, d, g = [jax.device_put(t, gpu_device()) for t in (a, b, inc, w)]
        da = np.asarray(jax.jit(rollout)(prepare(m), s, d, g)[1])
    else:
        m, s, d, g = [torch.tensor(t, device="cuda") for t in (a, b, inc, w)]
        da = rollout(prepare(m), s, d, g)[1].cpu().numpy()
    for matrix, expected in zip(da, (-1, -big, -3), strict=True):
        np.testing.assert_array_equal(matrix, expected)


def test_capture_warp_vjp(dtype, gdata):
    require_gpu("jax", "warp")
    x, y, c1, c2 = (gdata[k] for k in ("x", "y", "c1", "c2"))
    examples = [wp.array(a, device="cuda:0") for a in (x, y)]
    call = jax.jit(gb.capture_warp_vjp(_warp_fn, *examples))
    for a, b, u, v in ((x, y, c1, c2), (y, x, -c1, c2), (x, y, c1 * 0, c2 * 0)):
        args = tuple(jax.device_put(z, gpu_device()) for z in (a, b, u, v))
        with jax.transfer_guard("disallow"):
            actual = jax.block_until_ready(call(*args))
        for z, ref in zip(actual, (*ref_values(a, b), *ref_vjp(a, b, u, v)), strict=True):
            assert z.device == gpu_device() and z.dtype == a.dtype
            np.testing.assert_allclose(np.asarray(z), ref, **TOLS[dtype])
    with pytest.raises(ValueError, match="cotangents"):
        call(*args[:3], args[2])


def test_capture_warp_custom_adjoint(dtype):
    import gradbridge.warp as adapter

    require_gpu("jax", "warp")
    example = wp.array(np.ones(4, dtype=dtype), device="cuda:0")
    out = wp.empty_like(example, requires_grad=True)

    def identity(x):
        with adapter._tape_paused():
            wp.copy(out, x)
        adapter._active_tape().record_func(lambda: wp.copy(x.grad, out.grad), [x, out])
        return out

    call = jax.jit(gb.capture_warp_vjp(identity, example))
    inputs = jax.device_put(np.arange(4, dtype=dtype), gpu_device())
    for scale in (2, -1, 0):
        seed = inputs * scale
        value, grad = call(inputs, seed)
        np.testing.assert_array_equal(np.asarray(value), np.asarray(inputs))
        np.testing.assert_array_equal(np.asarray(grad), np.asarray(seed))


@pytest.mark.parametrize("steps", [1, 17, 64])
def test_fused_cartpole(steps):
    from gradbridge.cartpole import capture_cartpole

    require_gpu("jax", "warp")
    rng = np.random.default_rng(983)
    initial = rng.normal(size=(7, 3))
    state = wp.array(initial, device="cuda:0")
    params = dict(cart_mass=1.1, pole_mass=0.25, com=0.4, pole_inertia=0.03, dt=0.01)
    run = jax.jit(capture_cartpole(state, steps, **params))
    u = rng.normal(size=(steps, 7, 1)).astype(np.float32)

    def simulate(forces):
        q, v, w = initial.T
        for row in forces:
            mass = np.zeros((7, 2, 2))
            mass[:, 0, 0], mass[:, 1, 1] = 1.35, 0.07
            mass[:, 0, 1] = mass[:, 1, 0] = 0.1 * np.cos(q)
            rhs = np.stack((row[:, 0] + 0.1 * np.sin(q) * w**2, 0.981 * np.sin(q)), axis=1)
            a, b = np.linalg.solve(mass, rhs[:, :, None])[:, :, 0].T
            v, w = v + 0.01 * a, w + 0.01 * b
            q = q + 0.01 * w
        return np.column_stack((v, w))

    for scale in (1, -1, 0):
        seed = (scale * rng.normal(size=(7, 2))).astype(np.float32)
        args = jax.device_put((u, seed), gpu_device())
        with jax.transfer_guard("disallow"):
            y, g = jax.block_until_ready(run(*args))
        assert y.device == g.device == gpu_device()
        np.testing.assert_allclose(np.asarray(y), simulate(u), atol=1e-7, rtol=1e-7)
        direction = rng.normal(size=u.shape)
        delta = 1e-5 * direction
        fd = ((simulate(u + delta) - simulate(u - delta)) * seed).sum(axis=1) / 2e-5
        np.testing.assert_allclose((np.asarray(g) * direction).sum(axis=(0, 2)), fd, atol=1e-7, rtol=1e-6)
        u = -u
    with pytest.raises(ValueError, match="controls"):
        run(args[0][:-1], args[1])
