"""gradbridge: gradients that cross framework boundaries.

Wrap a function from one framework, use it -- and differentiate through it --
from any other::

    import gradbridge as gb

    f = gb.from_jax(jax_fn)          # JAX function -> protocol object
    torch_f = gb.to_torch(f)         # ...callable from PyTorch
    torch_f(x).sum().backward()      # gradients flow back into JAX

Sources:   from_torch, from_jax, from_tf, from_numpy, from_warp
Consumers: to_torch,   to_jax,   to_tf,   to_numpy,   to_warp

Framework adapters are imported lazily, so only the frameworks you use need to
be installed.
"""

from ._check import CompareReport, GradcheckReport, compare, gradcheck
from ._convert import HostCopyWarning
from ._core import DiffFunction, MaxOrderError, Spec, as_diff_function

__version__ = "0.5.0"

__all__ = [
    "DiffFunction",
    "solver_vjp",
    "factorized_vjp",
    "plan_dense",
    "resident_dense",
    "Spec",
    "MaxOrderError",
    "HostCopyWarning",
    "as_diff_function",
    "from_torch",
    "from_jax",
    "from_tf",
    "from_numpy",
    "capture_warp_rollout",
    "capture_warp_vjp",
    "from_warp",
    "to_torch",
    "to_jax",
    "to_tf",
    "to_numpy",
    "to_warp",
    "invalidate_warp_residuals",
    "convert",
    "gradcheck",
    "compare",
    "GradcheckReport",
    "CompareReport",
]


def resident_dense(framework, *, diagnostics=False):
    """Build GPU-resident dense trajectories. See :func:`gradbridge.solvers.resident_dense`."""
    from .solvers import resident_dense as _f

    return _f(framework, diagnostics=diagnostics)


def plan_dense(a, framework, **kwargs):
    """Choose precision and reusable factors. See :func:`gradbridge.solvers.plan_dense`."""
    from .solvers import plan_dense as _f

    return _f(a, framework, **kwargs)


def factorized_vjp(problem, framework):
    """Build reusable CUDA factor and solve functions. See :func:`gradbridge.solvers.factorized_vjp`."""
    from .solvers import factorized_vjp as _f

    return _f(problem, framework)


def solver_vjp(problem, framework):
    """Build a fused CUDA solution and VJP. See :func:`gradbridge.solvers.solver_vjp`."""
    from .solvers import solver_vjp as _f

    return _f(problem, framework)


def from_torch(fn, **kwargs):
    """Wrap a PyTorch function. See :func:`gradbridge.torch.from_torch`."""
    from .torch import from_torch as _f

    return _f(fn, **kwargs)


def from_jax(fn, **kwargs):
    """Wrap a JAX function. See :func:`gradbridge.jax.from_jax`."""
    from .jax import from_jax as _f

    return _f(fn, **kwargs)


def from_tf(fn, **kwargs):
    """Wrap a TensorFlow function. See :func:`gradbridge.tf.from_tf`."""
    from .tf import from_tf as _f

    return _f(fn, **kwargs)


def from_numpy(fn, **kwargs):
    """Wrap a NumPy function. See :func:`gradbridge.numpy.from_numpy`."""
    from .numpy import from_numpy as _f

    return _f(fn, **kwargs)


def capture_warp_rollout(step, states, controls, observe):
    """Capture a rollout. See :func:`gradbridge.warp.capture_warp_rollout`."""
    from .warp import capture_warp_rollout as _f

    return _f(step, states, controls, observe)


def capture_warp_vjp(fn, *examples):
    """Capture both Warp passes for JAX. See :func:`gradbridge.warp.capture_warp_vjp`."""
    from .warp import capture_warp_vjp as _f

    return _f(fn, *examples)


def from_warp(fn, **kwargs):
    """Wrap a function that launches Warp kernels. See :func:`gradbridge.warp.from_warp`."""
    from .warp import from_warp as _f

    return _f(fn, **kwargs)


def to_torch(fn, **kwargs):
    """Expose a gradbridge function to PyTorch. See :func:`gradbridge.torch.to_torch`."""
    from .torch import to_torch as _f

    return _f(fn, **kwargs)


def to_jax(fn, **kwargs):
    """Expose a gradbridge function to JAX. See :func:`gradbridge.jax.to_jax`."""
    from .jax import to_jax as _f

    return _f(fn, **kwargs)


def to_tf(fn, **kwargs):
    """Expose a gradbridge function to TensorFlow. See :func:`gradbridge.tf.to_tf`."""
    from .tf import to_tf as _f

    return _f(fn, **kwargs)


def to_numpy(fn, **kwargs):
    """Expose a gradbridge function to NumPy. See :func:`gradbridge.numpy.to_numpy`."""
    from .numpy import to_numpy as _f

    return _f(fn, **kwargs)


def to_warp(fn, **kwargs):
    """Expose a gradbridge function to Warp. See :func:`gradbridge.warp.to_warp`."""
    from .warp import to_warp as _f

    return _f(fn, **kwargs)


def invalidate_warp_residuals(*arrays):
    """Notify gradbridge of external Warp buffer writes. See :func:`gradbridge.warp.invalidate_residuals`."""
    from .warp import invalidate_residuals

    invalidate_residuals(*arrays)


_SOURCES = {"torch": from_torch, "jax": from_jax, "tf": from_tf, "tensorflow": from_tf, "numpy": from_numpy, "warp": from_warp}
_CONSUMERS = {"torch": to_torch, "jax": to_jax, "tf": to_tf, "tensorflow": to_tf, "numpy": to_numpy, "warp": to_warp}


def convert(fn, *, src: str, dst: str, src_options: dict = None, dst_options: dict = None):
    """One-step bridge: ``convert(jax_fn, src="jax", dst="torch")``."""
    try:
        source, consumer = _SOURCES[src], _CONSUMERS[dst]
    except KeyError as e:
        raise ValueError(f"unknown framework {e.args[0]!r}; choose from {sorted(_SOURCES)}") from None
    return consumer(source(fn, **(src_options or {})), **(dst_options or {}))
