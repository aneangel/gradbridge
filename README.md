# Gradbridge

Use a function from one Python framework in another and differentiate through it.
Gradbridge connects **PyTorch, JAX, TensorFlow, NVIDIA Warp and NumPy**.

[Interactive spring demo](https://aneangel.github.io/gradbridge/) · [User guide](https://github.com/aneangel/gradbridge/blob/main/docs/guide.md) · [Benchmarks](https://github.com/aneangel/gradbridge/blob/main/benchmarks/RESULTS.md) · [PyPI](https://pypi.org/project/gradbridge/)

## Quick start

Install the frameworks you use. This example runs on CPU with Python 3.10+.

```bash
pip install "gradbridge[torch,jax]"
```

Wrap a JAX function with `from_jax`, then call it from PyTorch with `to_torch`.

```python
import gradbridge as gb
import jax.numpy as jnp
import torch

predict = gb.to_torch(gb.from_jax(lambda x: jnp.sin(x) ** 2))

x = torch.tensor([0.0, 0.5], requires_grad=True)
predict(x).sum().backward()
print(x.grad)  # tensor([0.0000, 0.8415])
```

The function runs in JAX. PyTorch receives the gradient on `x` without a custom backward function.

## When to use it

- **Train through a simulator.** [Fit a spring with PyTorch and Warp](https://github.com/aneangel/gradbridge/blob/main/examples/spring_identification.py) or [run Warp inside JAX](https://github.com/aneangel/gradbridge/blob/main/examples/warp_sim_in_jax.py).
- **Compile repeated calls.** `native=True` lets JAX or PyTorch compile supported arithmetic, reductions, matrix operations and fixed iterations from the other framework.
- **Differentiate a rollout.** [Capture a Warp simulation and its backward pass](https://github.com/aneangel/gradbridge/blob/main/docs/guide.md#multi-step-warp-rollouts) in one CUDA graph. A specialized CartPole kernel combines both passes.
- **Reuse a fixed matrix.** The optional [CUDA solvers](https://github.com/aneangel/gradbridge/blob/main/docs/guide.md#reuse-fixed-systems-across-simulation-steps) compute first-order gradients and reuse dense or tridiagonal factors across steps. They require a CUDA toolkit and C++ compiler.

Supported GPU paths share device buffers. NumPy runs on the host and uses finite differences unless you supply derivatives. Check the [support matrix](https://github.com/aneangel/gradbridge/blob/main/docs/guide.md#what-works) for batching and higher derivatives.

[Validation](https://github.com/aneangel/gradbridge/blob/main/docs/validation.md) · [Limitations](https://github.com/aneangel/gradbridge/blob/main/docs/limitations.md) · [Apache 2.0](https://github.com/aneangel/gradbridge/blob/main/LICENSE)
