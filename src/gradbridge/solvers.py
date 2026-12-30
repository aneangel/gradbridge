"""CUDA solvers with an explicit fused first-order pullback."""

import ctypes
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from ._native import build

_KINDS = ("solve", "springs", "pendulum")


@lru_cache(None)
def _library():
    nvcc = os.environ.get("NVCC", "nvcc")
    version = subprocess.check_output([nvcc, "--version"], text=True).split("release ")[1].split(",")[0]
    return build(Path(__file__).with_name("_solvers.cu"), "solvers", version, ["-arch=all-major"], nvcc=nvcc)


def _check(kind, a, b, w):
    n = a.shape[0] if a.ndim else 0
    if kind == 2:
        n = math.prod(a.shape)
        valid = a.shape == b.shape
    else:
        valid = a.shape == (n, 16, 16) and b.shape == (n, 16, 2)
    if not valid or w.shape != b.shape or not 0 < n <= 2**23 - 1:
        raise ValueError("expected matching pendulum arrays or (batch,16,16) and two (batch,16,2) arrays")
    if b.dtype != w.dtype:
        raise TypeError("RHS and cotangent must have the same dtype")
    return n


@lru_cache(None)
def _jax_target():
    import jax
    import jaxlib

    flags = [f"-I{jax.ffi.include_dir()}", "-std=c++17", str(_library())]
    path = build(Path(__file__).with_name("_solver_ffi.cc"), "solver_ffi", jaxlib.__version__, flags)
    lib = ctypes.CDLL(str(path))
    jax.ffi.register_ffi_target("gradbridge_solver", jax.ffi.pycapsule(lib.GradbridgeSolver), platform="CUDA")
    return lib


def _jax(kind):
    import jax
    import jax.numpy as jnp

    _jax_target()

    def run(a, b, w):
        _check(kind, a, b, w)
        if b.dtype not in (jnp.float32, jnp.float64) or a.dtype not in (b.dtype, jnp.float16, jnp.bfloat16):
            raise TypeError("expected FP32 or FP64 with optional low-precision coefficients")
        specs = tuple(jax.ShapeDtypeStruct(t.shape, b.dtype) for t in (b, a, b))
        x, da, db = jax.ffi.ffi_call("gradbridge_solver", specs)(a.astype(b.dtype), b, w, kind=np.int64(kind))
        return x, da.astype(a.dtype), db

    return run


@lru_cache(None)
def _torch_op():
    import torch

    from torch.utils.cpp_extension import include_paths, library_paths

    flags = [
        "-std=c++20",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        *(f"-I{d}" for d in include_paths("cuda")),
        *(f"-L{d}" for d in library_paths("cuda")),
        str(_library()),
        "-ltorch_cpu",
        "-lc10",
        "-lc10_cuda",
    ]
    path = build(Path(__file__).with_name("_solver_torch.cc"), "solver_torch", torch.__version__, flags)
    torch.ops.load_library(str(path))
    solve = torch.ops.gradbridge.solver_vjp.default

    @torch.library.register_fake(solve)
    def fake(a, b, w, kind):
        return tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in (b, a, b))

    return solve


def _torch(kind):
    import torch

    solve = _torch_op()

    def run(a, b, w):
        _check(kind, a, b, w)
        if b.dtype not in (torch.float32, torch.float64) or a.dtype not in (
            b.dtype,
            torch.float16,
            torch.bfloat16,
        ):
            raise TypeError("expected FP32 or FP64 with optional low-precision coefficients")
        x, da, db = solve(a.detach().to(b.dtype), b.detach(), w.detach(), kind)
        return x, da.to(a.dtype), db

    return run


def solver_vjp(problem, framework):
    """Return a CUDA function taking (A, B, W) and returning (X, dA, dB) for cotangent W.

    Solve AX = B or (I - A)X = B for strictly row diagonally dominant
    systems of shape (batch, 16, 16) with two RHS. The pendulum solves
    X + A sin(X) = B elementwise for |A| <= 0.5. Invalid systems or failed
    nonlinear convergence give NaNs. No higher-order AD is registered.
    """
    kind = _KINDS.index(problem)
    if framework == "jax":
        return _jax(kind)
    if framework == "torch":
        return _torch(kind)
    raise ValueError("expected jax or torch")
