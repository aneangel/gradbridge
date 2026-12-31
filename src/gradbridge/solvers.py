"""CUDA solvers with an explicit fused first-order pullback."""

import ctypes
import math
import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ._native import build

_KINDS = ("solve", "springs", "pendulum")


@lru_cache(None)
def _library():
    nvcc = os.environ.get("NVCC", "nvcc")
    version = subprocess.check_output([nvcc, "--version"], text=True).split("release ")[1].split(",")[0]
    return build(Path(__file__).with_name("_solvers.cu"), "solvers", version, ["-arch=all-major", "-std=c++17"], nvcc=nvcc)


def _check(kind, a, b, w):
    n = a.shape[0] if a.ndim else 0
    if kind == 2:
        n = math.prod(a.shape)
        valid = a.shape == b.shape
    elif kind in (8, 9):
        valid = (
            a.ndim == 3 and a.shape[1] in (32, 64, 128) and a.shape[1] == a.shape[2]
            and b.shape == ((n,) if kind == 8 else (n, a.shape[1], 2))
        )
    elif kind == 7:
        valid = a.ndim == 3 and 0 < a.shape[1] <= 64 and a.shape[1] == a.shape[2] and b.shape == (n, a.shape[1], 2)
    elif kind == 3:
        valid = a.ndim == 3 and a.shape[2] == a.shape[1] + 1 and b.shape == (n, a.shape[1], 2)
    elif kind in (4, 5):
        valid = (
            a.ndim == 3 and a.shape[1] == 3 and b.shape == ((1, 1, 1) if kind == 5 else (n, 2, a.shape[2]))
        )
    elif kind == 6:
        valid = a.shape == (n, 16, 5) and b.shape == (n, 16)
    else:
        valid = a.shape == (n, 16, 16) and b.shape == (n, 16, 2)
    if not valid or w.shape != b.shape or not 0 < n <= 2**23 - 1:
        raise ValueError("expected matching solver inputs and cotangent")
    if b.dtype != w.dtype:
        raise TypeError("RHS and cotangent must have the same dtype")
    return n


@lru_cache(None)
def _jax_target():
    import jax
    import jaxlib
    from jaxlib.xla_client import CustomCallTargetTraits

    flags = [f"-I{jax.ffi.include_dir()}", "-std=c++17", str(_library())]
    path = build(Path(__file__).with_name("_solver_ffi.cc"), "solver_ffi", jaxlib.__version__, flags)
    lib = ctypes.CDLL(str(path))
    jax.ffi.register_ffi_target(
        "gradbridge_solver", jax.ffi.pycapsule(lib.GradbridgeSolver), platform="CUDA",
        traits=CustomCallTargetTraits.COMMAND_BUFFER_COMPATIBLE,
    )
    return lib


def _jax(kind):
    import jax
    import jax.numpy as jnp

    _jax_target()

    def run(a, b, w):
        _check(kind, a, b, w)
        if kind >= 8:
            if a.dtype != jnp.float64 or b.dtype not in (jnp.float32, jnp.float64):
                raise TypeError("expected double precision map")
            specs = tuple(jax.ShapeDtypeStruct(t.shape, b.dtype) for t in (b, a, b))
            return jax.ffi.ffi_call("gradbridge_solver", specs)(a, b, w, kind=np.int64(kind))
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
        if kind in (10, 11):
            batch, n, _ = a.shape
            return b.new_empty(b.shape), a.new_empty((batch, n, n + int(kind == 10))), b.new_empty(b.shape)
        return tuple(torch.empty_like(t, dtype=b.dtype, memory_format=torch.contiguous_format) for t in (b, a, b))

    return solve


def _torch(kind):
    import torch

    solve = _torch_op()

    def run(a, b, w):
        _check(kind, a, b, w)
        if kind >= 8:
            return solve(a.detach(), b.detach(), w.detach(), kind)
        if b.dtype not in (torch.float32, torch.float64) or a.dtype not in (
            b.dtype,
            torch.float16,
            torch.bfloat16,
        ):
            raise TypeError("expected FP32 or FP64 with optional low-precision coefficients")
        x, da, db = solve(a.detach().to(b.dtype), b.detach(), w.detach(), kind)
        return x, da.to(a.dtype), db

    return run


class _DenseLU(NamedTuple):
    data: object


class _BandsLU(NamedTuple):
    data: object


def _backend(kind, framework):
    if framework == "jax":
        return _jax(kind)
    if framework == "torch":
        return _torch(kind)
    raise ValueError("expected jax or torch")


def factorized_vjp(problem, framework):
    """Return prepare(A) and apply(factors, B, W) for repeated CUDA solves.

    Dense A has shape (batch, n, n) with n <= 128. Tridiagonal A has
    shape (n, 3, batch) in lower, diagonal, upper order. Use FP32 or
    FP64 throughout. The snapshot is independent of subsequent edits
    to A. Rebuild it when coefficients change. The returned gradients
    are with respect to the original matrix and RHS, not the factors.
    """
    if problem not in ("dense", "tridiagonal"):
        raise ValueError("expected dense or tridiagonal")
    dense = problem == "dense"
    solve = _backend(3 if dense else 4, framework)
    factor_bands = _backend(5, framework)
    if framework == "torch":
        import torch as xp
    else:
        import jax.numpy as xp
        import jax.scipy.linalg as jl

    def prepare(a):
        if a.ndim != 3 or min(a.shape) < 1 or a.dtype not in (xp.float32, xp.float64):
            raise ValueError("expected nonempty rank-3 FP32 or FP64 coefficients")
        if framework == "torch":
            a = a.detach()
        if not dense:
            if a.shape[1] != 3:
                raise ValueError("expected (n, 3, batch) bands")
            dummy = a[:1, :1, :1]
            return _BandsLU(factor_bands(a, dummy, dummy)[1])
        if a.shape[1] != a.shape[2] or a.shape[1] > 128:
            raise ValueError("expected square matrices of order 1 to 128")
        if framework == "torch":
            lu, piv = xp.linalg.lu_factor(a)
            packed = xp.cat((lu, (piv - 1).to(a.dtype).unsqueeze(-1)), dim=-1)
        else:
            lu, piv = jl.lu_factor(a)
            packed = xp.concatenate((lu, piv.astype(a.dtype)[..., None]), axis=-1)
        return _DenseLU(packed)

    def apply(factors, b, w):
        if not isinstance(factors, _DenseLU if dense else _BandsLU):
            raise TypeError("expected matching factors from prepare")
        if factors.data.dtype != b.dtype:
            raise TypeError("factors and RHS must have the same dtype")
        x, da, db = solve(factors.data, b, w)
        return x, da[..., :-1] if dense else da, db

    return prepare, apply


def solver_vjp(problem, framework):
    """Return a CUDA function taking (A, B, W) and returning (X, dA, dB) for cotangent W.

    For dense and tridiagonal inputs see factorized_vjp. The chain
    accepts (batch, 16, 5) arrays of absolute angle, angular velocity,
    length, tip mass and armature, with torques and seeds of shape
    (batch, 16). It returns accelerations and both input gradients.

    The original solve and springs kernels solve AX = B or (I - A)X = B for strictly row diagonally dominant
    systems of shape (batch, 16, 16) with two RHS. The pendulum solves
    X + A sin(X) = B elementwise for |A| <= 0.5. Invalid systems or failed
    nonlinear convergence give NaNs. No higher-order AD is registered.
    """
    if problem in ("dense", "tridiagonal"):
        prepare, apply = factorized_vjp(problem, framework)

        def run(a, b, w):
            return apply(prepare(a), b, w)

        return run
    if problem == "chain":
        return _backend(6, framework)
    return _backend(_KINDS.index(problem), framework)


class DensePlan(NamedTuple):
    """Reusable snapshot. Compile apply(factors, B, W) with factors as a dynamic argument."""

    factors: object
    apply: object
    strategy: str
    dtype: object
    condition_bound: float


def _inspect_dense(a):
    if not np.isfinite(a).all():
        raise ValueError("expected finite coefficients")
    symmetric = np.array_equal(a, a.swapaxes(-1, -2))
    if symmetric:
        diag = a.diagonal(axis1=-2, axis2=-1)
        sums = np.abs(a).sum(-1)
        lower = (2 * diag - sums).min(-1)
        if np.all(lower > 0):
            return True, True, float(np.max(sums.max(-1) / lower))
        spectrum = np.linalg.eigvalsh(a)
        positive = bool(np.all(spectrum > 0))
        values = np.abs(spectrum)
    else:
        positive = False
        values = np.linalg.svd(a, compute_uv=False)
    if np.any(values.min(-1) <= np.finfo(float).eps * a.shape[-1] * values.max(-1)):
        raise ValueError("numerically singular matrix")
    return symmetric, positive, float(np.max(values.max(-1) / values.min(-1)))


def _dominance(a, xp, pt):
    # For symmetric positive diagonally dominant batches only a scalar
    # Gershgorin bound needs to cross the device boundary.
    a = a.double() if pt else a.astype(xp.float64)
    diag = a.diagonal(dim1=-2, dim2=-1) if pt else xp.diagonal(a, axis1=-2, axis2=-1)
    sums = xp.abs(a).sum(-1)
    lower = xp.amin(2 * diag - sums, -1)
    valid = xp.all(a == a.mT) & xp.all(lower > 0)
    return xp.where(valid, xp.amax(xp.amax(sums, -1) / lower), -1.0)


@lru_cache(None)
def _jax_dominance():
    import jax
    import jax.numpy as jnp

    return jax.jit(lambda a: _dominance(a, jnp, False))


def _pack_positive(a, xp, pt):
    factor = xp.linalg.cholesky(a)
    lower = xp.tril(factor, -1)
    diag = factor.diagonal(dim1=-2, dim2=-1) if pt else xp.diagonal(factor, axis1=-2, axis2=-1)
    n = a.shape[1]
    eye = xp.eye(n, dtype=a.dtype, device=a.device) if pt else xp.eye(n, dtype=a.dtype)
    return lower + lower.mT + eye / diag[..., None]


@lru_cache(None)
def _jax_positive():
    import jax
    import jax.numpy as jnp

    return jax.jit(lambda a: _pack_positive(a, jnp, False))


@lru_cache(None)
def _sweep(framework):
    run = _backend(8, framework)
    if framework == "torch":
        import torch

        def prepare(a):
            a = a.double()
            dummy = a.new_empty(a.shape[0])
            bounds, factors, valid = run(a, dummy, dummy)
            return factors, torch.where(valid.amin() > 0, bounds.amax(), -1.0)

    else:
        import jax
        import jax.numpy as jnp

        @jax.jit
        def prepare(a):
            a = a.astype(jnp.float64)
            dummy = jnp.zeros(a.shape[0], dtype=a.dtype)
            bounds, factors, valid = run(a, dummy, dummy)
            return factors, jnp.where(valid.min() > 0, bounds.max(), -1.0)

    return prepare


def plan_dense(a, framework, *, strategy="auto", max_condition=32.0, horizon=1):
    """Inspect a fixed dense batch eagerly and return a reusable first-order solve plan.

    Use plan.apply(plan.factors, B, W) with two RHS. FP64 is retained
    or selected for orders above 128 or when horizon times the condition estimate exceeds
    max_condition. This is a heuristic for repeated steps. Supply the
    original coefficients before quantization. Promotion cannot restore
    bits already lost. Replan after changing any coefficient.
    """
    if strategy not in ("auto", "native", "fused") or not np.isfinite(max_condition) or max_condition < 1:
        raise ValueError("expected auto, native or fused and a finite condition limit >= 1")
    if not isinstance(horizon, int) or horizon < 1:
        raise ValueError("expected a positive integer horizon")
    pt = framework == "torch"
    if pt:
        import torch as xp

        a = a.detach()
    elif framework == "jax":
        import jax
        import jax.numpy as xp
        import jax.scipy.linalg as jl
    else:
        raise ValueError("expected jax or torch")
    if a.ndim != 3 or min(a.shape) < 1 or a.shape[1] != a.shape[2]:
        raise ValueError("expected nonempty (batch, n, n) matrices")
    if a.dtype not in (xp.float16, xp.bfloat16, xp.float32, xp.float64):
        raise TypeError("expected real floating point coefficients")
    gpu = a.is_cuda if pt else a.device.platform == "gpu"
    bound = -1.0
    swept = None
    if strategy == "auto" and gpu and a.shape[1] in (32, 64, 128) and (pt or jax.config.x64_enabled):
        swept, estimate = _sweep(framework)(a)
        bound = float(estimate)
        if not np.isfinite(bound) or not 1 <= bound <= 32:
            swept = None
    elif gpu and (pt or jax.config.x64_enabled):
        bound = float(_dominance(a, xp, True) if pt else _jax_dominance()(a))
    if np.isfinite(bound) and bound >= 1:
        symmetric = positive = True
    else:
        host = a.cpu().double().numpy() if pt else np.asarray(a, dtype=np.float64)
        symmetric, positive, bound = _inspect_dense(host)
    if not np.isfinite(bound):
        raise ValueError("unbounded condition estimate")
    wide = a.dtype == xp.float64 or a.shape[1] > 128 or bound * horizon > max_condition
    if wide and not pt and not jax.config.x64_enabled:
        raise ValueError("enable jax_enable_x64 for FP64 fallback")
    dtype = xp.float64 if wide else xp.float32
    a = a.to(dtype) if pt else a.astype(dtype)
    n = a.shape[1]
    # Amortize a double precision inverse only for well-conditioned
    # fixed systems. Torch favors the fused solve through order 32.
    use_map = (
        gpu
        and positive
        and bound <= 32
        and (32 < n if pt else 32 <= n)
        and n <= 128
        and (pt or jax.config.x64_enabled)
    )
    fused = strategy == "fused" or (strategy == "auto" and gpu and n <= 64 and not use_map)
    if fused and (not gpu or n > 128):
        raise ValueError("fused requires CUDA and order <= 128")
    if swept is not None:
        name = "sweep"
        factors = swept
        if pt:
            solve = _backend(9, framework)
        else:
            # XLA can fuse the rank-two update with its surrounding graph.
            def solve(f, b, w):
                pair = xp.concatenate((b, w), -1).astype(xp.float64)
                y = (f @ pair).astype(dtype)
                x, v = y[..., :2], y[..., 2:]
                da = -v[..., :1] * x[:, None, :, 0] - v[..., 1:] * x[:, None, :, 1]
                return x, da, v
    elif fused and positive and n <= 64 and not (strategy == "auto" and pt and n == 32 and not wide):
        name = "fused_cholesky"
        factors = _pack_positive(a, xp, True) if pt else _jax_positive()(a)
        solve = _backend(7, framework)
    elif fused:
        name = "fused_lu"
        prepare, solve = factorized_vjp("dense", framework)
        factors = prepare(a)
    else:
        chol = positive and not wide
        if use_map:
            name = "symmetric_map"
            factors = xp.linalg.inv(a.double() if pt else a.astype(xp.float64))
        elif chol:
            name = "combined_cholesky"
            factors = xp.linalg.cholesky(a)
        else:
            name = "combined_lu" if symmetric else "native_lu"
            factors = xp.linalg.lu_factor(a) if pt else jl.lu_factor(a)

        def solve(f, b, w):
            if symmetric:
                pair = xp.concatenate((b, w), -1)
                if use_map:
                    if pt:
                        y = (f @ pair.double()).to(dtype)
                    else:
                        y = (f @ pair.astype(xp.float64)).astype(dtype)
                elif chol:
                    y = xp.cholesky_solve(pair, f) if pt else jl.cho_solve((f, True), pair)
                else:
                    y = xp.linalg.lu_solve(*f, pair) if pt else jl.lu_solve(f, pair)
                x, v = y[..., :2], y[..., 2:]
            elif pt:
                x = xp.linalg.lu_solve(*f, b)
                v = xp.linalg.lu_solve(*f, w, adjoint=True)
            else:
                x = jl.lu_solve(f, b)
                v = jl.lu_solve(f, w, trans=1)
            da = -v @ x.mT if pt else xp.matmul(-v, x.mT, precision="highest")
            return x, da, v

    shape = (*a.shape[:2], 2)

    def apply(f, b, w):
        if b.shape != shape or w.shape != shape:
            raise ValueError("expected matching (batch, n, 2) inputs")
        if b.dtype != w.dtype or b.dtype not in (xp.float32, dtype):
            raise TypeError("expected matching FP32 or plan precision inputs")
        if pt:
            return solve(f, b.detach().to(dtype), w.detach().to(dtype))
        return solve(f, b.astype(dtype), w.astype(dtype))

    return DensePlan(factors, apply, name, dtype, bound)


class ResidentFactors(NamedTuple):
    """Device snapshot. Status per system is 1 for sweep, 0 for LU and -1 for failure."""

    data: object
    bound: object
    status: object
    matrix: object = None


class ResidentDiagnostics(NamedTuple):
    """Per-system device arrays for the factorization and both solve histories."""

    status: object
    primal: object
    adjoint: object
    finite: object
    underflow: object


def resident_dense(framework, *, diagnostics=False):
    """Return prepare(A) and rollout(snapshot, B, increments, W) for fixed dense batches.

    Each step computes S[t+1] = solve(A, S[t]) + increments[:, t], with
    S[0] = B. Return S[-1], dA, dB and dIncrements for terminal cotangent
    W. Use (batch, n, n) matrices, (batch, n, 2) states and cotangents,
    and (batch, steps, n, 2) increments. Supported orders are 32, 64
    and 128. Computation and outputs are FP64. Detected factor failures yield NaNs.
    With diagnostics=True, return (outputs, diagnostics) with per-system
    relative residuals, finiteness and a possible underflow flag.
    Construct once outside compilation or CUDA graph capture.
    """
    pt = framework == "torch"
    if pt:
        import torch as xp

        op = _torch_op()

        def invoke(kind, a, b, w):
            return op(a, b, w, kind)

        def cast(t):
            return t.detach().double()

    elif framework == "jax":
        import jax
        import jax.numpy as xp

        if not jax.config.x64_enabled:
            raise ValueError("enable jax_enable_x64 for resident trajectories")
        _jax_target()

        def invoke(kind, a, b, w):
            batch, n, _ = a.shape
            history = b.shape if kind == 10 else (batch * (b.shape[1] + 1), n, 2)
            shapes = (history, (batch, n, n + int(kind == 10)), b.shape)
            specs = tuple(jax.ShapeDtypeStruct(shape, xp.float64) for shape in shapes)
            return jax.ffi.ffi_call("gradbridge_solver", specs)(a, b, w, kind=np.int64(kind))

        def cast(t):
            return t.astype(xp.float64)

    else:
        raise ValueError("expected jax or torch")

    def prepare(a):
        if a.ndim != 3 or a.shape[0] == 0 or a.shape[1] not in (32, 64, 128) or a.shape[1] != a.shape[2]:
            raise ValueError("expected (batch, n, n) with n in (32, 64, 128)")
        if a.shape[0] * a.shape[1] * (a.shape[1] + 1) > 2**31 - 1:
            raise ValueError("resident factors exceed 32-bit indexing")
        if a.dtype not in (xp.float32, xp.float64):
            raise TypeError("expected FP32 or FP64 coefficients")
        a = cast(a)
        dummy = a.new_empty(a.shape[0]) if pt else xp.zeros(a.shape[0], dtype=a.dtype)
        bound, data, status = invoke(10, a, dummy, dummy)
        matrix = (a.clone() if pt else a) if diagnostics else None
        return ResidentFactors(data, bound, status, matrix)

    def rollout(snapshot, b, increments, w):
        if not isinstance(snapshot, ResidentFactors):
            raise TypeError("expected a resident snapshot from prepare")
        batch, n, _ = snapshot.data.shape
        if b.shape != (batch, n, 2) or w.shape != b.shape:
            raise ValueError("expected matching (batch, n, 2) state and cotangent")
        if (increments.ndim != 4 or increments.shape[1] < 1 or
                increments.shape != (batch, increments.shape[1], n, 2)):
            raise ValueError("expected (batch, steps, n, 2) increments with steps >= 1")
        if any(t.dtype not in (xp.float32, xp.float64) for t in (b, increments, w)):
            raise TypeError("expected FP32 or FP64 trajectory inputs")
        b, increments, w = cast(b), cast(increments), cast(w)
        ends = xp.stack((b, w), 1)
        steps = increments.shape[1]
        if batch * (steps + 1) * n * 2 > 2**31 - 1:
            raise ValueError("resident history exceeds 32-bit indexing")
        history, da, v = invoke(11, snapshot.data, increments, ends)
        last = xp.where(snapshot.status[:, None, None] < 0, float("nan"), w)
        di = xp.concatenate((v[:, 1:], last[:, None]), 1)
        outputs = history[-batch:], da, v[:, 0], di
        if not diagnostics:
            return outputs
        if snapshot.matrix is None:
            raise ValueError("prepare the snapshot with diagnostics=True")
        x = history[:-batch].reshape(increments.shape)
        rhs = xp.concatenate((b[:, None], x[:, :-1] + increments[:, :-1]), 1)

        def check(matrix, solution, target):
            product = xp.einsum("bij,btjk->btik", matrix, solution)
            scale = xp.amax(xp.abs(target), 2)
            error = xp.amax(xp.abs(product - target), 2)
            ratio = error / xp.where(scale > 0, scale, 1.0)
            size = xp.amax(xp.abs(solution), 2)
            tiny = (scale > 0) & (size < np.finfo(np.float64).tiny)
            return xp.amax(ratio, (1, 2)), xp.any(tiny, (1, 2))

        primal, small_x = check(snapshot.matrix, x, rhs)
        adjoint, small_v = check(snapshot.matrix.swapaxes(1, 2), v, di)
        finite = xp.isfinite(primal) & xp.isfinite(adjoint)
        for value in outputs:
            finite = finite & xp.all(xp.isfinite(value.reshape(batch, -1)), 1)
        return outputs, ResidentDiagnostics(snapshot.status, primal, adjoint, finite, small_x | small_v)

    return prepare, rollout
