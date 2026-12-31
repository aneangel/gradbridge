"""NVIDIA Warp adapter.

``from_warp`` turns a Python function that launches Warp kernels into a
DiffFunction. The forward pass is recorded on a ``wp.Tape`` and the backward
pass replays it. Warp's tape computes first-order adjoints only, so asking for
a second derivative raises :class:`gradbridge.MaxOrderError`.

``to_warp`` exposes any DiffFunction to Warp code: call it with Warp arrays
inside a ``wp.Tape`` and ``tape.backward()`` propagates gradients through it
via ``Tape.record_func``.
"""

from __future__ import annotations

import contextlib
import warnings
import weakref
from typing import Any, Callable, Optional, Sequence

import numpy as np
import warp as wp

from . import _convert
from ._core import DiffFunction, _as_tuple, as_diff_function, infer_n_inputs, split_primals

__all__ = ["capture_warp_rollout", "capture_warp_vjp", "from_warp", "to_warp", "invalidate_residuals"]

_FIRST_ORDER_ONLY = "Warp's Tape computes first-order adjoints only (no gradient-of-gradient)"


def _active_tape():
    """The currently active ``wp.Tape`` (Warp keeps it in a private runtime slot)."""
    try:
        return wp._src.context.runtime.tape
    except AttributeError:  # pragma: no cover - older/newer Warp layouts
        try:
            import warp.context as ctx

            return ctx.runtime.tape
        except Exception:
            return None


@contextlib.contextmanager
def _tape_paused():
    """Temporarily hide the active ``wp.Tape`` so launches inside are not recorded on it."""
    try:
        runtime = wp._src.context.runtime
    except AttributeError:  # pragma: no cover - older/newer Warp layouts
        import warp.context as ctx

        runtime = ctx.runtime
    tape, runtime.tape = runtime.tape, None
    try:
        yield
    finally:
        runtime.tape = tape


# =============================================================================
# Residual reuse detection
# =============================================================================
# A cached Warp tape replays adjoints that read the forward's arrays. Simulators reuse
# preallocated buffers, so a later call can overwrite what an earlier, not yet backpropagated
# tape depends on. Every recorded forward registers the memory its kernels touched; a later
# Warp call touching any of it marks the earlier residual stale, and its backward recomputes.
# Kernels may write arrays passed as inputs, so all touched memory counts as possibly written.
_LIVE_RESIDUALS: list = []


_UNSET = object()


class _Residual:
    __slots__ = ("tape", "wxs", "outs", "xs", "_ranges", "stale", "graph", "__weakref__")

    def __init__(self, tape, wxs, outs, xs, graph=None):
        self.tape, self.wxs, self.outs, self.xs = tape, wxs, outs, xs
        self._ranges = _UNSET
        self.stale = False
        self.graph = graph

    @property
    def ranges(self):
        if self.graph is not None:
            return self.graph.ranges
        # Computed only when an overlap check needs it: in the common forward -> backward pattern
        # no other residual is alive, and a long tape is never scanned.
        if self._ranges is _UNSET:
            self._ranges = _touched_ranges(self.tape)
        return self._ranges


# =============================================================================
# CUDA graphs (from_warp(..., capture=True))
# =============================================================================
# A graph replays every recorded launch with the addresses and scalar arguments it was captured
# with. So the graph owns fixed input buffers (inputs are copied in), and outputs and input
# gradients are cloned out before the next replay overwrites them. Each replay registers its
# residual like an eager forward: it overlaps the previous replay's memory, which marks that
# residual stale, so its backward recomputes.
_MAX_GRAPHS = 8  # per function: one graph per input signature (shape, dtype, device)
_NOT_CAPTURED = None  # bwd not captured yet: the first backward runs eagerly (fills tape.gradients)
_EAGER = False  # bwd cannot be captured (the tape records Python callbacks)


class _Graph:
    __slots__ = ("wxs", "tape", "outs", "cts", "fwd", "bwd", "_ranges", "clear")

    def __init__(self, wxs, tape, outs, fwd):
        self.wxs, self.tape, self.outs, self.fwd = wxs, tape, outs, fwd
        self.cts = {o: wp.empty_like(o, requires_grad=False) for o in dict.fromkeys(outs)}
        self.clear = None
        self.bwd = _NOT_CAPTURED
        self._ranges = _UNSET

    @property
    def ranges(self):
        if self._ranges is _UNSET:
            self._ranges = _touched_ranges(self.tape)
        return self._ranges


@wp.struct
class _GradientBuffer:
    words: wp.array(dtype=wp.uint32)


@wp.kernel(enable_backward=False)
def _clear_gradients(buffers: wp.array(dtype=_GradientBuffer)):
    i, lane = wp.tid()
    words = buffers[i].words
    for j in range(lane, words.shape[0], 128):
        words[j] = wp.uint32(0)


def _gradient_buffers(tape, device, *, exclude=(), minimum=32):
    """Batch small contiguous gradient clears on a captured tape with fixed addresses."""
    gradients = {a: g for a, g in tape.gradients.items() if a not in exclude}
    if len(gradients) < minimum or not hasattr(wp.types, "type_size_in_bytes"):
        return None
    spans = []
    for grad in gradients.values():
        if type(grad) is not wp.array or grad.device != device or not grad.is_contiguous:
            return None
        size = grad.size * wp.types.type_size_in_bytes(grad.dtype)
        if not size:
            continue
        if size > 131072 or size % 4 or grad.ptr % 4:
            return None
        spans.append((grad.ptr, size))
    if not spans:
        return None
    # The tape owns the allocations. Avoid racing writes for overlapping gradient views.
    buffers = []
    end = 0
    for ptr, size in sorted(spans):
        if ptr < end:
            return None
        end = ptr + size
        buf = _GradientBuffer()
        buf.words = wp.array(ptr=ptr, shape=size // 4, dtype=wp.uint32, device=device, copy=False)
        buffers.append(buf)
    wp.load_module(module=__name__, device=device)
    return wp.array(buffers, dtype=_GradientBuffer, device=device)


@contextlib.contextmanager
def _record_graph(device):
    # A borrowed XLA stream can lose its Warp registration when another wrapper
    # is collected. Record on an owned stream and replay on the caller's stream.
    stream = wp.get_stream(device)
    if not stream.owner:
        stream = wp.Stream(device)
    with wp.ScopedStream(stream, sync_enter=False, sync_exit=False):
        with wp.ScopedCapture(device=device, force_module_load=False) as cap:
            yield cap


def _warn_capture(name, reason):
    warnings.warn(
        f"gradbridge.from_warp('{name}', capture=True): {reason}; running without a CUDA graph.",
        stacklevel=4,
    )


def _is_plain_value(arg) -> bool:
    if arg is None or isinstance(arg, (bool, int, float, np.generic)):
        return True
    return hasattr(type(arg), "_wp_scalar_type_")  # Warp vector/matrix/quaternion/transform values


def _touched_ranges(tape):
    """Merged ``(lo, hi)`` address ranges of every array the tape's launches touched.

    ``None`` when the tape holds something it cannot describe (a recorded Python function, a
    struct argument): such a residual is treated as overlapping everything.
    """
    los, his = [], []
    for launch in tape.launches:
        if not isinstance(launch, list):
            return None
        for arg in (*launch[3], *launch[4]):
            if isinstance(arg, wp.array):
                if arg.ptr:
                    los.append(arg.ptr)
                    his.append(arg.ptr + max(arg.capacity, 1))
            elif not _is_plain_value(arg):
                return None
    if not los:
        return np.empty(0, np.uint64), np.empty(0, np.uint64)
    lo, hi = np.asarray(los, np.uint64), np.asarray(his, np.uint64)
    order = np.argsort(lo)
    lo, hi = lo[order], np.maximum.accumulate(hi[order])
    # Merge overlapping intervals: a new run starts where lo exceeds every earlier hi.
    starts = np.concatenate(([True], lo[1:] >= hi[:-1]))
    run = np.cumsum(starts) - 1
    merged_hi = np.zeros(int(run[-1]) + 1, np.uint64)
    np.maximum.at(merged_hi, run, hi)
    return lo[starts], merged_hi


def _overlaps(a, b) -> bool:
    if a is None or b is None:
        return True
    (alo, ahi), (blo, bhi) = a, b
    if not len(alo) or not len(blo):
        return False
    idx = np.searchsorted(alo, bhi, side="left") - 1  # last interval of a starting before each b ends
    valid = idx >= 0
    return bool(np.any(ahi[idx[valid]] > blo[valid]))


def _invalidate(new, everything=False, *, ranges=_UNSET):
    """Mark live residuals that ``new`` (a _Residual) may have overwritten stale.

    ``everything=True`` marks them all, for calls whose touched memory is unknown.
    """
    alive = []
    for ref in _LIVE_RESIDUALS:
        res = ref()
        if res is None:
            continue
        alive.append(ref)
        if res is not new and not res.stale and (
            everything or _overlaps(res.ranges, new.ranges if ranges is _UNSET else ranges)
        ):
            res.stale = True
    _LIVE_RESIDUALS[:] = alive


def invalidate_residuals(*arrays):
    """Notify gradbridge of writes to Warp buffers outside a bridged call.

    Call after modifying the arrays and before backward. Only cached tapes that
    touched those arrays are invalidated; their backward recomputes the forward.
    With no arguments, invalidate all cached Warp tapes. This inspects addresses
    only: it does not copy arrays or synchronize the GPU. The forward must rebuild
    intermediates from its saved inputs; changing hidden model inputs is not a
    reproducible recomputation.
    """
    if not arrays:
        _invalidate(None, everything=True)
        return
    if any(not isinstance(a, wp.array) for a in arrays):
        raise TypeError("invalidate_residuals expects Warp arrays")
    bounds = [(a.ptr, a.ptr + max(a.capacity, 1)) for a in arrays if a.ptr]
    lo = np.asarray([b[0] for b in bounds], dtype=np.uint64)
    hi = np.asarray([b[1] for b in bounds], dtype=np.uint64)
    _invalidate(None, ranges=(lo, hi))


def _zero_gradients(tape, *, scan=False, plan=None):
    """Zero every gradient buffer the tape's backward accumulates into.

    ``tape.zero()`` clears only what ``tape.gradients`` lists, which Warp fills during a
    backward: on a fresh tape it clears nothing, and preallocated buffers (a simulator's state)
    would carry the previous call's gradients into this one. Registering every recorded launch
    argument first, with Warp's own ``get_adjoint``, makes the list complete.
    """
    if scan or not tape.gradients:
        gradients, array = tape.gradients, wp.array
        for launch in tape.launches:
            if isinstance(launch, list):
                for arg in (*launch[3], *launch[4]):
                    if type(arg) is array:  # the common case, inlined: what get_adjoint records for it
                        if arg.grad is not None:
                            gradients[arg] = arg.grad
                    elif not _is_plain_value(arg):
                        tape.get_adjoint(arg)  # structs (their array fields) and other arrays
    # A different allocation during capture invalidates the warmup clear plan.
    if plan is not None:
        stable, buffers = plan
        if all(tape.gradients.get(a) is grad for a, grad in stable.items()):
            wp.launch(_clear_gradients, dim=(buffers.size, 128), inputs=[buffers], device=buffers.device)
            remaining = wp.Tape()
            remaining.gradients.update({a: g for a, g in tape.gradients.items() if a not in stable})
            remaining.zero()
            return
    tape.zero()


def capture_warp_rollout(step, states, controls, observe):
    """Capture a fixed-length rollout and its terminal VJP as one JAX call.

    Allocate one independent state per time boundary. Each call to
    ``step(src, control, dst)`` must write the next state without changing
    earlier values needed by the adjoint. ``observe(last)`` selects the
    differentiable outputs. Controls are time-major CUDA Warp arrays.
    The scratch and replay rules of :func:`capture_warp_vjp` apply.
    """
    states = tuple(states)
    if not isinstance(controls, wp.array) or controls.ndim < 2 or controls.shape[0] < 1:
        raise ValueError("expected time-major controls with at least one step")
    if len(states) != controls.shape[0] + 1 or len(set(map(id, states))) != len(states):
        raise ValueError("expected one distinct state per time boundary")

    def rollout(u):
        for t, dst in enumerate(states[1:]):
            step(states[t], u[t], dst)
        return observe(states[-1])

    return capture_warp_vjp(rollout, controls)


def capture_warp_vjp(fn: Callable, *examples: wp.array):
    """Build a JAX callable that replays the forward and its seeded adjoint together.

    Pass CUDA Warp arrays as examples. Construction runs both passes once. The
    callable takes the same primals followed by one cotangent per output and
    returns a tuple of outputs followed by input gradients. Use fixed shapes
    and float32 or float64 arrays on one device. Inputs are borrowed read-only.

    The launch sequence, scalar parameters and scratch addresses must be stable.
    Only scratch may be mutated. JAX can eliminate unused calls.
    Give each callable exclusive use of its scratch, including during replay.
    Custom tape callbacks must enqueue capture-safe work on the current stream.
    """
    from .jax import _ffi_signature

    if not examples or not isinstance(examples[0], wp.array) or not examples[0].device.is_cuda:
        raise ValueError("expected CUDA Warp array examples")
    device = examples[0].device
    n = len(examples)

    def specs(arrays):
        result = []
        for a in arrays:
            if (
                not isinstance(a, wp.array)
                or a.device != device
                or not a.size
                or a.dtype not in (wp.float32, wp.float64)
                or not a.is_contiguous
            ):
                raise ValueError("expected nonempty contiguous float32 or float64 arrays on one CUDA device")
            result.append((a.shape, np.dtype(a.dtype._type_)))
        return result

    def forward(xs):
        with wp.Tape() as tape:
            ys = _as_tuple(fn(*xs))
        if (
            not ys
            or any(not isinstance(y, wp.array) or y.grad is None for y in ys)
            or len(set(ys)) != len(ys)
        ):
            raise ValueError("expected distinct Warp outputs with requires_grad=True")
        return tape, ys

    def backward(tape, xs, ys, seeds, plan=None):
        for x in xs:
            tape.gradients[x] = x.grad
        _zero_gradients(tape, scan=True, plan=plan)
        tape.backward(grads=dict(zip(ys, seeds, strict=True)))

    inputs = specs(examples)
    with wp.ScopedDevice(device):
        warm = tuple(wp.clone(a, requires_grad=True) for a in examples)
        tape, outputs = forward(warm)
        values = specs(outputs)
        backward(tape, warm, outputs, [wp.zeros_like(y, requires_grad=False) for y in outputs])
        stable = {a: g for a, g in tape.gradients.items() if a not in warm}
        buffers = _gradient_buffers(tape, device, exclude=warm, minimum=8)
        plan = (stable, buffers) if buffers is not None else None
        wp.synchronize_device(device)

    def body(args, results):
        if args[0].device != device:
            raise ValueError(f"expected JAX inputs on {device}")
        # Bind the adjoints directly to XLA's result buffers for this graph.
        xs = tuple(
            wp.array(ptr=a.ptr, shape=a.shape, dtype=a.dtype, device=device, grad=g, requires_grad=True)
            for a, g in zip(args[:n], results[len(values) :], strict=True)
        )
        tape, ys = forward(xs)
        if specs(ys) != values:
            raise ValueError("Warp output signature changed during capture")
        backward(tape, xs, ys, args[n:], plan)
        for dst, src in zip(results[: len(values)], ys, strict=True):
            wp.copy(dst, src)

    signature = inputs + values
    fn_ffi, dims = _ffi_signature(wp, body, "warp_vjp", signature, values + inputs)
    ffi = wp.jax_callable(
        fn_ffi,
        num_outputs=len(dims),
        output_dims=dims,
        graph_mode=wp.JaxCallableGraphMode.WARP,
        vmap_method="sequential",
        has_side_effect=False,
    )

    def call(*args):
        if len(args) != len(signature) or any(
            a.shape != shape or a.dtype != dtype for a, (shape, dtype) in zip(args, signature)
        ):
            raise ValueError(f"expected primals and cotangents with signatures {signature}")
        return tuple(ffi(*args))

    return call


def _torch_cuda(t) -> bool:
    return _convert.framework_of(t) == "torch" and t.is_cuda


@wp.kernel
def _accumulate(dst: wp.array(dtype=Any), src: wp.array(dtype=Any)):
    i = wp.tid()
    dst[i] = dst[i] + src[i]


# =============================================================================
# Source: Warp program -> DiffFunction
# =============================================================================
def from_warp(
    fn: Callable,
    *,
    in_dtypes: Optional[Sequence] = None,
    device=None,
    n_inputs: Optional[int] = None,
    name: Optional[str] = None,
    batched: bool = False,
    capture: bool = False,
) -> DiffFunction:
    """Wrap ``fn(*wp_arrays) -> wp.array | tuple`` that launches Warp kernels.

    ``fn`` must allocate its outputs with ``requires_grad=True`` so the tape can
    hold their adjoints, e.g. ``wp.zeros_like(x, requires_grad=True)``.

    ``in_dtypes`` lets inputs be Warp vector/matrix types: a NumPy/Torch array
    of shape ``(N, 3)`` becomes ``wp.array(dtype=wp.vec3, shape=N)``.

    ``capture=True`` records ``fn``'s forward and backward as CUDA graphs on the
    second call with a given input signature and replays them afterwards, which
    removes the per-launch Python cost of many small kernels. ``fn`` must launch
    the same kernels on the same arrays with the same scalar arguments on every
    call: a replay reuses the captured scalars and arrays (reading their current
    contents), whatever ``fn`` would choose or allocate if it ran again. Each
    graph keeps one copy of the forward's intermediates.
    """
    name = name or getattr(fn, "__name__", "warp_fn")
    n_in = infer_n_inputs(fn, n_inputs)
    graphs: dict = {}  # input signature -> _Graph, or None when it cannot be captured
    seen: set = set()

    def _graph(wxs, build):
        """The graph for these inputs, captured on the second sighting; None means run eagerly."""
        if not wxs:
            return None
        device = wxs[0].device
        if not device.is_cuda or device.is_capturing or _convert.stream_is_capturing(wp.get_stream(device).cuda_stream):
            return None  # inside someone else's graph capture, launches must stay ordinary launches
        if any(x.device != device for x in wxs):
            return None
        key = tuple((x.shape, x.dtype, x.requires_grad) for x in wxs) + (device.ordinal,)
        if key in graphs or not build:
            return graphs.get(key)
        if key not in seen:
            seen.add(key)  # the first call runs eagerly: it compiles and loads every kernel
            return None
        if len(graphs) >= _MAX_GRAPHS:
            graphs[key] = None
            _warn_capture(name, f"more than {_MAX_GRAPHS} input shapes")
            return None
        graphs[key] = g = _capture(wxs, device)
        return g

    def _capture(wxs, device):
        static = [wp.empty_like(x, requires_grad=x.requires_grad) for x in wxs]
        tape = wp.Tape()
        try:
            with _record_graph(device) as cap:
                with tape:
                    outs = _as_tuple(fn(*static))
        except Exception as e:
            _warn_capture(name, f"capture failed ({type(e).__name__}: {str(e)[:200]})")
            return None
        _check_outputs(outs)
        return _Graph(static, tape, outs, cap.graph)

    def _replay(g, wxs, xs):
        for dst, src in zip(g.wxs, wxs):
            wp.copy(dst, src)
        wp.capture_launch(g.fwd)
        res = _Residual(g.tape, g.wxs, g.outs, xs, graph=g)
        _invalidate(res)
        _LIVE_RESIDUALS.append(weakref.ref(res))
        return tuple(wp.clone(o, requires_grad=False) for o in g.outs), res

    def _output_seeds(outs, cts, buffers=None):
        # Warp accepts one seed per array. A repeated output contributes once
        # per occurrence. Never accumulate into a caller-owned cotangent.
        if len(outs) != len(cts):
            raise ValueError(f"{name}: expected {len(outs)} output cotangents, got {len(cts)}")
        seeds = {}
        for o, c in zip(outs, cts):
            seed = _convert.to_warp(c, dtype=o.dtype, device=o.device)
            if seed.shape != o.shape:
                raise ValueError(f"{name}: cotangent shape {seed.shape} differs from output shape {o.shape}")
            if o in seeds:
                if buffers is None:
                    seeds[o] = wp.clone(seeds[o], requires_grad=False)
                if o.size:
                    wp.launch(_accumulate, dim=o.size, inputs=[seeds[o].flatten(), seed.flatten()], device=o.device)
            elif buffers is None:
                seeds[o] = seed
            else:
                seeds[o] = buffers[o]
                wp.copy(seeds[o], seed)
        return seeds

    def _replay_bwd(g, cts):
        # Populate fixed addresses before capture/replay, including duplicate sums.
        _output_seeds(g.outs, cts, g.cts)
        if g.bwd:
            wp.capture_launch(g.bwd)
        else:
            _zero_gradients(g.tape)
            g.tape.backward(grads=g.cts)
            if g.bwd is _NOT_CAPTURED:
                # Captured after a backward, so tape.gradients also lists the temporary adjoints
                # that backward allocated, and the recorded zero() clears all of them.
                g.bwd = _EAGER
                if all(isinstance(launch, list) for launch in g.tape.launches):
                    try:
                        device = g.wxs[0].device
                        g.clear = _gradient_buffers(g.tape, device)
                        with _record_graph(device) as cap:
                            if g.clear is None:
                                g.tape.zero()
                            else:
                                wp.launch(_clear_gradients, dim=(g.clear.size, 128), inputs=[g.clear], device=device)
                            g.tape.backward(grads=g.cts)
                        g.bwd = cap.graph
                    except Exception as e:
                        _warn_capture(name, f"capturing the backward failed ({type(e).__name__}: {str(e)[:200]})")
        return tuple(
            wp.clone(x.grad, requires_grad=False) if x.requires_grad and x.grad is not None else wp.zeros_like(x)
            for x in g.wxs
        )

    def _inputs(xs, requires_grad):
        out = []
        for i, x in enumerate(xs):
            dt = in_dtypes[i] if in_dtypes is not None and i < len(in_dtypes) else None
            rg = requires_grad and (dt is not None or _convert.is_float(x))
            out.append(_convert.to_warp(x, dtype=dt, requires_grad=rg, device=device))
        return out

    def _check_outputs(outs):
        for o in outs:
            if o.grad is None:
                raise RuntimeError(
                    f"gradbridge.from_warp('{name}'): outputs must be allocated with requires_grad=True "
                    "so Warp can store their adjoints."
                )

    def _eval(*xs):
        if capture:
            wxs = _inputs(xs, requires_grad=True)
            g = _graph(wxs, build=False)
            if g is not None:
                return _replay(g, wxs, xs)[0]
        # No tape, so the touched memory is unknown: conservatively invalidate every cached tape.
        _invalidate(None, everything=True)
        return _as_tuple(fn(*_inputs(xs, requires_grad=False)))

    def _fwd(*xs):
        wxs = _inputs(xs, requires_grad=True)
        if capture:
            g = _graph(wxs, build=True)
            if g is not None:
                return _replay(g, wxs, xs)
        tape = wp.Tape()
        with tape:
            outs = _as_tuple(fn(*wxs))
        _check_outputs(outs)
        res = _Residual(tape, wxs, outs, xs)
        _invalidate(res)
        _LIVE_RESIDUALS.append(weakref.ref(res))
        return outs, res

    def _bwd(res, *cts):
        if res.stale:
            # A later call overwrote memory this tape reads: replay the forward first.
            res = _fwd(*res.xs)[1]
        if res.graph is not None:
            return _replay_bwd(res.graph, cts)
        tape, wxs, outs = res.tape, res.wxs, res.outs
        # Outputs always own a .grad here, so Tape.backward copies the cotangents into it
        # instead of adopting the caller's arrays as .grad (which tape.zero() would then wipe).
        grads = _output_seeds(outs, cts)
        _zero_gradients(tape)
        tape.backward(grads=grads)
        # Clone: recorded adjoint launches keep pointing at these buffers, so a reuse of this
        # residual (retain_graph) writes into them again.
        return tuple(
            wp.clone(x.grad) if x.requires_grad and x.grad is not None else wp.zeros_like(x) for x in wxs
        )

    dfn = DiffFunction(
        _eval,
        fwd=_fwd,
        bwd=_bwd,
        batched=batched,
        framework="warp",
        name=name,
        n_inputs=n_in,
    )

    def _vjp_factory():
        def g_eval(*args):
            xs, cts = split_primals(dfn, args)
            outs, res = _fwd(*xs)
            return _bwd(res, *cts)

        return DiffFunction(
            g_eval,
            framework="warp",
            name=f"{name}_vjp",
            n_outputs=dfn.n_inputs,
            max_order_reason=_FIRST_ORDER_ONLY,
        )

    dfn._vjp_factory = _vjp_factory
    if in_dtypes is None and device is None:
        dfn._warp_native = fn
    return dfn


# =============================================================================
# Consumer: DiffFunction -> Warp-callable
# =============================================================================
def to_warp(fn, *, out_dtypes: Optional[Sequence] = None, device=None) -> Callable:
    """Expose any gradbridge function to Warp code.

    Call the result with Warp arrays. If a ``wp.Tape`` is active and any input
    has ``requires_grad=True``, the call is recorded so ``tape.backward()``
    flows gradients through it. Torch, JAX and Warp sources receive the arrays
    zero-copy; TensorFlow and NumPy sources go through host memory.
    """
    dfn = as_diff_function(fn)
    native = dfn._warp_native if out_dtypes is None and device is None else None

    def wrapper(*wxs):
        if native is not None and all(isinstance(x, wp.array) for x in wxs):
            # A Warp source called from Warp needs no bridge: its kernels record on the caller's tape.
            outs = _as_tuple(native(*wxs))
            return outs[0] if len(outs) == 1 else outs
        # The bridged function is opaque to the caller's tape: its own kernels must not be
        # recorded there, or tape.backward() would count its gradient twice.
        need_grad = any(getattr(x, "requires_grad", False) for x in wxs)
        tape = _active_tape()
        record = tape is not None and need_grad
        with _tape_paused():
            # Recording: keep the source's residuals for the backward instead of recomputing.
            if record:
                outs, res = dfn.fwd(*wxs)
            else:
                outs = dfn.eval(*wxs)
        dev = device or next((x.device for x in wxs if isinstance(x, wp.array)), None)
        w_outs = []
        for i, o in enumerate(outs):
            dt = out_dtypes[i] if out_dtypes is not None and i < len(out_dtypes) else None
            rg = need_grad and _convert.is_float(o)
            w_outs.append(_convert.to_warp(o, dtype=dt, requires_grad=rg, device=dev))

        if record:
            grad_inputs = [x for x in wxs if isinstance(x, wp.array) and x.requires_grad]

            def backward():
                cts = [o.grad if o.grad is not None else wp.zeros_like(o) for o in w_outs]
                with _tape_paused():
                    in_cts = dfn.bwd(res, *cts)
                if len(in_cts) != len(wxs):
                    raise ValueError("expected one VJP result per Warp input")
                pairs = [(x, ct) for x, ct in zip(wxs, in_cts) if isinstance(x, wp.array) and x.requires_grad]
                if pairs and all(_torch_cuda(ct) and x.grad.device.is_cuda for x, ct in pairs):
                    # PyTorch cotangents: accumulate with in-place torch adds on zero-copy views of
                    # x.grad (one stream handshake each way for all of them) instead of a Warp
                    # launch plus a conversion per input.
                    device = pairs[0][1].device
                    _convert._torch_after_warp(device)
                    for x, ct in pairs:
                        view = wp.to_torch(x.grad, requires_grad=False)
                        if ct.shape != view.shape:
                            raise ValueError(f"VJP shape {ct.shape} differs from input shape {view.shape}")
                        view.add_(ct.to(view.dtype))
                    _convert._warp_after_torch(device)
                    return
                for x, ct in pairs:
                    g = _convert.to_warp(ct, dtype=x.grad.dtype, device=x.grad.device)
                    if g.shape != x.grad.shape:
                        raise ValueError(f"VJP shape {g.shape} differs from input shape {x.grad.shape}")
                    if not x.grad.size:
                        continue
                    wp.launch(
                        _accumulate,
                        dim=x.grad.size,
                        inputs=[x.grad.flatten(), g.flatten()],
                        device=x.grad.device,
                    )

            tape.record_func(backward, arrays=grad_inputs + [o for o in w_outs if o.requires_grad])

        return w_outs[0] if len(w_outs) == 1 else tuple(w_outs)

    wrapper.__name__ = dfn.name
    wrapper.__gradbridge__ = lambda: dfn
    return wrapper
