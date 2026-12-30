"""Lower pure tensor programs into the consumer before compilation."""

from __future__ import annotations

import operator
from functools import partial

import numpy as np
import torch

import jax
import jax.numpy as jnp
from jax.extend import core

from ._core import _as_tuple


_JAX_DTYPE = {
    torch.float16: np.dtype(jnp.float16),
    torch.bfloat16: np.dtype(jnp.bfloat16),
    torch.float32: np.dtype(jnp.float32),
    torch.float64: np.dtype(jnp.float64),
}
_TORCH_DTYPE = {v: k for k, v in _JAX_DTYPE.items()}


def _jax_dtype(dtype):
    if dtype not in _JAX_DTYPE:
        raise TypeError("native lowering requires floating-point tensors")
    if dtype == torch.float64 and not jax.config.jax_enable_x64:
        raise ValueError("native float64 lowering requires jax_enable_x64")
    return _JAX_DTYPE[dtype]


def _signature(examples):
    if (
        not isinstance(examples, (tuple, list))
        or not examples
        or not all(isinstance(x, torch.Tensor) for x in examples)
    ):
        raise ValueError("native=True requires example_inputs as a nonempty tuple of PyTorch tensors")
    return (
        tuple(tuple(x.shape) for x in examples),
        tuple(x.dtype for x in examples),
        tuple(_jax_dtype(x.dtype) for x in examples),
    )


def _solve_inputs(a, b):
    return (
        a.ndim >= 2
        and a.shape[-1] == a.shape[-2]
        and ((a.ndim == 2 and b.shape == a.shape[-1:]) or (a.ndim == b.ndim and a.shape[:-1] == b.shape[:-1]))
    )


def _torch_instruction(node, ops):
    aten = torch.ops.aten
    target, args, kw = node.target, node.args, node.kwargs
    error = ValueError(f"unsupported PyTorch operation for native lowering: {target}")
    if node.op != "call_function":
        raise error
    if target == getattr(getattr(aten, "_assert_tensor_metadata", None), "default", None):
        # Export inserts a metadata check before dtype conversions.
        src = args[0].meta["val"]
        if len(args) != 1 or any(
            k not in ("dtype", "device", "layout") or getattr(src, k) != v for k, v in kw.items()
        ):
            raise error
        return None
    if not isinstance(node.meta.get("val"), torch.Tensor):
        raise error
    dtype = _jax_dtype(node.meta["val"].dtype)
    if target == aten.linalg_solve.default:
        if dtype not in (np.float32, np.float64) or not _solve_inputs(*(a.meta["val"] for a in args)):
            raise error
    if target in (aten.sum.default, aten.sum.dim_IntList, aten.mean.default, aten.mean.dim):
        if set(kw) - {"dtype"}:
            raise error
        axis = tuple(args[1]) if len(args) > 1 and args[1] and args[0].meta["val"].ndim else None
        keep = args[2] if len(args) > 2 else False
        reduce = jnp.sum if target in (aten.sum.default, aten.sum.dim_IntList) else jnp.mean
        return partial(reduce, axis=axis, keepdims=keep, dtype=dtype), args[:1]
    if target == aten.to.dtype and len(args) == 2 and not kw:
        return partial(jnp.asarray, dtype=dtype), args[:1]
    if kw:
        raise error
    if target == aten.transpose.int:
        return partial(jnp.swapaxes, axis1=args[1], axis2=args[2]), args[:1]
    if target in (aten.mT.default, aten.t.default):
        return (jnp.transpose if target == aten.t.default else jnp.matrix_transpose), args
    if target == aten.pow.Tensor_Scalar and args[1] == 2:
        return jnp.square, args[:1]
    op = ops.get(target)
    if op is None or not all(isinstance(a, (torch.fx.Node, int, float)) for a in args):
        raise error
    if any(_jax_dtype(a.meta["val"].dtype) != dtype for a in args if isinstance(a, torch.fx.Node)):
        raise ValueError("native lowering requires explicit dtype conversions")
    return op, args


class _Source(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, *xs):
        return _as_tuple(self.fn(*xs))


def torch_to_jax(dfn, examples):
    """Export ATen operations once, then trace only JAX expressions inside the consumer."""
    if dfn._torch_native is None:
        raise ValueError("native=True requires a PyTorch source without a device override")
    shapes, _, jtypes = _signature(examples)
    aten = torch.ops.aten
    ops = {
        aten.add.Tensor: operator.add,
        aten.sub.Tensor: operator.sub,
        aten.mul.Tensor: operator.mul,
        aten.div.Tensor: operator.truediv,
        aten.matmul.default: jnp.matmul,
        aten.mm.default: jnp.matmul,
        aten.mv.default: jnp.matmul,
        aten.bmm.default: jnp.matmul,
        aten.linalg_solve.default: jnp.linalg.solve,
        aten.neg.default: operator.neg,
        aten.sin.default: jnp.sin,
        aten.cos.default: jnp.cos,
        aten.square.default: jnp.square,
    }
    # Trace with gradients enabled so custom autograd bodies cannot silently become ordinary arithmetic.
    with torch.inference_mode(False), torch.enable_grad():
        args = tuple(torch.empty_like(x, requires_grad=True) for x in examples)
        program = torch.export.export(_Source(dfn._torch_native), args, strict=True)
    out_spec = program.call_spec.out_spec
    if out_spec.num_nodes != 1 + out_spec.num_leaves:
        raise ValueError("native lowering requires flat tensor outputs")
    graph = program.graph
    inputs = [n for n in graph.nodes if n.op == "placeholder"]
    if len(inputs) != len(shapes) or any(
        spec.kind.name != "USER_INPUT" for spec in program.graph_signature.input_specs
    ):
        raise ValueError("native lowering requires all tensor parameters as explicit inputs")
    if any(spec.kind.name != "USER_OUTPUT" for spec in program.graph_signature.output_specs):
        raise ValueError("native lowering requires a pure function")
    instructions = []
    for node in graph.nodes:
        if node.op == "placeholder":
            continue
        if node.op == "output":
            outputs = node.args[0]
            if not outputs or not all(isinstance(o, torch.fx.Node) for o in outputs):
                raise ValueError("native lowering requires tensor outputs")
            break
        instruction = _torch_instruction(node, ops)
        if instruction is not None:
            instructions.append((node, *instruction))

    def run(*xs):
        if tuple(x.shape for x in xs) != shapes or tuple(x.dtype for x in xs) != jtypes:
            raise ValueError("native input shape or dtype differs from example_inputs")
        env = dict(zip(inputs, xs))
        for node, op, args in instructions:
            env[node] = op(*(env[a] if isinstance(a, torch.fx.Node) else a for a in args))
        values = tuple(env[o] for o in outputs)
        return values[0] if len(values) == 1 else values

    return run


def _is_solve(eq):
    # A jit name alone cannot distinguish linalg.solve from a user's function called solve.
    if eq.params.get("name") != "solve" or len(eq.invars) != 2:
        return False
    specs = [jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype) for v in eq.invars]
    if (
        not _solve_inputs(*specs)
        or specs[0].dtype != specs[1].dtype
        or specs[0].dtype not in (np.float32, np.float64)
    ):
        return False
    ref = jax.make_jaxpr(jnp.linalg.solve)(*specs).jaxpr.eqns
    return len(ref) == 1 and eq.primitive is ref[0].primitive and eq.params == ref[0].params


def _is_matmul(eq):
    a, b = (v.aval for v in eq.invars)
    p = eq.params
    contract, batch = p["dimension_numbers"]
    n = max(0, min(a.ndim, b.ndim) - 2)
    return (
        a.dtype == b.dtype == eq.outvars[0].aval.dtype
        and contract == ((a.ndim - 1,), (max(0, b.ndim - 2),))
        and batch == (tuple(range(n)),) * 2
        and (a.ndim == b.ndim or min(a.ndim, b.ndim) == 1 or b.ndim == 2)
        and p.get("out_sharding") is None
        and p.get("precision") in (None, (jax.lax.Precision.HIGHEST,) * 2)
    )


def _jax_op(graph, eq, args, ops):
    lax = jax.lax
    prim, params = eq.primitive, eq.params
    error = ValueError(f"unsupported JAX operation for native lowering: {prim}")
    if len(eq.outvars) != 1 or eq.outvars[0].aval.dtype not in _TORCH_DTYPE:
        raise error
    dtype = _TORCH_DTYPE[eq.outvars[0].aval.dtype]
    if not any(isinstance(a, torch.fx.Node) for a in args):
        raise error
    if prim is lax.convert_element_type_p and not params.get("weak_type") and params.get("sharding") is None:
        return graph.call_method("to", args, {"dtype": dtype})
    if prim is lax.reduce_sum_p and params.get("out_sharding") is None:
        axes = tuple(params["axes"])
        return graph.call_function(torch.sum, args, {"dim": axes, "dtype": dtype}) if axes else args[0]
    if prim is lax.broadcast_in_dim_p and params.get("sharding") is None:
        dims = params["broadcast_dimensions"]
        shape = tuple(map(int, params["shape"]))
        src = eq.invars[0].aval.shape
        view = [1] * len(shape)
        for i, d in enumerate(dims):
            view[d] = src[i]
        x = graph.call_function(torch.reshape, (args[0], tuple(view)))
        return graph.call_function(torch.broadcast_to, (x, shape))
    if prim is lax.transpose_p:
        return graph.call_function(torch.permute, (args[0], tuple(params["permutation"])))
    if prim is lax.dot_general_p and _is_matmul(eq):
        return graph.call_function(torch.matmul, args)
    if _is_solve(eq):
        return graph.call_function(torch.linalg.solve, args)
    if prim is lax.integer_pow_p and params == {"y": 2}:
        return graph.call_function(torch.square, args)
    if prim not in ops or any(value is not None for value in params.values()):
        raise error
    return graph.call_function(ops[prim], args)


def _emit(graph, closed, inputs, ops, *, in_scan=False):
    program = closed.jaxpr
    if closed.consts or program.effects:
        raise ValueError("native lowering requires a pure function with explicit inputs")
    env = dict(zip(program.invars, inputs, strict=True))
    for eq in program.eqns:
        args = []
        for var in eq.invars:
            if isinstance(var, core.Literal):
                if var.aval.shape or var.aval.dtype not in _TORCH_DTYPE:
                    raise ValueError("native lowering supports only floating-point scalar literals")
                args.append(float(var.val))
            else:
                args.append(env[var])
        if eq.primitive is jax.lax.scan_p:
            # Only carry and invariant inputs, no time-indexed inputs or stacked outputs.
            p = eq.params
            if "ft_in" in p:
                nconst, ncarry, nseq = map(len, p["ft_in"].unpack())
            else:
                nconst, ncarry = p["num_consts"], p["num_carry"]
                nseq = len(args) - nconst - ncarry
            if in_scan or nseq or len(eq.outvars) != ncarry or p["length"] > 128:
                raise ValueError(
                    "native scan requires non-nested carry-only iterations and at most 128 steps"
                )
            carry = args[nconst:]
            for _ in range(p["length"]):
                carry = _emit(graph, p["jaxpr"], [*args[:nconst], *carry], ops, in_scan=True)
            env.update(zip(eq.outvars, carry, strict=True))
        else:
            value = _jax_op(graph, eq, tuple(args), ops)
            env[eq.outvars[0]] = value
    if any(isinstance(v, core.Literal) for v in program.outvars):
        raise ValueError("native lowering requires tensor outputs")
    return tuple(env[v] for v in program.outvars)


def jax_to_torch(dfn, examples):
    """Build a PyTorch FX graph from JAX primitives without retaining the example buffers."""
    if dfn._jax_native is None:
        raise ValueError("native=True requires a JAX source")
    shapes, dtypes, jtypes = _signature(examples)
    specs = [jax.ShapeDtypeStruct(shape, jtype) for shape, jtype in zip(shapes, jtypes)]
    closed, out = jax.make_jaxpr(dfn._jax_native, return_shape=True)(*specs)
    if not out or not all(isinstance(o, jax.ShapeDtypeStruct) for o in out):
        raise ValueError("native lowering requires flat tensor outputs")
    lax = jax.lax
    ops = {
        lax.add_p: operator.add,
        lax.sub_p: operator.sub,
        lax.mul_p: operator.mul,
        lax.div_p: operator.truediv,
        lax.neg_p: operator.neg,
        lax.sin_p: torch.sin,
        lax.cos_p: torch.cos,
    }
    if hasattr(lax, "square_p"):
        ops[lax.square_p] = torch.square
    graph = torch.fx.Graph()
    inputs = [graph.placeholder(f"x{i}") for i in range(len(shapes))]
    outputs = _emit(graph, closed, inputs, ops)
    graph.output(outputs[0] if len(outputs) == 1 else outputs)
    module = torch.fx.GraphModule({}, graph)

    def run(*xs):
        if tuple(tuple(x.shape) for x in xs) != shapes or tuple(x.dtype for x in xs) != dtypes:
            raise ValueError("native input shape or dtype differs from example_inputs")
        return module(*xs)

    return run
