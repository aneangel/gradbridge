"""Lower pure elementwise programs into the consumer before compilation."""

from __future__ import annotations

import operator

import numpy as np
import torch

import jax
import jax.numpy as jnp
from jax.extend import core

from ._core import _as_tuple


def _signature(examples):
    if (
        not isinstance(examples, (tuple, list))
        or not examples
        or not all(isinstance(x, torch.Tensor) for x in examples)
    ):
        raise ValueError("native=True requires example_inputs as a nonempty tuple of PyTorch tensors")
    dtype = examples[0].dtype
    if dtype not in (torch.float32, torch.float64) or any(x.dtype != dtype for x in examples):
        raise TypeError("native lowering requires a single float32 or float64 dtype")
    if dtype == torch.float64 and not jax.config.jax_enable_x64:
        raise ValueError("native float64 lowering requires jax_enable_x64")
    return (
        tuple(tuple(x.shape) for x in examples),
        dtype,
        np.dtype("float64" if dtype == torch.float64 else "float32"),
    )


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
    shapes, dtype, jtype = _signature(examples)
    aten = torch.ops.aten
    ops = {
        aten.add.Tensor: operator.add,
        aten.sub.Tensor: operator.sub,
        aten.mul.Tensor: operator.mul,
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
        op = ops.get(node.target)
        args = node.args
        if node.target == aten.pow.Tensor_Scalar and args[1] == 2:
            op, args = jnp.square, args[:1]
        if (
            node.op != "call_function"
            or op is None
            or node.kwargs
            or not all(isinstance(a, (torch.fx.Node, int, float)) for a in args)
            or node.meta["val"].dtype != dtype
        ):
            raise ValueError(f"unsupported PyTorch operation for native lowering: {node.target}")
        instructions.append((node, op, args))

    def run(*xs):
        if tuple(x.shape for x in xs) != shapes or any(x.dtype != jtype for x in xs):
            raise ValueError("native input shape or dtype differs from example_inputs")
        env = dict(zip(inputs, xs))
        for node, op, args in instructions:
            env[node] = op(*(env[a] if isinstance(a, torch.fx.Node) else a for a in args))
        values = tuple(env[o] for o in outputs)
        return values[0] if len(values) == 1 else values

    return run


def jax_to_torch(dfn, examples):
    """Build a PyTorch FX graph from JAX primitives without retaining the example buffers."""
    if dfn._jax_native is None:
        raise ValueError("native=True requires a JAX source")
    shapes, dtype, jtype = _signature(examples)
    specs = [jax.ShapeDtypeStruct(shape, jtype) for shape in shapes]
    closed, out = jax.make_jaxpr(dfn._jax_native, return_shape=True)(*specs)
    program = closed.jaxpr
    if (
        closed.consts
        or program.effects
        or not out
        or not all(isinstance(o, jax.ShapeDtypeStruct) for o in out)
    ):
        raise ValueError(
            "native lowering requires a pure function with explicit inputs and flat tensor outputs"
        )
    lax = jax.lax
    ops = {
        lax.add_p: operator.add,
        lax.sub_p: operator.sub,
        lax.mul_p: operator.mul,
        lax.neg_p: operator.neg,
        lax.sin_p: torch.sin,
        lax.cos_p: torch.cos,
    }
    if hasattr(lax, "square_p"):
        ops[lax.square_p] = torch.square
    graph = torch.fx.Graph()
    env = {var: graph.placeholder(f"x{i}") for i, var in enumerate(program.invars)}
    for eq in program.eqns:
        op = ops.get(eq.primitive)
        if eq.primitive is lax.integer_pow_p and eq.params == {"y": 2}:
            op = torch.square
        elif any(value is not None for value in eq.params.values()):
            op = None
        if op is None or len(eq.outvars) != 1 or eq.outvars[0].aval.dtype != jtype:
            raise ValueError(f"unsupported JAX operation for native lowering: {eq.primitive}")
        args = []
        for var in eq.invars:
            if isinstance(var, core.Literal):
                if var.aval.shape or var.aval.dtype != jtype:
                    raise ValueError("native lowering supports only same-dtype scalar literals")
                args.append(float(var.val))
            else:
                args.append(env[var])
        env[eq.outvars[0]] = graph.call_function(op, tuple(args))
    if any(isinstance(v, core.Literal) for v in program.outvars):
        raise ValueError("native lowering requires tensor outputs")
    outputs = tuple(env[v] for v in program.outvars)
    graph.output(outputs[0] if len(outputs) == 1 else outputs)
    module = torch.fx.GraphModule({}, graph)

    def run(*xs):
        if tuple(tuple(x.shape) for x in xs) != shapes or any(x.dtype != dtype for x in xs):
            raise ValueError("native input shape or dtype differs from example_inputs")
        return module(*xs)

    return run
