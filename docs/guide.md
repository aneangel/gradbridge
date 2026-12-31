# User guide

## Sources and consumers

A **source** turns a framework function into a gradbridge function; a **consumer** exposes a
gradbridge function to a framework.

| Sources | Consumers |
|---|---|
| `from_torch`, `from_jax`, `from_tf`, `from_warp`, `from_numpy` | `to_torch`, `to_jax`, `to_tf`, `to_warp`, `to_numpy` |

```python
import gradbridge as gb

f = gb.from_tf(tf_fn)            # any source
g = gb.to_jax(f)                 # any consumer
jax.jit(jax.grad(lambda x: g(x).sum()))(x)

g = gb.convert(tf_fn, src="tf", dst="jax")   # the same, in one step
```

A function called from its own framework (PyTorch from PyTorch, JAX from JAX, ...) is composed
natively when the source retains its native callable. Explicit source placement options, such
as `from_torch(..., device=...)`, can select the bridge instead.

## What works

| Consumer | First-order | Compiled | Batched | Second-order | Forward mode |
|---|---|---|---|---|---|
| **PyTorch** | `.backward()`, `torch.autograd.grad` | `torch.compile(fullgraph=True)`, including first-order JVPs / `jacfwd` | `torch.func.vmap`, `vmap(grad(...))` | eager double backward (`create_graph=True`) | `torch.func.jvp`, `jacfwd`, `torch.autograd.forward_ad` |
| **JAX** | `jax.grad`, `jax.vjp`, `jacrev` | `jax.jit` | `jax.vmap` | `grad(grad(...))`, also under `jit` | `to_jax(f, mode="jvp")`: `jax.jvp`, `jacfwd` |
| **TensorFlow** | `GradientTape` | `tf.function` (static callback shapes); XLA for exportable JAX sources with `native=True` | `tf.map_fn` | nested tapes | explicit `to_tf(f.jvp_function)` |
| **NumPy** | `.vjp()`, `.grad()` | — | — | via `vjp_function` | `.jvp()` |
| **Warp** | `wp.Tape` + `tape.backward()` | — | — | — | explicit `to_warp(f.jvp_function)` |

How far derivatives go depends on the **source**:

| Source | Max order | How |
|---|---|---|
| PyTorch | any | `torch.autograd.grad(create_graph=True)` |
| JAX | any | `jax.vjp` of `jax.vjp` |
| TensorFlow | any | nested `GradientTape` |
| NumPy | 1 exact (your `vjp=`), higher by finite differences | or pass a `DiffFunction` as `vjp=` |
| Warp | 1 | Warp's tape is first-order; order 2 raises `gb.MaxOrderError` |

These capabilities also depend on the operations and derivative rules inside the source.
Compiled higher-order PyTorch differentiation is unsupported. Native JAX→TensorFlow graph
lowering is tested with first and second derivatives on CPU/GPU; it requires compatible
serialization versions. See [limitations](limitations.md) for the remaining restrictions.

### Forward-mode sensitivities from PyTorch

`to_torch` uses the source's JVP rule automatically. For example, evaluate the input
sensitivities of a TensorFlow-backed Keras model from PyTorch:

```python
import gradbridge as gb
import gradbridge.torch         # load PyTorch before TensorFlow
import torch
import keras

model = keras.Sequential([keras.Input(shape=(2,)), keras.layers.Dense(8, activation="tanh")])
predict = gb.to_torch(gb.from_tf(lambda x: model(x, training=False)))
x = torch.tensor([[0.3, 0.7]])
direction = torch.tensor([[0.2, -0.1]])
value, sensitivity = torch.func.jvp(predict, (x,), (direction,))
jacobian = torch.func.jacfwd(predict)(x)
```

These transforms also compose with `vmap` and with reverse mode when the source can
differentiate its derivative rules. A missing source JVP raises `MaxOrderError` (Warp has
no JVP); NumPy defaults to a directional finite difference unless you provide `jvp=`.
First-order JVPs and `jacfwd` also work when the complete transform is compiled, for example
`torch.compile(torch.func.jacfwd(predict))`. Both `aot_eager` and Inductor are tested. Compile
the transform together with the function, rather than applying an eager JVP to an already
compiled function. Nested compiled JVPs and compiled double backward
remain unsupported; eager higher orders still work. TensorFlow and Warp callers can evaluate
the JVP rule directly with `to_tf(f.jvp_function)` / `to_warp(f.jvp_function)` and arguments
`(*primals, *tangents)`; this does not use automatic `ForwardAccumulator` integration.
Downstream libraries can impose their own restrictions: the Diffrax integration uses
`DirectAdjoint` so the same solve supports both JVPs and reverse gradients.

### Selecting forward mode in JAX

For a foreign source, `to_jax(f)` defaults to a reverse-mode `custom_vjp` wrapper. Select
`mode="jvp"` for `jax.jvp` and `jax.jacfwd`:

```python
import gradbridge as gb
import jax
import jax.numpy as jnp
import torch

source = gb.from_torch(lambda x: torch.sin(x) ** 2)
forward = gb.to_jax(source, mode="jvp")
x = jnp.array([0.2, 0.5], dtype=jnp.float32)
value, tangent = jax.jit(lambda x, v: jax.jvp(forward, (x,), (v,)))(x, jnp.ones_like(x))
```

The forward wrapper does not enable reverse differentiation through an opaque callback;
use a separate default `to_jax(source)` wrapper for `jax.grad` and `jax.vjp`. Both modes
support `jit` and `vmap`, subject to the source rules and batching restrictions.

## Inference and residual caching

In eager PyTorch, calls under `no_grad()` / `inference_mode()`, or without any tensor
requiring gradients, evaluate directly without recording a source graph or tape for backward.
This does not disable forward-mode AD under `no_grad()`. See the
[downstream validation](downstream.md) for reproducible tests and inference timings.

When reverse gradients are needed, eager `to_torch` caches the built-in sources' residuals
by default. `cache_residuals=False` trades that saved state for forward recomputation in
backward. This option applies to the eager bridge; the `torch.compile` and `torch.func`
callback paths use derivative rules that rebuild the source forward state.

## Compile tensor arithmetic in the consumer

When a repeatedly evaluated function consists of static, pure tensor arithmetic,
pass `native=True` and `example_inputs` to the consumer. Gradbridge translates
the source once. The receiving compiler can then optimize the forward and
backward together with the rest of your program. The default adapters remain
available for more general programs.

```python
import torch
import jax
import jax.numpy as jnp
import gradbridge as gb

examples = (torch.ones(1024), torch.zeros(1024))
source = gb.from_torch(lambda x, y: torch.sin(x) * y)
f = gb.to_jax(source, native=True, example_inputs=examples)
run = jax.jit(jax.value_and_grad(lambda x, y: f(x, y).sum(), argnums=(0, 1)))
value, grads = run(jnp.ones(1024, dtype=jnp.float32), jnp.zeros(1024, dtype=jnp.float32))

source = gb.from_jax(lambda x, y: jnp.sin(x) * y)
f_torch = gb.to_torch(source, native=True, example_inputs=examples)
compiled = torch.compile(f_torch, fullgraph=True, dynamic=False)
x, y = (t.clone().requires_grad_() for t in examples)
dx, dy = torch.autograd.grad(compiled(x, y).sum(), (x, y))
```

Both directions take **PyTorch tensors** as examples. Each input must keep
its own example shape and dtype. FP16, BF16, FP32 and FP64 are supported.
Enable `jax_enable_x64` for FP64. Rebuild the adapter for a different
signature. The output must be a tensor or a flat tuple of tensors.

The supported subset includes addition, subtraction, multiplication,
division, negation, sine, cosine, squares, explicit floating-point casts,
sum and mean reductions, transposes, common matrix and batched matrix
products, and dense left solves. Use nonsingular FP32 or FP64 systems
with matched batch dimensions and matrix right-hand sides, or an unbatched
system with a vector right-hand side. Check conditioning before casting
coefficients. Singular systems can give different errors across frameworks.

For example, these two sources describe the same implicit spring update
with a fixed number of iterations. Pass the negative scaled stiffness as
`a` and the free-motion prediction as `b`.

```python
def torch_springs(a, b):
    a = a.to(b.dtype)
    x = b
    for _ in range(12):
        x = b + a @ x
    return x

def jax_springs(a, b):
    a = a.astype(b.dtype)
    return jax.lax.scan(lambda x, _: (b + a @ x, None), b, None, length=12)[0]

examples = (torch.eye(3) * -0.1, torch.ones(3, 1))
spring_jax = jax.jit(gb.to_jax(gb.from_torch(torch_springs), native=True, example_inputs=examples))
spring_torch = torch.compile(
    gb.to_torch(gb.from_jax(jax_springs), native=True, example_inputs=examples),
    fullgraph=True, dynamic=False,
)
```

Python loops with static trip counts are traced. JAX-to-PyTorch also
unrolls a single level of carry-only `lax.scan` up to 128 steps without
stacked inputs or outputs. Large graphs can increase compile time.
Gradients follow the actual iterations. Check convergence of both values
and derivatives when approximating an implicit solution.

For mixed precision, cast stored coefficients to FP32 before computation.
An FP16 or BF16 input receives a gradient in its own dtype. Keep trainable
inputs in FP32 or FP64 when that rounding would matter. For precision-sensitive
matrix products use `torch.set_float32_matmul_precision("highest")` and
`jax.config.update("jax_default_matmul_precision", "highest")`.

Support depends on
the exact operations in the exported graph. PyTorch sources use strict
`torch.export` with gradients enabled. JAX sources use `jax.make_jaxpr` and
become PyTorch FX graphs. Unsupported operations raise during translation.
No framework callback is inserted automatically.

Only use this for ordinary differentiable expressions with all changing
parameters passed explicitly. The consumer computes derivatives of the
translated arithmetic. For custom derivatives, mutation,
data-dependent branches, stateful modules, device overrides, or changes in
Python state, use the regular bridge. Check representative values and
gradients before switching. Compiler fusion and floating-point operation
ordering can affect other functions. Include tracing and compilation costs
when measuring a short run.

## Fused CUDA solution and pullback

Use `gb.solver_vjp(problem, framework)` when you already have the output
cotangent W and want a solution and its two first-order input gradients.
The callable returns `(X, dA, dB)` for the scalar inner product of W and X.
It is an explicit VJP. PyTorch returns detached results and JAX has no
additional differentiation rule. Use the ordinary adapters when the loss
must first inspect X, or when you need higher-order derivatives.

```python
import torch
import jax
import gradbridge as gb

torch_solve = torch.compile(gb.solver_vjp("solve", "torch"), fullgraph=True, dynamic=False)
a = torch.eye(16, device="cuda").repeat(256, 1, 1)
b = torch.randn(256, 16, 2, device="cuda")
w = torch.randn_like(b)
x, da, db = torch_solve(a, b, w)

jax_solve = jax.jit(gb.solver_vjp("solve", "jax"))
x_j, da_j, db_j = jax_solve(*(jax.dlpack.from_dlpack(t) for t in (a, b, w)))
```

| Problem | Equation | Domain |
|---|---|---|
| `solve` | AX = B | A strictly row diagonally dominant |
| `springs` | (I − A)X = B | I − A strictly row diagonally dominant |
| `pendulum` | X + A sin(X) = B | Elementwise, absolute A ≤ 0.5 |

For the two linear problems, A has shape (batch, 16, 16) and B and W have
shape (batch, 16, 2). One CUDA block factors the matrix once without
pivoting and uses the factors for both X and the transposed solve for dB.
No factors persist across calls. For the pendulum all shapes match.
Each thread performs Newton updates, checks the residual and evaluates
the implicit derivative. These are derivatives of the converged equations.
Keep fixed-step differentiation when the iteration count is part of the model.

Use finite, well-conditioned inputs. Failed diagonal dominance, out-of-range
coefficients and failed Newton checks yield NaNs for the affected system or
element. Check finiteness and conditioning separately. The batch or element
count must be between 1 and 8,388,607. B and W must share FP32 or FP64.
A can match them or use FP16 or BF16, in which case dA is rounded to the same
storage precision. Enable JAX x64 for double precision.

The first factory call builds a cached shared library. Use Linux with
a CUDA toolkit including `nvcc` on PATH, a compatible C++ compiler and
CUDA builds of the desired framework. The PyTorch binding uses C++20.
Set `NVCC` to override the CUDA compiler and `CUDA_HOME` for PyTorch headers.
The two bindings share the CUDA implementation. Each operates on arrays
already in its own framework. No framework transfer is included in the solve.

### Keep a dense trajectory on the GPU

Use `gb.resident_dense("torch")` or `gb.resident_dense("jax")` for a
batch of independent, fixed real systems of order 32, 64 or 128. This
interface computes the final state and its first-order pullback for a
given terminal cotangent W. At step t it solves A X[t] = S[t], then
sets S[t+1] = X[t] + increments[t]. The initial state is B. Increments
can vary at every step and are independent inputs.

```python
import torch
import gradbridge as gb

prepare, rollout = gb.resident_dense("torch")
a = torch.eye(64, device="cuda", dtype=torch.float64).repeat(128, 1, 1)
b = torch.randn(128, 64, 2, device="cuda", dtype=a.dtype)
inc = 0.002 * torch.randn(128, 64, 64, 2, device="cuda", dtype=a.dtype)
w = torch.randn_like(b)
snapshot = prepare(a)
final, da, db, dinc = rollout(snapshot, b, inc, w)
```

Inputs can be FP32 or FP64. The GPU computes in FP64 and returns FP64
arrays, so no host decision is needed to allocate the results. Create
the factory once before compilation or capture. With JAX, enable
`jax_enable_x64` before constructing inputs. Compile preparation and
execution together if A changes between trajectories.

```python
import jax
import gradbridge as gb

jax.config.update("jax_enable_x64", True)
prepare, rollout = gb.resident_dense("jax")

@jax.jit
def complete(a, b, inc, w):
    snapshot = prepare(a)
    return snapshot.status, rollout(snapshot, b, inc, w)
```

| Array | Shape |
|---|---|
| A and dA | (batch, n, n) |
| B, W, final and dB | (batch, n, 2) |
| Increments and dIncrements | (batch, steps, n, 2) |
| Snapshot status and bound | (batch,) |

Preparation checks each matrix independently on the current CUDA stream.
Status 1 selects symmetric elimination for positive, strictly diagonally
dominant matrices with a condition bound at most 32. Status 0 uses
pivoted LU, including nonsymmetric and poorly conditioned systems.
A warp selects each pivot, choosing the lowest row index on ties. The
snapshot stores the final row permutation so subsequent steps can use
it directly. Treat the factor data as opaque and rebuild snapshots after
upgrading Gradbridge.
Status −1 signals a nonfinite factor or a pivot whose magnitude is at
most FP64 epsilon times the original column maximum. This conservative
test can reject a nearly singular but invertible system. That system produces NaNs. The bound is −1 when the structural
test fails. Status 0 does not certify numerical accuracy. Near-singular
systems may still amplify input error. Check the device status when
consuming the results or mask failed systems on the GPU.

For per-system checks, enable diagnostics before preparing the matrix.
The checked snapshot retains the original coefficients on the device.
This costs one additional matrix on Torch and two history products per
rollout. Both frameworks return the diagnostics as device arrays.

```python
prepare, rollout = gb.resident_dense("torch", diagnostics=True)
outputs, info = rollout(prepare(a), b, inc, w)
ok = (info.status >= 0) & info.finite & ~info.underflow
ok = ok & (info.primal <= 2e-12) & (info.adjoint <= 2e-12)
masked = torch.where(ok[:, None, None], outputs[0], float("nan"))
```

The two residuals are the largest infinity-norm solve residual divided
by the corresponding RHS infinity norm across steps and columns. A zero
RHS uses absolute error. The primal check reconstructs the RHS from the
rounded history, so severe cancellation can raise a warning even when
compensation recovers a more accurate state. Choose tolerances for your
problem. Small residuals alone cannot guarantee small forward errors.
The finite flag covers all four outputs and both residuals. Underflow
flags a nonzero RHS whose entire solution column falls below the FP64
normal range. Individual components and gradient products can still
underflow. Even a perfectly conditioned matrix can cause growth beyond
FP64 range. Rescale your variables or shorten the horizon in that case.

The fast diagonal path carries addition roundoff across steps. Matrix
gradients use compensated summation. With at least 128 steps and at most
32 systems, four warps split each output tile across time and combine
the high and low parts in a fixed order. The kernel retries an overflowing
tile element in chronological order. Both paths rescale opposing products when
they overflow before cancellation. Finite precision still limits the
accuracy of arbitrarily ill-conditioned sums.

The two recurrences can run together because A is fixed and W is given.
Each step advances the state from the start and solves Aᵀ V = G from
the end. The matrix gradient is the sum of −V[t] X[t]ᵀ over matching
times. A separate kernel reduces the histories without storing a full
matrix gradient per step. Storage grows as O(batch × (n² + steps × n)).
The pullback is explicit. For a loss whose W depends on the final state,
first compute that state, form W on device and call the pullback with
the same snapshot. This recurrence does not cover state-dependent loads
or changes to A within a trajectory.

Reuse the snapshot across calls as long as A is unchanged. Keep tensors
on the device between calls. Reading status as a Python scalar, printing
CUDA values or converting to NumPy introduces a synchronization point.
For repeated PyTorch work at fixed shapes, warm up on a side stream and
capture the whole calculation in a CUDA graph. Keep graph inputs and
prepared factors alive, copy new device data into the same buffers, and
consume outputs before the next replay overwrites them. See
[the benchmark](../benchmarks/bench_resident.py) for both graph replay
and JAX compilation. The eager `plan_dense` API below still synchronizes
for host-visible strategy metadata and data-dependent output dtype.

### Choose precision and a dense solver

Use `gb.plan_dense` for a fixed real batch of shape (batch, n, n). The
planner inspects A once, outside compilation. Pass the snapshot explicitly
to the compiled function. Rebuild it whenever A changes.

```python
import torch
import gradbridge as gb

torch.set_float32_matmul_precision("highest")
a = torch.eye(64, device="cuda").repeat(128, 1, 1)
plan = gb.plan_dense(a, "torch", horizon=256)
step = torch.compile(plan.apply, fullgraph=True, dynamic=False)
b = torch.randn(128, 64, 2, device="cuda", dtype=plan.dtype)
w = torch.randn_like(b)
x, da, db = step(plan.factors, b, w)
print(plan.strategy, plan.condition_bound, plan.dtype)
```

For JAX, enable `jax_enable_x64` before creating arrays, use
`gb.plan_dense(a, "jax")` and compile with `jax.jit(plan.apply)`.
B and W must share shape (batch, n, 2) and use FP32 or the plan dtype.
All three results use the plan dtype. The call computes the explicit
first-order pullback for W. It returns the full matrix gradient even at
a symmetric A. If A is parameterized by shared entries, apply that
parameterization's pullback separately.

The default `horizon=1` models a local derivative. For a terminal loss,
pass the intended number of solves and use the selected dtype throughout
the trajectory, including loads and gradient accumulation. Use a lower
`max_condition` for stricter promotion. The default is 32. The planner
uses FP64 when the estimated condition number times the horizon exceeds
that limit, when A is already FP64, or for orders above 128. JAX raises
if FP64 is required but disabled. This heuristic cannot guarantee a
particular error, especially near cancellation or unstable trajectories.

The fast inspection path checks exact symmetry and positive diagonal
dominance on the GPU, then transfers a scalar Gershgorin bound. Otherwise
planning copies coefficients to the host for FP64 inspection with
eigenvalues or singular values. Decisions apply to the entire batch.
Pass the original coefficients before rounding. FP16 and BF16 storage
can destroy positive definiteness, and promotion only solves the
problem represented by the supplied coefficients.

For exact symmetry, both RHS groups can share a solve when W is known
up front. General matrices need a transpose solve for the adjoint. The
gradient is always computed as −V Xᵀ, where V solves Aᵀ V = W.

The automatic choices were measured on one RTX 5090. For orders 32, 64
and 128, the CUDA planner can inspect the matrix while computing the
inverse with symmetric elimination in FP64. This path requires exact
symmetry, positive strict diagonal dominance, a condition bound of at
most 32 and FP64 support. The plan reports `strategy == "sweep"` when
every matrix qualifies. For PyTorch a single kernel multiplies by the
inverse and forms the matrix gradient. In JAX, XLA compiles the batched
multiply and explicit rank-two update. Both use FP64 for the multiply,
then round the solutions to the plan dtype before forming dA.

If any matrix fails inspection, the planner discards the trial inverse.
It can still use a native FP64 inverse for a well-conditioned positive
definite batch of orders 32–128 in JAX or 33–128 in Torch after the full
condition check. Other paths include small fused Cholesky, pivoted LU,
and native library calls. For general matrices with known structure,
choosing a solver explicitly can save the inspection cost.

Use `strategy="native"` to avoid custom solver compilation or
`strategy="fused"` to request the original CUDA solve for orders up to 128.
Setup synchronizes with the device. Measure it when
the matrix changes frequently.

### Reuse fixed systems across simulation steps

For a fixed coefficient matrix, call `prepare` once and pass its returned
snapshot explicitly to every compiled step. The pullback uses the original
coefficient coordinates, including the original row order after pivoting.
There is no global cache keyed by tensor address. Edits to A do not update
an existing snapshot. Treat the factors as read-only and **prepare again
whenever A changes**, including changes to time step or model parameters
that affect A. If the matrix varies each step, `gb.solver_vjp("dense", "jax")`
and the equivalent PyTorch or tridiagonal call include preparation.

```python
import torch
import gradbridge as gb

prepare, apply = gb.factorized_vjp("dense", "torch")
step = torch.compile(apply, fullgraph=True, dynamic=False)
a = 1.1 * torch.eye(64, device="cuda").repeat(128, 1, 1)
factors = prepare(a)
state = torch.randn(128, 64, 2, device="cuda")
load = torch.randn_like(state)
w = torch.randn_like(state)
for _ in range(12):
    x, da, db = step(factors, state, w)
    state = x + 0.002 * load
```

For JAX use `prepare, apply = gb.factorized_vjp("dense", "jax")` and
`jax.jit(apply)`. Both backends support FP32 or FP64 throughout. In this
example dA and dB are the derivatives of the current solution contracted
with W. For a terminal loss you need a reverse sweep over the trajectory
with the appropriate incoming cotangent and accumulated parameter gradients.

| Problem | A | B and W | Requirements |
|---|---|---|---|
| `dense` | (batch, n, n) | (batch, n, 2) | Nonsingular, 1 ≤ n ≤ 128 |
| `tridiagonal` | (n, 3, batch) | (n, 2, batch) | Strict row diagonal dominance |

Dense preparation packs native pivoted LU and row swaps. The CUDA step
solves the primal and transposed systems together and forms the dense
gradient. Tridiagonal storage uses row-aligned lower, diagonal and upper
entries. The first lower and last upper entries are ignored and have
zero gradient. The kernel uses a parallel scan for n ≤ 128 and sequential
Thomas sweeps per batch element for longer systems. A failed dominance
check invalidates the system. Check for nonfinite outputs, and avoid
singular or poorly conditioned matrices.

### Planar chain dynamics

`gb.solver_vjp("chain", framework)` takes a (batch, 16, 5) tensor of
absolute link angles from downward vertical in radians, absolute angular
velocities, lengths, tip masses and diagonal armature inertias, in that
order. Lengths, masses and armatures must be positive. The second and
third tensors are generalized torques in absolute coordinates and the
acceleration cotangent, both shaped (batch, 16). The outputs are angular
accelerations, the five input derivatives per link and the torque gradient.
Use consistent SI units with gravity 9.81 m/s².

This fixed-base model has massless links carrying point masses at the
tips. It has no contacts or joint limits. The kernel builds a new mass
matrix for each pose. Symmetry lets it solve for accelerations and the
adjoint in one elimination. It then contracts the implicit derivatives
without materializing the full Jacobian. See `benchmarks/bench_dynamics.py`
for a semi-implicit Euler loop and an independent endpoint-based reference.

## Repeated PyTorch callbacks on CUDA

For a pure PyTorch computation called many times from JAX or TensorFlow,
try graph replay after checking the ordinary callback. This is useful for
loops that dispatch many small operations.

```python
import gradbridge as gb
import jax

def oscillator(x, v):
    for _ in range(32):
        v = v - 0.125 * x
        x = x + 0.03125 * v
    return x

step = gb.to_jax(gb.from_torch(oscillator, capture=True))
run = jax.jit(jax.value_and_grad(lambda x, v: step(x, v).sum(), argnums=(0, 1)))
```

The native CUDA handler warms up on the first matching call, captures on
the second and replays using private input buffers. Forward and reverse
callbacks each retain up to eight stream and input signatures. Additional
signatures run eagerly. Measure the complete workload including capture
if signatures change often. The copies into static buffers cost bandwidth.

Use deterministic, capture-safe code. Pass trainable parameters and any
changing values as tensor arguments. Omit the source device override.
Python side effects, hidden state, input mutation, random operations,
host reads and data-dependent control flow are unsupported. A failed
capture can raise an error. Leave capture disabled for these workloads.
CPU and non-native callbacks do not use this optimization.
See the [RTX 5090 measurements](../benchmarks/RESULTS.md#rtx-5090-replay-benchmarks).

## Native TensorFlow graphs

For an exportable JAX function, `native=True` uses `jax2tf` to produce a TensorFlow graph.
Compile the whole TensorFlow computation to let XLA optimize the exported function together
with its caller:

```python
import gradbridge as gb
import jax.numpy as jnp
import tensorflow as tf

source = gb.from_jax(lambda x: jnp.sin(x) ** 2)
physics = gb.to_tf(source, native=True)

@tf.function(jit_compile=True, autograph=False)
def value_and_gradient(x):
    with tf.GradientTape() as tape:
        tape.watch(x)
        loss = tf.reduce_sum(physics(x) * x + 1)
    return loss, tape.gradient(loss, x)

value, gradient = value_and_gradient(tf.constant([0.2, 0.5], dtype=tf.float32))
```

This path requires compatible JAX/TensorFlow serialization versions and an exportable
function. It has no gradbridge callback at execution, and export errors are reported without
silently switching paths. `native=True` accepts JAX and TensorFlow sources; TensorFlow sources
already compose natively. Other source frameworks use the default callback path, which
supports static-shape `tf.function` calls but has no XLA lowering.

First and second derivatives and XLA execution are verified on CPU/GPU. The
[graph benchmark](limitations-audit.md#native-tensorflow-graph-measurement) includes measured
speedup, optimized-program evidence of fusion and a reproduction command.

## Device handoffs

Supported conversions borrow input buffers through DLPack or native views. A native callback
can still copy a source result into the consumer's output buffer on the same device; avoiding
a host round trip does not mean every operation is copy-free.

| Consumer path | Current behavior |
|---|---|
| JAX calling a PyTorch source | Native CPU/CUDA buffers, including scalar, empty, high-rank and natively batched arrays. The compiled handler does not require Warp. |
| JAX calling another GPU-capable source | Native handlers use Warp's array representation for supported 1–4 dimensional signatures. Non-PyTorch `batched=True` sources and unsupported signatures use host callbacks. |
| TensorFlow callback calling PyTorch | Native CPU/CUDA buffers of arbitrary rank when the compiled handler is available. |
| TensorFlow callback fallback | Supported GPU buffers pass through DLPack without a C++ compiler. JAX/TensorFlow-only configurations do not require Warp for this fallback. |
| NumPy source or consumer | Computation or returned NumPy arrays reside on the host. |

The compiled JAX and TensorFlow handlers currently accept `bool`, `int8`, `uint8`, `int32`,
`int64`, `float16`, `float32` and `float64`; individual source operations can impose further
constraints. TensorFlow's non-PyTorch native handler uses Warp and its rank restrictions.
Contiguity, alignment, dtype or device changes can require copies. Some handoffs also wait
on the host for device work; see [data movement and synchronization](limitations.md#data-movement).

The native handlers compile on first use and are cached under `~/.cache/gradbridge`.
`CXX` selects the compiler and `GRADBRIDGE_CACHE_DIR` selects the cache. See the
[fallback behavior](limitations.md#data-movement) before relying on compiler-free execution.

## A Warp simulation, optimized with JAX

```python
def simulate(v0):                       # launches Warp kernels
    ...
    return final_position

sim = gb.to_jax(gb.from_warp(simulate, in_dtypes=[wp.vec2d]))
grad = jax.jit(jax.grad(lambda v: jnp.sum((sim(v.reshape(1, 2))[0] - target) ** 2)))
```

`in_dtypes` maps `(N, 2)`/`(N, 3)` arrays to Warp vector arrays. Warp functions must allocate
their outputs with `requires_grad=True` so Warp can store their adjoints.

### Many small kernels: `capture=True`

A simulator that launches hundreds of small kernels per call spends most of its time in Python,
once per launch, forward and backward. `gb.from_warp(simulate, capture=True)` records the
forward as a CUDA graph after an eager warmup for a given input signature, and captures the
backward after its initial execution. It then replays those graphs from PyTorch or JAX:

```python
sim = gb.to_torch(gb.from_warp(scene.rollout, in_dtypes=[wp.vec3], capture=True))
```

On Newton's `example_diffsim_ball` (288 substeps), a forward and backward
iteration on the RTX 5090 took 64.76 ms eagerly and 3.73 ms with capture.
Newton's native CUDA graph took 4.21 ms in that run. Captured backward
passes can clear many small, disjoint gradient buffers in one launch.
Overlapping or noncontiguous buffers retain Warp's ordinary clearing path.
See the [measurements and reproduction](../benchmarks/RESULTS.md#rtx-5090-replay-benchmarks).

The contract: **every call must launch the same kernels, on the same arrays, with the same
scalar arguments.** A replay re-issues the recorded launches; it does not run your Python
again. Arrays your function reads are read at replay time (a simulator's state buffers are
fine), but a scalar that changes between calls (a time `t`, a random seed, a step counter) is
replayed with its captured value, silently. Pass such values as input arrays instead; a GPU
regression checks changing controls across captured values and gradients. Each input signature
(shape, dtype, gradient requirement and device) gets its own graph (up to 8), each holding one
copy of the forward's intermediates. Fixed input buffers are filled on replay, and outputs
are cloned before a later replay can overwrite them.
If capture fails (for example, your function reads an array on the host), gradbridge warns once
and runs that function without graphs. Check a new function once with `gb.gradcheck` or against
`capture=False` before relying on it.

### One CUDA graph for a Warp value and its VJP

If the output cotangent is available before the forward pass, submit the entire
step and its custom adjoint together. For a single control and velocity output:

```python
# step(control) launches Warp work and returns a differentiable velocity array.
example = wp.zeros((4, 1), dtype=wp.float32, device="cuda:0")
evaluate = jax.jit(gb.capture_warp_vjp(step, example))
velocity, dcontrol = evaluate(control, velocity_cotangent)
```

Pass all primals first, then one cotangent per output. Results are the outputs
followed by one gradient per primal. This is an explicit first-order operation.
Use the ordinary JAX bridge when a downstream loss determines the seed.

* Supply contiguous float32 or float64 example arrays with fixed shapes. Setup
  executes both passes and synchronizes once. Warp captures on XLA's stream
  and caches graphs by buffer address. New addresses may trigger recapture.
* Keep inputs read-only and give each callable its own simulation scratch.
  Run on one CUDA device without concurrent use. Sharing mutable state across
  graphs can invalidate a custom adjoint. Only returned arrays are observable.
* Keep scalars and launch order fixed. Tape callbacks must enqueue GPU work on
  the current stream. CPU decisions and Python side effects do not replay.
  The callable requires capture support and propagates capture errors.

See the [CartPole comparison](../benchmarks/WARP_RESULTS.md#whole-graph-cartpole).

### Multi-step Warp rollouts

Use `gb.capture_warp_rollout(step, states, example, observe)` to record a
fixed number of steps and the terminal pullback together. Give it a time-major
CUDA Warp array and one independently allocated state per time boundary.
The callable returns the observed outputs and the gradient for every control.

```python
import copy

def step(src, control, dst):
    # The backward rule reads the recorded state's control binding.
    bound = copy.copy(src)
    bound.ctrl = control
    mjw.step(model, bound, dst)

example = wp.zeros((steps, worlds, 1), device="cuda:0", dtype=wp.float32)
run = jax.jit(gb.capture_warp_rollout(step, states, example, lambda last: last.qvel))
velocity, dforces = run(forces, velocity_seed)
```

Do not reuse a pair of alternating buffers. Distinct state objects can still
share arrays, so check the storage as well. This interface keeps the original
simulator's kernels and adjoints. It inherits the fixed-shape, stream and
scratch requirements above.

For frictionless, contact-free CartPole with a direct horizontal force,
`gradbridge.cartpole.capture_cartpole` fuses the velocity rollout and control
pullback into one CUDA kernel. The pole angle is measured from upright.
The initial cart position drops out of these equations.

```python
from gradbridge.cartpole import capture_cartpole

# Each row contains angle, cart velocity and pole angular velocity.
initial = wp.array(initial_rows, dtype=wp.float64, device="cuda:0")
run = jax.jit(capture_cartpole(
    initial, steps, cart_mass=1.0, pole_mass=0.2, com=0.5,
    pole_inertia=model_cpu.body_inertia[2, 1], dt=0.02,
))
velocity, dforces = run(forces, velocity_seed)
```

The factory snapshots the initial state. Supply float32 forces of shape
`(steps, worlds, 1)` and float32 seeds of shape `(worlds, 2)`. Only the
control derivative is returned. Each world stores four float64 values per
step for the reverse sweep. Use a separate callable for concurrent streams.
See [rollout measurements](../benchmarks/WARP_RESULTS.md#multi-step-cartpole).

### External writes to Warp intermediates

Later bridged Warp calls automatically invalidate cached tapes whose memory they may have
overwritten. External writes need an explicit notification after the write and before backward:

```python
prediction = simulate(x)
workspace.fill_(0.0)                  # external write to a Warp intermediate
gb.invalidate_warp_residuals(workspace)
prediction.sum().backward()
```

Here `simulate` is a PyTorch consumer of the Warp simulation, and `workspace` is a Warp
intermediate that its forward reconstructs from its saved inputs. Notification inspects
addresses without data copies or GPU synchronization. Tapes with overlapping or unknown
memory footprints are invalidated; independent tapes retain their residuals. Pass several
arrays to notify one group of writes, or no arrays to invalidate every cached Warp tape.

Invalidation does not snapshot hidden model state or restore overwritten inputs. Forwards
must reconstruct the same intermediates from their original inputs; pass changing model
inputs explicitly. If writes cannot be annotated, `to_torch(..., cache_residuals=False)`
always recomputes, with the same reconstruction requirement. Callers still need to order
external writes correctly when using different CUDA streams.

## PyTorch networks inside other frameworks

Tensors a PyTorch function captures, such as an `nn.Module`'s parameters, receive gradients
whichever framework drives the call, accumulated into `.grad` like `loss.backward()`. A PyTorch
network inside a Warp, JAX or TensorFlow computation therefore trains through it:

```python
net = torch.nn.Sequential(...).cuda()
force = gb.to_warp(gb.from_torch(lambda v: net(v)))   # called inside a Warp simulation
...
tape.backward(loss)          # fills net's .grad
optimizer.step()
```

## NumPy functions

NumPy has no autodiff. Supply VJP and JVP rules for exact first derivatives:

```python
import gradbridge as gb
import numpy as np

f = gb.from_numpy(
    lambda x: x ** 3,
    vjp=lambda x, ct: (3 * x ** 2 * ct,),
    jvp=lambda x, tangent: 3 * x ** 2 * tangent,
)
numpy_f = gb.to_numpy(f)
x = np.array([0.2, 0.5])
value = numpy_f(x)
input_cotangents = numpy_f.vjp(x, cotangents=np.ones_like(x))
output_tangent = numpy_f.jvp(x, tangents=np.ones_like(x))
```

Without `vjp=`, the first VJP evaluation warns and uses finite differences. Without `jvp=`,
JVPs use directional finite differences. Samples preserve the input dtypes and each
derivative uses its output's dtype. The default uses four evaluations for float16
or float32 inputs and two for float64. The default limits the largest displacement along the direction and accounts
for the spacing of representable input values. If resolving one component
would require moving others too far, the fallback raises a ValueError.
See the [numerical tests and error measurements](validation.md#what-the-numerical-tests-establish).
An explicit `fd_eps=` selects a two-sample central difference with that step.
If a nonzero perturbation rounds away, adjust the step or provide an analytic
`jvp=`. Near discontinuities or domain boundaries even representable steps can
give misleading derivatives.

Plain callable rules do not automatically acquire
exact higher derivatives: pass a differentiable `DiffFunction` as the rule for that support.
NumPy/SciPy computation stays on the CPU even when called from GPU tensors; the consumer
returns results and derivatives to its device.

## Options

- `gb.to_torch(f, cache_residuals=False)` recomputes the forward inside backward instead of
  keeping the source's residuals (its autograd graph, `jax.vjp` pullback or Warp tape).
  This option controls the eager bridge only.
- `gb.invalidate_warp_residuals(*arrays)` notifies gradbridge after external Warp writes, so
  affected tapes recompute. With no arrays, it invalidates all cached Warp tapes. See the
  [reconstruction contract](#external-writes-to-warp-intermediates).
- `gb.to_tf(jax_source, native=True)` exports a native TensorFlow graph through `jax2tf`.
  It supports XLA compilation and tested first/second derivatives for exportable functions and compatible
  JAX/TensorFlow versions; the default callback path remains available for other functions.
- `gb.to_jax(f, mode="jvp")` selects forward mode; the default `mode="vjp"` selects reverse mode.
- `from_*(..., batched=True)` declares that a function accepts a leading batch dimension, so
  the consumer can call the whole batch instead of looping over primal evaluations. This
  does not automatically vectorize a scalar-only function or every derivative rule.
- `from_torch(..., device=...)`, `from_warp(..., device=...)` and `to_warp(..., device=...)`
  select placement where those adapters expose it. CPU↔CUDA placement is verified; peer-device
  placement across two physical GPUs is not yet validated.
- `warnings.simplefilter("error", gb.HostCopyWarning)` turns any unexpected device→host copy
  into an error, useful in tests.

## Check gradients the same way everywhere

```python
gb.gradcheck(f, x, y)             # analytic VJP vs finite differences
gb.gradcheck(f, x, y, order=2)    # VJP-of-VJP (Hessian-vector products)
gb.compare(torch_impl, jax_impl, x, y)   # do two implementations agree?
```

```
gradcheck 'F_numpy' (order 1): PASSED
  input  shape           max abs err  max rel err  ok
      0  (3,)              2.943e-11    6.504e-11  yes
      1  (3,)              5.374e-12    4.717e-11  yes
```

### Interpreting the result

- Start with a deterministic function, small FP64 arrays and a known derivative.
  One run samples one output cotangent. Try several inputs and seeds, including
  cases close to physical or numerical boundaries. A pass applies only to the sampled checks.
- Use real arrays with at least one nonempty floating input and output.
  Invalid inputs or step sizes raise errors. Nonfinite values, missing or extra
  gradients and wrong gradient shapes fail validation. `raise_on_fail=True`
  turns a failed gradcheck report into an assertion. A source error still propagates.
- Check `report.note` when using NumPy. If the VJP itself uses finite differences,
  both sides can agree despite a bad approximation. Supply an independent VJP or
  compare against an analytical result. Vary `eps` and look for a stable range.
  The reverse-mode fallback rejects perturbations that round back to the original input.
- The checks temporarily suppress gradbridge's accumulation into captured PyTorch
  parameters. Ordinary bridged training still accumulates gradients. Custom side
  effects such as random sampling or running-statistics updates remain your responsibility.

## Join the protocol from your own library

Any object with a `__gradbridge__()` method returning a `gb.DiffFunction` works with every
consumer, the way `__dlpack__` does for memory:

```python
class MySimulator:
    def __gradbridge__(self):
        return gb.from_warp(self._step)

torch_sim = gb.to_torch(MySimulator())
```
