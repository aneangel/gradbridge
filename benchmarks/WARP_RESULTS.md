# Warp interoperability and dense reduction results

30 December 2026 · NVIDIA GeForce RTX 5090 · driver 620.70.10

## Correctness

All errors below are maximum absolute differences unless marked relative.
These public development snapshots have not been verified against internal builds.
Gradbridge 0.4.0 was tested from a modified checkout based on
`e6b61bcd95d1c262f56d89df0e9ceeb9f543c742`. The evidence archive includes
the tested source and SHA-256 manifest. The external experiments used
[Warp 1.22.0.dev0](https://github.com/NVIDIA/warp/tree/c60321c6debeae1f916675c4b28d57fb047260a7),
[MuJoCo-Warp 4.2.0 source](https://github.com/google-deepmind/mujoco_warp/tree/f2d09aeae2b6350805e04937d64735ff13b1d26c),
MuJoCo core 4.1.0, PyTorch 2.15.0+cu132, JAX 0.12.0.1, NumPy 2.5.4 and
Python 3.12.12. The final Warp CUDA build used toolkit 13.2 and dynamic
NVRTC 13.2.86. The dense solver suite used its existing environment with
Warp 1.19.0 and the CUDA 12.8 compiler.

### CartPole

[The test](bench_warp_cartpole.py) takes one contact-free 20 ms Euler step
from four pole angles and four different motor forces. It compares both
components of the new generalized velocity and the derivative of
0.3 × cart velocity − 0.7 × pole angular velocity with respect to force.
An independent CPU MuJoCo simulation evaluates the same XML in double
precision. Central differences at 10⁻⁵ and 10⁻⁴ differed by 9.23 × 10⁻¹³.

The native float32 [step adjoint](https://github.com/google-deepmind/mujoco_warp/blob/f2d09aeae2b6350805e04937d64735ff13b1d26c/mujoco_warp/_src/backward/forward.py),
the direct Warp JAX callable, and Gradbridge through PyTorch and JAX
all gave maximum errors of **2.14 × 10⁻⁸ or less in velocity** and
**4.18 × 10⁻⁹ or less in the control derivative**. Changed controls
and reversed cotangent signs were also checked after compilation.
The original direct callable packaged Warp's tape with a fixed seed following the
[public JAX example](https://github.com/google-deepmind/mujoco_warp/blob/f2d09aeae2b6350805e04937d64735ff13b1d26c/mujoco_warp/_src/jax_test.py).
Gradbridge accepts the seed at runtime through jax.vjp. These paths share
the MuJoCo-Warp adjoint. The CPU finite difference supplies the independent
gradient check. This is a small single-step test without contacts.

### Matrix jets

[The jet test](bench_warp_jets.py) uses the [public matrix energy](https://github.com/NVIDIA/warp/blob/c60321c6debeae1f916675c4b28d57fb047260a7/warp/tests/test_jet_matrix.py).
Three positive-determinant 2 × 2 matrices and one material parameter
per matrix give a five-variable function. Both JetSpace and JetSpace2
seed the FP64 matrix directly. The result includes the scalar, both
gradients and the full 5 × 5 Hessian. On CPU and CUDA the maximum
discrepancy against a closed-form NumPy reference was 1.43 × 10⁻¹⁴.
Hessian asymmetry was zero. The bridged Warp reverse gradient agreed
within 1.78 × 10⁻¹⁵. Central differences of this gradient at step 10⁻⁵
matched the Hessian within 9.97 × 10⁻⁸. Gradbridge transports explicit
jet Hessians as outputs. Its Warp tape supports first derivatives only.

### FEM

[The FEM test](bench_warp_fem.py) checks a single unit-square Q1 cell
with nonuniform nodal data. It uses the [public scalar and mixed energies](https://github.com/NVIDIA/warp/blob/c60321c6debeae1f916675c4b28d57fb047260a7/warp/tests/fem/test_fem_energy_differentiation.py)
and the vector-gradient polynomial with FP64 constants. Independent PyTorch
CPU autodiff evaluates explicit bilinear basis functions on a 3 × 3
Gauss grid. The bridge returns the Warp energy and tape gradient to
PyTorch. Central differences of that gradient yield a full tangent.
The mixed native assembly checks the u residual and u–p cross block.

| CUDA case | Energy error | Residual error | Tangent error | Max asymmetry |
|---|---:|---:|---:|---:|
| Scalar | 1.67e-16 | 1.11e-16 | 4.19e-12 | 5.55e-12 |
| Mixed | 5.55e-17 | 5.55e-17 | 2.28e-12 | 2.08e-12 |
| Vector | 2.22e-16 | 4.44e-16 | 6.58e-11 | 2.22e-11 |

CPU bridge tangent errors were at most 7.62 × 10⁻¹¹. Warp’s explicit
jet assembly supports vector-gradient residuals only at this revision.
Reverse-over-forward supplies the vector tangent. Its largest CUDA
tangent error across all three cases was 1.34 × 10⁻¹⁵ or less. Warp’s
native finite-difference tangent reached 1.67 × 10⁻⁷ with steps 0.0003
and 0.0004. The bridge finite difference used 0.00001.

### Build findings

On CUDA 13.0 the public matrix-jet and FEM suites passed 55 tests and
skipped one CUDA reverse-over-forward test per their compiler guard.
The additional vector finite-difference workload encountered CUDA error
700 on 13.0. A fresh 13.2 build completed that case. Separately, the
upstream reverse-over-forward test failed compiling a generated backward
kernel for its scalar reference with conflicting readonly/writeonly
attributes on NVRTC 13.2 and 13.3. It passed in isolation with
`wp.config.enable_backward=False`. That diagnostic flag was confined to
the upstream retry. All three custom comparisons ran with backward enabled.
The evidence includes the original errors. No upstream files were patched.

## Performance

The 5090 measurements exclude input creation and host correctness checks.
First invocation includes any deferred compilation. Subsequent routes
reuse already-loaded modules. Each warmed figure is the median of 20
completed calls after four warm-ups, or eight for native FEM assembly.
Submission includes Python and any internal blocking. The separate
completion wait and submission medians need not add to the median total.

| CartPole, four worlds | JAX lower + compile ms | First call ms | Submit µs | Wait µs | Warm total µs |
|---|---:|---:|---:|---:|---:|
| Native Warp tape | — | 13690 | 3286 | 6.9 | 3293 |
| Direct wp.jax_callable graph | 55.37 | 5.69 | 81.9 | 156.5 | 237 |
| Gradbridge PyTorch | — | 6.55 | 4338 | 16.5 | 4352 |
| Gradbridge JAX eager | — | 20.51 | 5698 | 6.3 | 5705 |
| Gradbridge JAX JIT | 5.48 | 5.16 | 4846 | 31.7 | 4875 |
| Gradbridge JAX JIT, primed | 7.81 | 2.20 | 1902 | 25.8 | 1924 |

The first native call paid shared compilation costs. Priming took another
8.66 ms on a Warp-owned stream. Attempting capture first inside the XLA
callback caused an unknown-stream warning and eager fallback. Priming
avoided that fallback. The direct graph was about 8.1× faster than the
primed bridge for this tiny workload. The two interfaces differ in seed
handling and capture boundaries.

Three matrix evaluations with explicit jet derivatives took 21.65 µs
directly on CUDA, 47.95 µs through PyTorch and 271.55 µs through eager
JAX. The initial direct CUDA call took 2.55 s. Bridged FEM energy plus
gradient took 546, 635 and 517 µs for scalar, mixed and vector fields.
The FEM finite-difference Hessian checks run outside those timings.
Native residual-plus-tangent assembly performs different work and is
reported separately in the raw logs.

### Original CartPole trace

A separate Nsight Systems run traced graph nodes over five completed
calls per JAX route. These medians include profiling overhead. Durations
sum individual API or GPU events within each marked range. Launch work
can overlap device execution. The ranges include jax.block_until_ready.

| Route | Launch calls | Launch API µs | Kernels | Kernel µs | Copy µs | Device copy bytes | CUDA sync calls | Sync API µs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct graph | 1 | 117.6 | 74 | 136.4 | 7.5 | 784 | 0 | 0 |
| Primed bridge | 42 | 188.4 | 108 | 186.4 | 15.6 | 1024 | 2 | 18.2 |

Neither route recorded host-device copy bytes in these ranges. API
counts cover explicit CUDA calls and exclude framework-level waiting.
The follow-up below captures the custom MuJoCo-Warp adjoint.

### Whole-graph CartPole

This rerun supersedes the CartPole timings above. Both the direct Warp JAX
callable and `gb.capture_warp_vjp` take a **runtime cotangent**. Each route
owns independent simulation buffers. Sharing them during development caused
the split bridge to read a replaced control binding and return a zero
gradient. The combined path borrows JAX inputs, writes the control adjoint
directly to JAX's output buffer and batches clears for stable gradient arrays.

Across 20 additional batches (80 world evaluations), velocities and control
gradients agreed exactly with direct Warp JAX. Maximum errors against
float64 CPU MuJoCo and its central differences were 9.15 × 10⁻⁸ and
8.93 × 10⁻⁹, respectively. The test varies controls and per-world seeds,
including both coordinate directions and zero. JAX transfer guards are
active around evaluation. Reference comparisons run separately on the host.

Each process used ten warmup rounds followed by 100 randomized rounds.
Times include completion of both outputs. Input buffers are reused in timed
rounds. A changed address can trigger Warp graph capture again.

| Process | Primed µs | Direct µs | Whole µs | Paired saving µs (95% bootstrap interval) |
|---|---:|---:|---:|---:|
| 1 | 1906.93 | 247.27 | 242.13 | 5.51 (2.98–8.12) |
| 2 | 1908.53 | 247.36 | 241.48 | 5.45 (3.21–7.18) |
| 3 | 1940.03 | 246.38 | 238.92 | 6.19 (3.74–8.97) |
| 4 | 1894.60 | 247.00 | 241.51 | 6.47 (4.60–8.18) |
| 5 | 1906.50 | 245.87 | 239.09 | 6.68 (2.80–9.28) |

Runs 1–3 measured the combined implementation. Run 4 followed a change
to use an owned recording stream when the split path receives a borrowed
stream. Run 5 followed a separate fix for host reads on the NumPy path.
The combined implementation was unchanged. The final GPU suite passed
765 tests with two warnings. Another 500 randomized batched NumPy/JAX
evaluations checked values and gradients in float32 and float64.

The median of those process medians was 241.48 µs, about 7.9× faster
than the primed path and 2.2% faster than direct Warp JAX. Paired savings
are medians of within-round differences. Intervals resample rounds within
each process. This small lead is specific to the tested direct wrapper,
which copies control and gradient arrays on device. The same optimizations
could also be implemented by hand.

Construction, JAX lowering/compilation and the first completed call together
took 13.71–14.39 ms for Gradbridge and 9.81–10.10 ms for direct Warp
after shared kernels were warm. Gradbridge executes a setup forward and
backward to prepare buffers. At these timings, recovering the extra setup
cost takes roughly 700 repeated evaluations. The comparison excludes common
model construction and shared kernel initialization.

Nsight Systems traced five warmed ranges per method in a separate process.
Every combined replay submitted one CUDA graph. The counts below distinguish
CUDA API calls from work executed inside the graph.

| Route | Launches | CUDA APIs | Kernels | Memsets | Copies | Device bytes copied |
|---|---:|---:|---:|---:|---:|---:|
| Primed bridge | 42 | 364 | 108 | 32 | 20 | 1024 |
| Direct Warp JAX | 1 | 9 | 74 | 25 | 11 | 784 |
| Whole graph | 1 | 9 | 75 | 13 | 9 | 752 |

The combined graph executes 97 measured GPU activities. Its extra clear
kernel replaces 12 memory clears. No host transfers or explicit CUDA
synchronization calls appeared in the combined ranges. JAX still dispatches
on the host and the benchmark waits for completion. This measures one
fixed, contact-free Euler step. A delayed VJP still uses the split path.

Run with the development builds listed above, from the repository root:

```bash
python -m benchmarks.bench_warp_cartpole
nsys profile --cuda-graph-trace=node --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o nodes python -m benchmarks.bench_warp_cartpole
python -m benchmarks.trace_warp_cartpole nodes.sqlite
```

### Multi-step CartPole

[The rollout benchmark](bench_warp_rollout.py) returns terminal cart and pole
velocities and the control VJP for every step. Every route receives the same
time-major float32 forces and terminal seeds. Each starts from the same four
angles repeated across worlds. The horizon ranges from 0.16 to 2.56 seconds.
This is the same frictionless, contact-free Euler model and software stack
listed above. The full GPU validation suite passed 769 tests.

**Accuracy.** The generic Gradbridge graph matched direct MuJoCo-Warp JAX
element for element. Each step retains its own state and control binding.
Reassigning the preceding state's control pointer during development caused
the custom backward to incorrectly accumulate all derivatives into step zero.
Using a separate shallow binding for the step input fixed that error.

The [specialized kernel](../src/gradbridge/cartpole.py) solves the two-by-two
mass system, advances velocity and angle, then reverses the trajectory in the
same thread. It stores four float64 coefficients per step per world, or 8 MiB
at 64 × 4096. Its adjoint differentiates the mass matrix as well as the force.
The arithmetic uses float64 and rounds to float32 at the boundary. This
specialization omits full simulator state updates that cannot affect the
requested velocities. It assumes a direct cart force, fixed initial state,
and no contacts, damping, limits or actuator dynamics.

A separate NumPy elimination uses complex-step differentiation at every
time index in every world. Independent float64 CPU MuJoCo central differences
at 10⁻⁴ and 10⁻⁵ check all control times in the first four worlds for each
shape. The largest CPU discrepancies against the reference were 2.40 × 10⁻¹⁴
for velocity and 1.10 × 10⁻⁸ for gradients. Additional cases reversed and
negated the controls and used negated and zero cotangents. Both paths returned
exact zeros for zero seeds.

| Steps × worlds | MuJoCo-Warp velocity | MuJoCo-Warp VJP | Fused velocity | Fused VJP |
|---|---:|---:|---:|---:|
| 64 × 4096 | 1.26e−5 | 1.07e−6 | 4.75e−7 | 3.48e−8 |
| 128 × 256 | 5.63e−4 | 6.90e−4 | 4.53e−7 | 2.38e−7 |

These are maximum absolute errors across cases. Both MuJoCo-Warp paths
show appreciable float32 drift at 128 steps. The fused results passed
rtol 1e−7 and atol 1e−10 against the independent reference.

**Performance.** Each row is one process, eight warmup rounds and 30 timed
rounds in randomized order. Medians in µs include JAX dispatch and waiting
for both outputs. The first two columns of timings use the same MuJoCo-Warp
step and custom backward. The last two use the same specialized kernel,
including a hand-written direct Warp JAX wrapper as a control.

| Steps | Worlds | Direct MJW | Gradbridge MJW | Gradbridge fused | Direct fused | Direct MJW / GB fused |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 64 | 1393.76 | 1392.12 | 94.29 | 92.75 | 14.8× |
| 8 | 4096 | 1556.61 | 1560.08 | 126.69 | 126.31 | 12.3× |
| 32 | 64 | 5413.19 | 5398.62 | 176.10 | 168.37 | 30.7× |
| 32 | 1024 | 5920.55 | 5924.76 | 279.56 | 276.55 | 21.2× |
| 64 | 64 | 10938.58 | 11322.11 | 257.85 | 247.81 | 42.4× |
| 64 | 4096 | 12803.76 | 12721.49 | 435.77 | 442.69 | 29.4× |
| 128 | 256 | 24612.18 | 24832.73 | 725.80 | 743.47 | 33.9× |

The gain comes from specializing the dynamics. Neither wrapper consistently
wins with identical kernels. At 64 × 4096, construction, compilation and
the first synchronized call totaled 893 ms, 1507 ms, 8.65 ms and 4.94 ms
respectively, after shared kernel warmup. New JAX buffer addresses can require
recapture. Timed calls reuse input buffers.

Nsight Systems recorded one graph launch per route in all five marked
64 × 4096 replays. Direct MJW and Gradbridge MJW each ran 4736 kernels
and 450 device copies. The fused paths each ran one kernel, with no
memsets or copies. All four showed zero host transfers and zero explicit
CUDA sync calls. JAX still dispatches on the host. The benchmark waits
for completion and downloads validation results outside measured calls.

```bash
python -m benchmarks.bench_warp_rollout 64 4096
nsys profile --cuda-graph-trace=node --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o nodes python -m benchmarks.bench_warp_rollout 64 4096
python -m benchmarks.trace_warp_cartpole nodes.sqlite
```

## Tiled dense reduction

The dense CUDA trajectory solver is a separate workload. The three
external experiments exercise framework interoperability. They do not
invoke this reduction. For at most 32 systems and at least 128 steps,
four warps work on the same 4 × 8 matrix tile over disjoint time ranges.
One warp combines the four high and low parts in fixed order. When
a partial overflows, the affected element retries in chronological order
on device. Other shapes retain the original compensated reduction.

For 32 systems of order 64 over 256 steps, the isolated compensated
reduction fell from 856.29 to 673.16 µs using CUDA events. The four-warp
time was 29.99 µs versus 214.44 µs for one order-32 system at 256 steps.
The complete trajectory and pullback are timed below, including matrix
preparation, using the [native controls and paired timing protocol](RESULTS.md#timing-protocol).
The previous implementation was measured in an earlier run.

| Seed | Framework | Previous µs | Tiled µs | Fastest tested native µs | Native / tiled |
|---|---|---:|---:|---:|---:|
| 2243 | PyTorch | 1932.60 | 1583.20 | 4436.68 | 2.80× |
| 3457 | PyTorch | 1882.49 | 1638.27 | 4343.04 | 2.65× |
| 2243 | JAX | 1926.95 | 1643.35 | 1468.76 | 0.89× |
| 3457 | JAX | 1833.31 | 1645.74 | 1417.17 | 0.86× |

Peak per-system relative L2 error was 9.77 × 10⁻¹⁴. The strict suite
passed 761 tests, including cancellation between slices, temporary
overflow and a nondivisible time horizon. Compute Sanitizer memcheck
and racecheck reported zero errors and zero hazards on the targeted
mixed-system graph replay. These timings supersede the 256-step rows
in the previous report for the listed shape only.
