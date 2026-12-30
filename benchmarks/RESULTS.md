# gradbridge benchmarks

## Recurrent CUDA solvers and independent comparisons

Benchmarked 30 December 2026 on one GeForce RTX 5090, driver 620.70.10,
Python 3.12.12, PyTorch 2.15.0+cu132 and JAX 0.12.0.1 at `33a7887`.
The [solver guide](../docs/guide.md#reuse-fixed-systems-across-simulation-steps)
describes shapes, model assumptions and factor lifetime.

Across seeds 53 and 137, Gradbridge had a lower median in all 40
framework, size and precision comparisons. Dense speedups ranged from
1.01× to 1.97× on JAX and 1.04× to 2.47× on PyTorch. Treat the small
128² FP32 differences as near parity. Tridiagonal speedups ranged from
1.92× to 2.07× on JAX and 1.52× to 1.64× on PyTorch. Chain speedups
ranged from 1.85× to 1.95× on JAX and 2.15× to 3.61× on PyTorch.
The largest Gradbridge relative gradient errors across all steps and seeds
were 1.39e-6 for FP32 and 4.20e-15 for FP64.

### Time per simulation step

Median microseconds at seed 53, 20 rounds of 12 sequential steps with
rotating and reversing order. Every call updates state and synchronizes
the solution and both local VJPs. The table excludes compilation, warmup
and initial preparation. Both native and Gradbridge reuse factors for
fixed systems. JAX uses `jax.jit` and PyTorch uses
`torch.compile(fullgraph=True, dynamic=False)`. Matmul precision is highest.

| Workload | Precision | Native JAX | GB JAX | Native Torch | GB Torch |
|---|---|---:|---:|---:|---:|
| Dense 32 | FP32 | 131.4 | 87.2 | 126.0 | 51.3 |
| Dense 32 | FP64 | 220.3 | 112.0 | 176.3 | 76.0 |
| Dense 64 | FP32 | 197.3 | 131.3 | 156.4 | 96.0 |
| Dense 64 | FP64 | 377.0 | 195.6 | 328.0 | 154.8 |
| Dense 128 | FP32 | 295.6 | 293.5 | 260.7 | 247.9 |
| Dense 128 | FP64 | 654.7 | 425.9 | 627.4 | 381.7 |
| Tridiagonal | FP32 | 114.5 | 58.8 | 67.0 | 44.0 |
| Tridiagonal | FP64 | 223.6 | 115.4 | 110.4 | 67.1 |
| Chain | FP32 | 110.3 | 58.4 | 146.3 | 40.6 |
| Chain | FP64 | 236.7 | 127.6 | 197.1 | 91.8 |

### Factor preparation

Median warm setup times in microseconds over 12 calls. Add setup once
per distinct matrix to estimate total run time. Cross-step reuse is
unsafe for changing matrices. The chain refactors within each timed step.

| Workload | Precision | Native JAX | GB JAX | Native Torch | GB Torch |
|---|---|---:|---:|---:|---:|
| Dense 32 | FP32 | 112.6 | 93.1 | 91.7 | 121.9 |
| Dense 32 | FP64 | 123.2 | 121.2 | 116.1 | 125.4 |
| Dense 64 | FP32 | 128.2 | 136.7 | 126.7 | 135.8 |
| Dense 64 | FP64 | 301.3 | 221.3 | 169.3 | 174.5 |
| Dense 128 | FP32 | 241.5 | 248.7 | 242.3 | 246.8 |
| Dense 128 | FP64 | 582.6 | 528.5 | 442.5 | 548.5 |
| Tridiagonal | FP32 | 134.9 | 85.9 | 69.4 | 53.9 |
| Tridiagonal | FP64 | 298.9 | 106.0 | 184.1 | 70.1 |

The dense batches have 256, 128 and 64 matrices of orders 32, 64 and
128. Both implementations prepare pivoted LU. Native code calls its
framework's LU solve twice and computes the outer products. The sparse
workload uses 2,048 tridiagonal systems of order 128, comparing precomputed
parallel cyclic reduction against compact LU with a parallel scan. The
optional `--direct` flag also measures JAX's direct tridiagonal routine.
Each fixed system uses two RHS, updating B to X + 0.002 times a fixed load.

The chain workload advances 1,024 independent 16-link planar chains.
Native code assembles the mass and bias terms, solves two RHS together
and explicitly contracts the implicit gradient. The fused kernel shares
one elimination for those RHS. Both update velocity and then angle with
a 2 ms step. These are derivatives of each step's acceleration or linear
solution, not backpropagation through time.

### Numerical checks

Every step is checked against NumPy dense solves, SciPy banded solves
or a separate PyTorch CPU FP64 reference differentiated through endpoint
kinematics. The gates on relative L2 error are 5e-6 in FP32 and 2e-12
in FP64, separately for state, solution, each parameter group and RHS.
The strict suite passed 733 tests without skips, including pivot swaps,
odd sizes, changes to coefficients and invalid input signatures. The
spring identification example recovered stiffness 4.0. Six additional
`gb.gradcheck` runs on CUDA with FP64 central differences passed across
the two consumers and three solvers. Worst absolute error was 2.15e-8.

```sh
export PYTHONPATH=src:. XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m benchmarks.bench_dynamics run.jsonl
python -m benchmarks.bench_dynamics repeat.jsonl --seed 137
python -m benchmarks.diagnose_solvers
```

### Mosaic, Tesseract and PhiFlow

The [Mosaic PhiFlow solver](https://github.com/pasteurlabs/mosaic/tree/230ee5cfab3c6bf5db17f974bab07ad8c7c2c46d/mosaic/tesseracts/navier-stokes-grid/phiflow)
provides the same periodic Navier–Stokes computation for all paths. Its
inputs use a vortex velocity at seed 42, viscosity 0.01 and time step
0.001. Each timed call returns velocity and a VJP for initial velocity
with a random cotangent. Timings are median milliseconds across 12 rounds
of three synchronized calls. The direct JAX path compiles both operations.
The remaining columns expose the solver to PyTorch autograd.

| Grid and steps | Direct PhiFlow JAX | Gradbridge | Tesseract device | Tesseract host |
|---|---:|---:|---:|---:|
| 32², 2 | 14.53 | 15.03 | 22.17 | 22.11 |
| 64², 4 | 46.12 | 47.03 | 62.14 | 62.03 |

The in-process Tesseract-Torch adapter required a result-only schema
because the periodic run omits obstacle force. For device transport we
also converted PyTorch tensors to JAX arrays at the endpoint with DLPack.
The host path includes CPU transfers. The numerical solver is unchanged.
Gradbridge calls the solver function directly through its JAX-to-Torch
adapter and bypasses schema validation. This comparison includes those
interface costs and measures no speedup of the fluid equations themselves.
Gradbridge relative velocity and gradient errors versus direct PhiFlow
were below 1.1e-7 on both grids. This is a selected workload, not a
Mosaic leaderboard submission or a container throughput measurement.

For the 32² case a second diagnostic used the original, unadapted
Tesseract endpoints and the sum of squared velocities. The in-process
Tesseract-JAX GPU callback stalled, so the diagnostic calls the forward
and VJP endpoints directly and uses Mosaic's random directions and
`fd_eps_sweep` scoring. The Gradbridge gradient differed from that VJP
by 8.98e-8 relative L2. Over eight directions, centered differences with
a relative perturbation of 0.1 times the RMS velocity gave a worst
directional discrepancy of 5.01e-4. At 0.0001 the worst discrepancy
reached 1.05 as FP32 cancellation became significant. See the raw sweep
for all six perturbation sizes.

### JAXopt and Enzyme-JAX

The dense comparison uses 128 matrices of order 64 and two RHS. JAXopt
uses `vmap` over its vector `linear_solve.solve_lu` and JAX autodiff.
Native JAX uses `jnp.linalg.solve` with autodiff. The fresh Gradbridge
path includes factorization and the explicit pullback. Only the last
column assumes an existing factor snapshot. Times in microseconds are
medians over 16 rounds of 15 synchronized calls.

| Precision | JAXopt | Native JAX | GB fresh | GB reused |
|---|---:|---:|---:|---:|
| FP32 | 292.7 | 261.8 | 190.5 | 124.4 |
| FP64 | 633.5 | 512.7 | 348.2 | 184.0 |

For a matched automatic differentiation test, Enzyme-JAX differentiates
12 fixed pendulum iterations over 131,072 inputs via `enzyme_jax_ir`.
Gradbridge translates the equivalent PyTorch function into JAX before
differentiation. Both return the value and both input gradients. Each
is checked against the finite iteration reference. No implicit derivative
is substituted. Median microseconds over 18 rounds of 25 calls indicate
near parity, with no evidence of a general advantage over Enzyme.

| Precision | Native JAX | GB Torch → JAX | Enzyme-JAX |
|---|---:|---:|---:|
| FP32 | 40.3 | 40.2 | 40.4 |
| FP64 | 150.1 | 148.1 | 149.6 |

The field comparison uses a separate JAX 0.10.0 environment matching
Mosaic's solver pins. It includes Equinox 0.13.8, PhiFlow 3.4.0, PhiML
1.16.1, Tesseract Core 1.17.0 with runtime dependencies, Tesseract-JAX
0.5.1, Tesseract-Torch 0.2.0, JAXopt 0.8.5 and enzyme-ad 0.0.16.
Set MOSAIC to the root of that checkout and use CUDA-enabled builds.

```sh
export PYTHONPATH="src:.:$MOSAIC:$MOSAIC/mosaic/tesseracts/navier-stokes-grid/phiflow"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m benchmarks.bench_field flow flow.jsonl
python -m benchmarks.diagnose_mosaic
python -m benchmarks.bench_field jaxopt jaxopt.jsonl
python -m benchmarks.bench_field enzyme enzyme.jsonl
```

## Implicit CUDA solvers on the RTX 5090

Tested 30 December 2026 at `69891e4` with driver 620.70.10, JAX 0.12.0.1
and PyTorch 2.15.0+cu132. The [solver API](../docs/guide.md#fused-cuda-solution-and-pullback)
returns the solution and both vector-Jacobian products given a cotangent.
Each framework calls the shared CUDA kernel on its own stream. Timings
exclude cross-framework transfers, library builds, compilation and warmup.

Across seeds 53 and 137, Gradbridge beat both native baselines for all
32 linear and spring comparisons. Relative to optimized native implicit
code the speedup was 1.58–2.35× for JAX and 2.65–4.08× for PyTorch.
Pendulum timings overlapped optimized JAX across runs. Optimized PyTorch
won every pendulum comparison against Gradbridge. Use that path for this
workload on PyTorch when speed is the priority.

Strict validation passed 723 GPU tests with zero skips and recovered
spring stiffness 4.0. CPU validation passed 328 tests with 395 GPU skips.

Each number is the median **microseconds per synchronized solution and
two-input VJP** over 24 rounds of 30 calls for seed 53. Method order
rotates and reverses. Compare within each framework. JAX uses
`jax.jit` and blocks on the result. PyTorch uses
`torch.compile(fullgraph=True, dynamic=False)` and device synchronization.
Both use highest matmul precision.

- **AD** uses native autodiff on the direct solve or on 12 fixed-point
  iterations, as in the earlier physics benchmark. The two iterative AD
  baselines differentiate a finite trajectory.
- **Implicit** is the more direct comparison. Hand-written native code
  reuses a single pivoted LU for X and the transposed adjoint or uses
  Newton iteration with analytic gradients. The full VJP is compiled.
- **GB** fuses the solution and implicit VJP with a specialized unpivoted
  LU or Newton kernel. Both optimized methods solve the same equations.
  Each call recomputes factors and reuses them only within that call.

| Problem | A storage | JAX AD | JAX implicit | JAX GB | Torch AD | Torch implicit | Torch GB |
|---|---|---:|---:|---:|---:|---:|---:|
| solve | FP32 | 127.4 | 128.4 | 62.5 | 354.0 | 120.6 | 29.8 |
| solve | FP64 | 166.0 | 166.1 | 93.5 | 353.8 | 134.1 | 50.6 |
| solve | FP16 | 123.0 | 121.5 | 62.5 | 351.4 | 125.1 | 39.3 |
| solve | BF16 | 125.1 | 122.8 | 77.7 | 336.2 | 125.3 | 39.6 |
| springs | FP32 | 96.1 | 127.5 | 70.0 | 470.9 | 122.0 | 30.2 |
| springs | FP64 | 126.4 | 168.8 | 90.1 | 499.1 | 138.9 | 50.8 |
| springs | FP16 | 87.3 | 126.9 | 68.5 | 446.6 | 125.9 | 40.6 |
| springs | BF16 | 90.2 | 124.8 | 59.4 | 466.4 | 126.2 | 40.3 |
| pendulum | FP32 | 52.3 | 51.6 | 49.9 | 129.1 | 23.5 | 30.3 |
| pendulum | FP64 | 168.3 | 113.1 | 109.8 | 549.6 | 68.4 | 73.6 |
| pendulum | FP16 | 56.0 | 53.0 | 56.7 | 139.3 | 23.5 | 40.0 |
| pendulum | BF16 | 59.4 | 58.8 | 57.0 | 132.7 | 23.5 | 39.4 |

The linear workloads use 256 systems of size 16 with two RHS. For the
spring problem the kernel forms I − A directly. Both workloads are well
conditioned and strictly row diagonally dominant. A general dense solver
supports a wider range of matrices. The pendulum workload uses 131,072
independent scalar equations with coefficients in [0.02, 0.15]. Both
optimized methods use three FP32 or four FP64 Newton updates on these
inputs. Gradbridge also checks the domain and final residual. The native
baseline assumes valid inputs.

### Accuracy against independent references

NumPy FP64 solves provide the value and transposed adjoint. The nonlinear
reference uses 32 fixed-point updates and the analytic implicit derivative.
A separate finite-step reference checks each AD baseline. The benchmark
gates every solution and both VJPs on finiteness, dtype, CUDA placement
and relative L2 error for the inputs represented in memory. Thresholds
are 2e-12 in FP64 and 5e-6 in FP32. The coefficient gradient of a mixed
case uses the storage dtype's machine epsilon as its threshold.

Worst relative errors for Gradbridge across the three problems and both
consumers at seed 53 follow. The original column includes quantization
of the coefficients, RHS and cotangent from their FP64 source values.

| Storage | Value, rounded inputs | dA, rounded inputs | dB, rounded inputs | Worst gradient, original |
|---|---:|---:|---:|---:|
| FP32 | 6.34e-8 | 9.61e-8 | 6.29e-8 | 1.03e-7 |
| FP64 | 7.06e-17 | 1.47e-16 | 9.90e-17 | 1.47e-16 |
| FP16 mixed | 5.47e-8 | 2.08e-4 | 5.35e-8 | 4.34e-4 |
| BF16 mixed | 5.48e-8 | 1.67e-3 | 5.32e-8 | 3.56e-3 |

Mixed runs use FP32 computation with lower precision A and dA. Timings
include the casts. The implicit kernels change operation order and can
differ from native by rounding. Neither the benchmark nor the API assumes
that an implicit gradient can replace a fixed-step derivative in general.

With CUDA-enabled JAX and PyTorch and the compiler toolchains installed,
run from the repository root.

```sh
export PYTHONPATH=src:. XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m benchmarks.bench_implicit run.jsonl --seed 53
python -m benchmarks.bench_implicit repeat.jsonl --seed 137
```

## Reductions, matrices and physics on the RTX 5090

On 30 December 2026 at `ed08e66`, the median of the 20 ratios of
Gradbridge time to native time was **1.004× for JAX** and **1.011× for
PyTorch**. In 35 of 40 comparisons, Gradbridge was within 5% of native.
Individual ratios ranged from 0.895× to 1.087×. These timings support
near-native performance on this workload set. Small differences can
reflect scheduling noise.

Each entry is the median **microseconds per synchronized forward and
two-input VJP** over 16 rounds of 20 calls, rotating and reversing order
after warmup. Translation and compilation are excluded. Read each
translated column against the native column immediately to its left.
JAX compiles the value and pullback together with `jax.jit`. PyTorch
uses `torch.compile(fullgraph=True, dynamic=False)` and
`torch.autograd.grad`. Synchronization and dispatch differ between
frameworks. All results use the highest matmul precision setting, one
RTX 5090, driver 620.70.10, JAX 0.12.0.1 and PyTorch 2.15.0+cu132.

| Workload | A storage | Native JAX | Torch → JAX | Native Torch | JAX → Torch |
|---|---|---:|---:|---:|---:|
| reduction | fp32 | 55.1 | 54.6 | 132.7 | 135.3 |
| reduction | fp64 | 57.1 | 55.4 | 149.5 | 154.8 |
| reduction | fp16 | 53.2 | 54.3 | 156.4 | 145.5 |
| reduction | bf16 | 52.2 | 53.1 | 133.6 | 131.7 |
| matmul | fp32 | 56.4 | 56.3 | 228.9 | 229.4 |
| matmul | fp64 | 194.8 | 196.4 | 273.4 | 290.0 |
| matmul | fp16 | 80.0 | 80.1 | 202.8 | 211.4 |
| matmul | bf16 | 67.6 | 69.2 | 217.5 | 211.6 |
| solve | fp32 | 129.9 | 125.9 | 344.6 | 348.5 |
| solve | fp64 | 164.4 | 165.5 | 356.5 | 384.5 |
| solve | fp16 | 125.8 | 130.2 | 358.9 | 357.6 |
| solve | bf16 | 122.9 | 120.9 | 352.8 | 356.5 |
| springs | fp32 | 91.4 | 89.2 | 452.8 | 443.5 |
| springs | fp64 | 130.8 | 128.4 | 485.1 | 494.3 |
| springs | fp16 | 90.2 | 90.8 | 476.3 | 478.5 |
| springs | bf16 | 89.6 | 89.5 | 475.6 | 485.2 |
| pendulum | fp32 | 52.5 | 53.2 | 129.4 | 132.2 |
| pendulum | fp64 | 172.0 | 170.0 | 554.0 | 563.6 |
| pendulum | fp16 | 54.7 | 59.4 | 140.9 | 138.8 |
| pendulum | bf16 | 53.2 | 53.6 | 147.1 | 131.7 |

- Reduction sums the pointwise product of two 2048 × 256 arrays across columns.
- Matmul computes AᵀB for 16 pairs of 128 × 128 matrices.
- Solve uses 256 spring systems of size 16 with two right-hand sides each.
  The largest measured matrix condition number was 1.149 or less.
- Springs performs 12 fixed-point iterations of X ← B + AX, with A equal
  to negative time-step-squared times stiffness, on the same batch sizes.
- Pendulum performs 12 backward Euler fixed-point iterations of
  x ← b − a sin(x) for 131,072 independent scalar problems.

The strict GPU suite passed 711 tests with zero skips and recovered spring
stiffness 4.0. CPU validation passed 328 tests with 383 GPU skips.

### Gradient accuracy

All 40 translated outputs and **all 80 input gradients** matched the
corresponding compiled native arrays exactly for seed 53. Each comparison
uses a nonuniform random output cotangent. The table reports the largest
relative L2 errors against independent NumPy FP64 calculations across
workloads and consumers. The first three columns use the original problem.
The last two use FP64 calculations on inputs already rounded to the
benchmark dtypes, isolating arithmetic and gradient storage error.

| A storage | Value | Gradient A | Gradient B | Gradient A, rounded inputs | Gradient B, rounded inputs |
|---|---:|---:|---:|---:|---:|
| FP64 | 2.22e-16 | 1.68e-16 | 1.63e-16 | 1.68e-16 | 1.63e-16 |
| FP32 | 2.07e-7 | 2.06e-7 | 2.06e-7 | 2.03e-7 | 2.03e-7 |
| FP16 mixed | 2.62e-4 | 4.34e-4 | 2.64e-4 | 2.08e-4 | 2.03e-7 |
| BF16 mixed | 2.16e-3 | 3.56e-3 | 2.15e-3 | 1.66e-3 | 2.04e-7 |

FP32 and FP64 use one dtype throughout. Mixed cases store A and its
gradient in the indicated lower precision. They cast A to FP32 and use
FP32 for B, arithmetic, the cotangent and B's gradient. This measures
mixed storage with full FP32 computation. It does not measure reduced
precision tensor-core throughput. Keep sensitive parameters in FP32 or
FP64. Rounding coefficients can change the underlying system.

The FP64 references differentiate the actual 12 steps. For rounded inputs,
the worst relative difference between those reference gradients and the
converged implicit gradients was 4.46e-11. Convergence was checked with a
direct spring solve and Newton iteration for the pendulum. Other time
steps, ill-conditioned systems or longer rollouts need separate checks.

Run from the repository root with CUDA-enabled JAX and PyTorch installed.

```sh
PYTHONPATH=src:. XLA_PYTHON_CLIENT_PREALLOCATE=false python -m benchmarks.bench_physics physics.jsonl
```

See [the compiler guide](../docs/guide.md#compile-tensor-arithmetic-in-the-consumer)
for signature and solver constraints.

## Initial elementwise compilation on the RTX 5090

The strict RTX 5090 validation passed 692 tests with zero skips and
recovered stiffness 4.0. The CPU run passed 317 tests with 375 GPU skips.

Tested 30 December 2026 on one RTX 5090, driver 620.70.10, PyTorch
2.15.0+cu132, JAX 0.12.0.1 and Python 3.12.12. The initial profile was
taken at `716ff06`. Commit `c899dd9` compares the existing bridge and
the new opt-in paths in the same process. See the [usage and supported
operations](../docs/guide.md#compile-tensor-arithmetic-in-the-consumer).

The table reports **microseconds per synchronized forward and reverse
step**. The PyTorch source previously used CUDA graph replay in JAX.
The JAX source previously used DLPack and a PyTorch autograd wrapper.
Native means the same function written in the receiving framework, using
`jax.jit` or `torch.compile(fullgraph=True, dynamic=False)`. Lowered means
the consumer compiles the translated graph with the same settings.

| Source → consumer | Workload | Elements | Previous | Lowered | Native | Speedup over previous |
|---|---|---:|---:|---:|---:|---:|
| Torch → JAX | Sine product | 1,024 | 263.7 | 51.2 | 50.2 | 5.15× |
| Torch → JAX | Sine product | 1,048,576 | 267.8 | 55.4 | 54.4 | 4.83× |
| Torch → JAX | Oscillator | 1,024 | 536.0 | 53.1 | 55.3 | 10.10× |
| Torch → JAX | Oscillator | 1,048,576 | 1,204.5 | 62.9 | 56.3 | 19.14× |
| JAX → Torch | Sine product | 1,024 | 568.0 | 139.0 | 128.8 | 4.09× |
| JAX → Torch | Sine product | 1,048,576 | 566.1 | 172.9 | 166.8 | 3.27× |
| JAX → Torch | Oscillator | 1,024 | 697.4 | 131.5 | 130.5 | 5.31× |
| JAX → Torch | Oscillator | 1,048,576 | 691.1 | 132.3 | 129.0 | 5.22× |

Each time is the median of 20 round means with 20 repetitions each.
Method order rotates and reverses between cycles. Lowering won every
paired round against the previous bridge. Its median latency ranged from
3.9% below to 11.8% above compiled native. Small differences around
parity can include timing noise. The measurements exclude the one-time
translation, compilation and warmup costs. They do not predict time to
first result, performance of arbitrary solvers or other devices.

### Where time went

Nsight Systems with CUDA graph node tracing recorded 415 kernels and eight
copies totaling 32 MiB per million-element oscillator call from JAX into
PyTorch. Lowering reduced that to two kernels and zero recorded copies.
In the reverse direction, both paths used two kernels. CPU profiling
showed repeated framework conversions on the original path. Lowering
removed the per-call DLPack exchange, and the recorded copies dropped from
64 four-byte transfers to zero. Across all eight cases the optimized
kernel counts matched the native controls. The profiler ran separately
from timing. A second warmup revisits every shape to keep recompilation
out of the NVTX ranges.

### Accuracy and reproduction

In all eight FP32 cases the output and both input gradients were exactly
equal to the previous bridge and the compiled native implementation on
the seeded inputs. Maximum absolute error against FP64 was below 4.79e-7
for outputs and 2.80e-7 for gradients. The references and optional
comparison packages are described under [published bridge comparisons](#published-bridge-comparisons).
A separate 16-step nonlinear pendulum check used four batches of 65,536
new inputs per precision and consumer. Values and both gradients matched
the respective native compiler exactly. Against independent FP64 tangent
propagation, maximum absolute gradient errors were 9.35e-7 or less in
FP32 and 2.67e-15 or less in FP64.

Use the environment below with Nsight Systems and the project root on
`PYTHONPATH`. The profile command collects 30 synchronized steps per
range and writes separate CPU profiles for 60 more calls.

```bash
export PYTHONPATH="$PWD/src:$PWD"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python benchmarks/bench_interop.py compiled.jsonl --rounds 20 --reps 20
mkdir -p profile
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
  -o profile/trace python -m benchmarks.profile_interop profile --lowered
```

## RTX 5090 replay benchmarks

Measured on 30 December 2026, starting at `c0a81db` and testing `07c09fd`.
One NVIDIA GeForce RTX 5090, driver 620.70.10, Python 3.12.12, PyTorch
2.15.0+cu132, JAX 0.12.0.1, TensorFlow 2.21.0, Warp 1.19.0 and Newton
1.7.0. Times below are warmed FP32 milliseconds per forward and reverse
step. Lower is better. Compilation and capture costs are excluded.

The strict runner passed 681 tests with zero skips and recovered spring
stiffness 4.0. The separate CUDA sweeps matched native Warp exactly on
288 rollout comparisons through 16,384 steps. Maximum relative gradient
error against FP64 was 3.98e-6 or less. All 68 stream batches passed.
The precision sweep produced 118 native matches and eight BF16 cases
where the rounded matrix lost positive definiteness.

### Physics

| Workload | Native Warp graph | Hand-written graph | Gradbridge graph before | Gradbridge graph after |
|---|---:|---:|---:|---:|
| Newton contacts, 288 substeps | 4.208 | 4.251 | 4.330 | 3.734 |
| Projectile policy, 200 steps, batch 4096, Adam | — | 1.87 | 1.79 | 1.49 |

The native and hand-written columns are controls from the final run.
The two Gradbridge columns are separate runs. Newton uses the
[Newton differentiable ball scene](https://github.com/newton-physics/newton/blob/main/newton/examples/diffsim/example_diffsim_ball.py)
and the repository's cost-per-iteration procedure below. On 16 additional
randomized launches with changing cotangents, captured Gradbridge and
hand-written graphs matched native Warp values and gradients exactly.
Projectile training had identical checked parameter gradients and identical
300-step loss curves. The final eager Gradbridge path took 64.76 ms on
Newton and 15.52 ms on projectile training. The hand-written eager bridges
took 63.83 and 14.47 ms respectively.

To isolate the optimization, `python -m benchmarks.bench_graph_clear` alternates
the old per-array clears and the new single kernel in the same process. Each
number is the median of 12 round means of 40 synchronized rollouts. The fixed
seed here replaces the Newton loss and the projectile policy and optimizer.

| Simulation only | Gradient buffers | Individual clears | Batched clear | Latency reduction |
|---|---:|---:|---:|---:|
| Newton | 879 | 4.252 | 3.867 | 9.1% |
| Projectile | 402 | 1.610 | 1.311 | 18.6% |

### Published bridge comparisons

The PyTorch source ran in a jitted JAX consumer against
[wrap-torch2jax 0.9.1](https://github.com/rdyro/torch2jax) with first-order
VJP support. The JAX source ran in PyTorch against
[jax2torch 0.0.7](https://github.com/lucidrains/jax2torch). The latter
rejected the current DLPack API. The benchmark temporarily replaces its
two raw capsule conversions with object-protocol conversions, keeping the
published autograd wrapper and using a jitted JAX source. These are local
measurements of that adapted version.

| PyTorch → JAX | Elements | Native JIT | wrap-torch2jax | Gradbridge eager callback | Gradbridge replay |
|---|---:|---:|---:|---:|---:|
| Sine product | 1,024 | 0.054 | 0.307 | 0.406 | 0.262 |
| Sine product | 1,048,576 | 0.055 | 0.321 | 0.399 | 0.280 |
| Oscillator | 1,024 | 0.058 | 2.409 | 2.233 | 0.548 |
| Oscillator | 1,048,576 | 0.056 | 2.388 | 2.183 | 1.207 |

| JAX → PyTorch | Elements | Native eager | Native compiled | Adapted jax2torch | Gradbridge |
|---|---:|---:|---:|---:|---:|
| Sine product | 1,024 | 0.081 | 0.132 | 1.045 | 0.569 |
| Sine product | 1,048,576 | 0.085 | 0.139 | 1.040 | 0.574 |
| Oscillator | 1,024 | 1.387 | 0.160 | 0.958 | 0.706 |
| Oscillator | 1,048,576 | 1.429 | 0.135 | 1.010 | 0.708 |

Gradbridge replay accelerated the small PyTorch oscillator callback by
4.07×. The reverse direction uses the existing JAX adapter. Native JAX
and compiled PyTorch retained large advantages for the oscillator. The
same conclusion need not hold for more expensive solvers, other shapes,
cold calls, or multiple devices.

The same seeded FP32 inputs and cotangents were used for each comparison.
Both gradients and the output were checked against FP64 analytic derivatives
of the sine product or an independent matrix power for the 32-step symplectic
Euler oscillator. Maximum absolute errors for Gradbridge were 4.79e-7 for
values and 2.80e-7 for gradients. Replay matched eager callback results
exactly. Timing rotates method order over 12 rounds of 20 synchronized
evaluations and reports median round means. The separate default callback
matrix below has a different protocol and does not enable PyTorch replay.

From the repository root, use a CUDA compiler compatible with the installed
PyTorch build, Ninja, the framework dependencies and the two optional packages.

```bash
export PYTHONPATH="$PWD/src:$PWD"
export XLA_PYTHON_CLIENT_PREALLOCATE=false TF_FORCE_GPU_ALLOW_GROWTH=true
python -m pip install wrap-torch2jax==0.9.1 jax2torch==0.0.7
python benchmarks/bench_interop.py results.jsonl
python -m benchmarks.bench_graph_clear
```

## Earlier optimization measurements

The earlier optimization audit used an RTX 5090, PyTorch 2.10.0+cu128,
JAX 0.12.0.1, TensorFlow 2.21.0 and Warp 1.16.0. The
[environment and CPU/GPU validation](../docs/downstream.md#tested-environment) record the
full configuration and 505 passing tests with zero skips.

| Optimization | Baseline and scope | Recorded speedup |
|---|---|---:|
| Eager PyTorch inference without source backward-state recording | Same checked downstream inference workload, automatic evaluation vs forced residual recording | CPU 1.09–1.28×; GPU 1.07–1.20× |
| Native PyTorch callbacks from JAX | Same current derivative rules, native GPU buffers vs forced host fallback, 1,048,576 float32 elements, value + gradient | Scalar 5.69×; batched 19.61×; five-dimensional 40.48× |
| Native JAX→TensorFlow graph + XLA | Default device callback in `tf.function` vs export and whole-function XLA, 1,048,576 float32 elements, value + gradient | GPU 5.68× |

These comparisons measure different optimizations. They exclude warmup and check outputs
before timing; value-and-gradient benchmarks also check full gradients. Results are medians
of alternating rounds, with each GPU call synchronized. They do not establish a universal
speedup for all framework combinations or training workloads.

See [downstream inference tables and methodology](../docs/downstream.md#inference-performance)
and the [native-callback and graph audit](../docs/limitations-audit.md#measured-effect-of-removing-host-fallbacks)
for raw latencies, comparison contracts and optimized-program evidence of GPU fusion.
Reproduce from a source checkout with the downstream dependencies and CUDA-enabled
frameworks installed:

```bash
python benchmarks/bench_inference.py --markdown inference-cpu.md
python benchmarks/bench_inference.py --device cuda --markdown inference-gpu.md
python benchmarks/bench_jax_native.py --markdown native-callbacks.md
python benchmarks/bench_tf_native.py --markdown native-tf.md --hlo optimized.hlo
```

For multiple frameworks sharing a GPU, use `XLA_PYTHON_CLIENT_PREALLOCATE=false` and
`TF_FORCE_GPU_ALLOW_GROWTH=true`; the newer benchmark scripts set these defaults.

## Framework callback matrix

Measured on 2026-11-13 with the current checkout: NVIDIA GeForce RTX 5090,
PyTorch 2.10.0+cu128, JAX 0.12.0.1, TensorFlow 2.21.0, Warp 1.16.0,
Python 3.12.13; float32; median milliseconds per forward + backward.

The function is `F(x, y) = sin(x) * y`, with supplied output cotangents. The JAX consumer
is jitted; the TensorFlow consumer in this matrix uses eager `GradientTape` and materializes
the input gradient with `.numpy()` to synchronize. That transfer is included in its timings.
This matrix uses default callback paths, not optional native JAX→TensorFlow graph lowering.
The script warms up and synchronizes framework work, then reports median per-call latency.
Reproduce with CUDA-enabled frameworks:

```bash
python benchmarks/bench.py --markdown callback-results.md
```

### n = 1,000

| consumer | native | from numpy | from torch | from jax | from tf | from warp | hand-written |
|---|---|---|---|---|---|---|---|
| **torch** | 0.055 | 0.183 | 0.061 | 0.573 | 0.454 | 0.308 | warp: 0.320, jax: 1.232 |
| **jax** | 0.049 | 0.230 | 0.322 | 0.044 | 0.474 | 0.308 | — |
| **tf** | 0.256 | 0.767 | 0.750 | 1.234 | 0.264 | 0.836 | — |
| **warp** | 0.055 | 0.248 | 0.257 | 0.599 | 0.503 | 0.056 | — |

### n = 100,000

| consumer | native | from numpy | from torch | from jax | from tf | from warp | hand-written |
|---|---|---|---|---|---|---|---|
| **torch** | 0.060 | 0.654 | 0.059 | 0.578 | 0.471 | 0.316 | warp: 0.414, jax: 1.231 |
| **jax** | 0.050 | 0.491 | 0.333 | 0.044 | 0.482 | 0.314 | — |
| **tf** | 0.318 | 1.252 | 0.792 | 1.237 | 0.334 | 0.926 | — |
| **warp** | 0.057 | 0.668 | 0.221 | 0.609 | 0.516 | 0.058 | — |

### n = 10,000,000

| consumer | native | from numpy | from torch | from jax | from tf | from warp | hand-written |
|---|---|---|---|---|---|---|---|
| **torch** | 0.346 | 130.896 | 0.348 | 0.650 | 0.691 | 1.192 | warp: 1.212, jax: 1.292 |
| **jax** | 0.191 | 79.721 | 0.634 | 0.189 | 0.701 | 0.810 | — |
| **tf** | 5.823 | 136.410 | 7.059 | 7.541 | 6.592 | 7.459 | — |
| **warp** | 0.397 | 127.748 | 0.566 | 0.872 | 1.104 | 0.398 | — |

## Warp simulation and policy workloads

Measured on 2026-11-13 with the current code and the environment above, including
Newton 1.6.0.dev0. Each cell is median milliseconds per iteration, without / with CUDA graphs:

| Workload | Native Warp | Hand-written bridge | gradbridge |
|---|---:|---:|---:|
| Newton contact rollout, 288 substeps, forward + backward | 67.800 / 4.040 | 70.057 / 4.110 | 69.226 / 4.180 |
| PyTorch MLP through 200-step Warp projectile, batch 4096, including Adam update | — | 15.47 / 1.90 | 15.18 / 1.79 |

Newton uses `cost_per_iteration()` from
[newton_ball_torch.py](../examples/newton_ball_torch.py): three warmup iterations, then
30 timed iterations per approach, synchronized on CUDA. All six approaches produced
bit-identical input gradients. `capture=True` reduced the measured gradbridge iteration
by about 17×; the native and hand-written graph implementations have similar costs.

The projectile measurement runs
[train_policy_through_warp.py](../examples/train_policy_through_warp.py) for 300 Adam steps
per approach, discarding the first five timings. Each iteration is synchronized. All four
approaches produced bit-identical parameter gradients on the checked batch and identical
300-step training curves. This is a training measurement, separate from the inference and
callback microbenchmarks above.

Reproduce the Newton cost section directly, or run its full training example; the projectile
script prints its gradient checks, training curves and timing summary:

```bash
python -c "import runpy; print(runpy.run_path('examples/newton_ball_torch.py')['cost_per_iteration']())"
python examples/train_policy_through_warp.py
```
