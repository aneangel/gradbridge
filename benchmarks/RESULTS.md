# gradbridge benchmarks

See the [tiled reduction and Warp comparisons](WARP_RESULTS.md) for updated 256-step measurements and external correctness checks.

## GPU-resident dense trajectories

The [resident interface](../docs/guide.md#keep-a-dense-trajectory-on-the-gpu)
returns the terminal state and gradients for A, the initial state and
all increments. The fixed matrix is reused throughout the trajectory
and the terminal cotangent is given. The local-step timings later on
this page compute different outputs and use different wait boundaries.

### Workload and accuracy

Each step solves A X[t] = S[t], then adds the increment to get S[t+1].
The adjoint solves Aᵀ V[t] = V[t+1] from the given terminal cotangent.
The CUDA kernel advances both recurrences at once. A separate compensated
reduction forms −Σ V[t] X[t]ᵀ. Two histories cost O(batch × steps × order)
in addition to matrices, gradients, inputs and temporary storage.
The order-64 kernel uses 128 threads per system, dropping to 64 for
batches of at least 512 with at least 64 steps. These are empirical
choices for the RTX 5090.

The standard matrix is A = 1.005 I + 0.012 R Rᵀ / n with Gaussian R.
The pivoted case exchanges the first two rows. The ill-conditioned case
sets A[0,0] to 10⁸. The growing case multiplies the standard matrix by
0.91, so its inverse amplifies the state. All use FP64 and two right-hand
sides. Each measured implementation checks all four outputs against a
separate SciPy pivoted LU reference with transpose solves, including
a per-system relative L2 check before timing and a grouped recheck after.
The tolerance is 2 × 10⁻¹². These problems are within FP64 range. Separate
GPU tests use exact expectations for cancellation, monitor range failures
and check rejection of singular inputs. LU agreement alone can miss
roundoff shared by the reference and the solver.

### Timing protocol

RTX 5090, driver 620.70.10, PyTorch 2.15.0+cu132 and JAX 0.12.0.1.
The native controls include an inverse, a Cholesky-derived inverse, two
triangular solves and an optimized inverse with a compiled step on PyTorch
or four-way unrolling on JAX. PyTorch also compiles blocks of 4 and 12
steps for short trajectories or 4, 8 and 16 otherwise. JAX also tests
8, 16 and 32 steps of scan unrolling with batch-major and time-major
contractions. Symmetric matrices allow a shared multiply. The pivoted
family uses separate transpose multiplies and excludes Cholesky.
All PyTorch variants use CUDA graph replay. All JAX variants use JIT.

Each cell uses 44 rotating paired rounds, each with two submissions,
one completion wait and division by two. Both submissions are retained.
Native time is the lowest native median for each workload and mode.
Ratios divide native time by Gradbridge time. Intervals use 4,000 paired
bootstrap samples with native selection repeated in each draw. They
measure variation within one run on one device. The two latency columns
include preparing from a device matrix. Reuse starts with prepared factors.
Compilation, initial graph capture, transfers, reference checks and the
optional history diagnostics are excluded. Pivot checks, compensation
and device-side solver selection are included.

| Family | Seed | Framework | Batch × order × steps | Native µs | GB µs | With preparation [95%] | Reuse [95%] |
|---|---|---|---|---:|---:|---:|---:|
| standard | 2243 | jax | 256 × 32 × 12 | 241.2 | 189.6 | 1.272 [1.242, 1.299] | 0.786 [0.763, 0.797] |
| standard | 2243 | torch | 256 × 32 × 12 | 358.4 | 146.6 | 2.444 [2.442, 2.447] | 1.828 [1.825, 1.831] |
| standard | 2243 | jax | 128 × 64 × 12 | 480.1 | 298.5 | 1.608 [1.582, 1.614] | 0.748 [0.726, 0.752] |
| standard | 2243 | torch | 128 × 64 × 12 | 675.0 | 260.2 | 2.595 [2.589, 2.604] | 2.131 [2.124, 2.132] |
| standard | 2243 | jax | 64 × 128 × 12 | 1133.9 | 949.5 | 1.194 [1.181, 1.202] | 0.567 [0.556, 0.574] |
| standard | 2243 | torch | 64 × 128 × 12 | 1628.4 | 894.7 | 1.820 [1.743, 1.874] | 1.745 [1.742, 1.753] |
| standard | 2243 | jax | 32 × 64 × 64 | 599.6 | 561.6 | 1.068 [1.049, 1.090] | 0.746 [0.732, 0.754] |
| standard | 2243 | torch | 32 × 64 × 64 | 1232.9 | 506.6 | 2.434 [2.160, 2.437] | 2.371 [2.369, 2.372] |
| standard | 2243 | jax | 128 × 64 × 64 | 985.1 | 1051.5 | 0.937 [0.922, 0.944] | 0.691 [0.674, 0.698] |
| standard | 2243 | torch | 128 × 64 × 64 | 2284.0 | 995.7 | 2.294 [2.170, 2.340] | 2.171 [1.985, 2.205] |
| standard | 2243 | jax | 512 × 64 × 64 | 3119.8 | 3935.8 | 0.793 [0.767, 0.822] | 0.528 [0.516, 0.562] |
| standard | 2243 | torch | 512 × 64 × 64 | 8614.3 | 3912.8 | 2.202 [2.134, 2.263] | 2.117 [2.008, 2.200] |
| standard | 2243 | jax | 32 × 64 × 256 | 1472.5 | 1927.0 | 0.764 [0.737, 0.803] | 0.684 [0.664, 0.708] |
| standard | 2243 | torch | 32 × 64 × 256 | 4589.5 | 1932.6 | 2.375 [2.238, 2.482] | 2.541 [2.312, 2.547] |
| standard | 3457 | jax | 256 × 32 × 12 | 240.5 | 184.3 | 1.305 [1.288, 1.312] | 0.770 [0.761, 0.773] |
| standard | 3457 | torch | 256 × 32 × 12 | 359.9 | 147.2 | 2.445 [2.440, 2.447] | 1.827 [1.825, 1.829] |
| standard | 3457 | jax | 128 × 64 × 12 | 482.5 | 301.1 | 1.602 [1.589, 1.612] | 0.752 [0.740, 0.755] |
| standard | 3457 | torch | 128 × 64 × 12 | 677.0 | 261.1 | 2.593 [2.580, 2.605] | 2.136 [2.131, 2.137] |
| standard | 3457 | jax | 64 × 128 × 12 | 1134.3 | 947.8 | 1.197 [1.187, 1.202] | 0.555 [0.540, 0.567] |
| standard | 3457 | torch | 64 × 128 × 12 | 1569.5 | 899.0 | 1.746 [1.683, 1.842] | 1.746 [1.744, 1.757] |
| standard | 3457 | jax | 32 × 64 × 64 | 567.1 | 553.2 | 1.025 [1.017, 1.034] | 0.681 [0.677, 0.684] |
| standard | 3457 | torch | 32 × 64 × 64 | 1301.7 | 508.5 | 2.560 [2.432, 2.601] | 2.369 [2.364, 2.372] |
| standard | 3457 | jax | 128 × 64 × 64 | 994.6 | 1053.8 | 0.944 [0.916, 0.949] | 0.700 [0.680, 0.712] |
| standard | 3457 | torch | 128 × 64 × 64 | 2291.2 | 1028.9 | 2.227 [2.154, 2.330] | 2.033 [1.919, 2.177] |
| standard | 3457 | jax | 512 × 64 × 64 | 3283.1 | 3982.4 | 0.824 [0.767, 0.844] | 0.552 [0.526, 0.578] |
| standard | 3457 | torch | 512 × 64 × 64 | 8490.8 | 4000.7 | 2.122 [2.057, 2.224] | 2.110 [2.050, 2.213] |
| standard | 3457 | jax | 32 × 64 × 256 | 1335.6 | 1833.3 | 0.729 [0.677, 0.735] | 0.627 [0.621, 0.632] |
| standard | 3457 | torch | 32 × 64 × 256 | 4471.2 | 1882.5 | 2.375 [2.256, 2.467] | 2.406 [2.198, 2.459] |
| growing | 2243 | jax | 32 × 32 × 12 | 171.1 | 94.4 | 1.812 [1.784, 1.826] | 1.128 [1.110, 1.159] |
| ill | 2243 | jax | 32 × 32 × 12 | 174.2 | 272.6 | 0.639 [0.634, 0.643] | 0.420 [0.413, 0.425] |
| pivoted | 2243 | jax | 32 × 32 × 12 | 192.2 | 258.1 | 0.745 [0.732, 0.747] | 0.517 [0.505, 0.521] |
| growing | 2243 | torch | 32 × 32 × 12 | 226.8 | 59.0 | 3.842 [3.830, 3.863] | 3.064 [3.060, 3.092] |
| ill | 2243 | torch | 32 × 32 × 12 | 226.5 | 234.2 | 0.967 [0.965, 0.969] | 0.696 [0.687, 0.704] |
| pivoted | 2243 | torch | 32 × 32 × 12 | 325.1 | 221.4 | 1.468 [1.466, 1.469] | 1.252 [1.252, 1.253] |

### Kernel changes

The reduction loads both RHS values together and unrolls four time
steps. It chooses the larger operand by magnitude before calculating
the rounding correction. The order of summation, residuals of both
products and rescaling for overflowing products are preserved.

A warp selects the largest absolute LU pivot, breaking ties by the
lowest row index. Orders 32 and 64 use a shared-memory panel. Order
128 uses the output buffer. Factorization saves the final permutation
once. Separate warps advance the two primal and two transpose RHS
columns, gathering primal inputs and scattering adjoints. The smaller
two-warp launch processes a second column per warp.

CUDA event measurements isolated each stage on one stream. The table
shows median microseconds from 15 paired rounds of three launches,
after three warm-up rounds. Each row compares the previous compensated
implementation with the optimized kernels on identical inputs. These
isolated timings exclude framework work. They cannot be added to the
end-to-end results.

| Kernel | Batch × order × steps | Previous µs | Optimized µs |
|---|---|---:|---:|
| Matrix gradient | 128 × 64 × 64 | 870.25 | 694.39 |
| Matrix gradient | 512 × 64 × 64 | 3464.20 | 2810.29 |
| Matrix gradient | 32 × 64 × 256 | 1120.50 | 853.79 |
| Pivoted factorization | 32 × 32 × 12 | 59.36 | 38.83 |
| Pivoted factorization | 32 × 64 × 12 | 239.32 | 112.39 |
| Pivoted factorization | 16 × 128 × 12 | 1813.97 | 1115.52 |
| Pivoted trajectory | 32 × 32 × 12 | 344.46 | 159.01 |
| Pivoted trajectory | 32 × 64 × 12 | 935.24 | 477.80 |
| Pivoted trajectory | 16 × 128 × 12 | 3266.92 | 1911.30 |

Primal and adjoint histories, final states and matrix gradients agreed
exactly across the eight profiled workloads. The tests also cover cyclic
permutations with tied pivots and an exact dyadic reference.

### Results and limits

On 30 December 2026 Gradbridge beat the fastest tested PyTorch controls
on all 14 standard comparisons, by 1.75–2.59× with preparation and
1.75–2.54× with reuse. With preparation it beat JAX in eight of 14
cases, covering the 12-step runs and batch 32 at order 64 over 64 steps.
Native JAX led the other six and all 14 standard reuse comparisons.
Gradbridge beat both native controls on the growing family and PyTorch
on the pivoted family. Both frameworks led on the ill-conditioned case.

Compared with the previous compensated implementation, the median
speedup across 28 standard rows was 1.12× with preparation and 1.15×
with reuse. The pivoted family improved by 1.83–1.95× with preparation
and the ill-conditioned family by 1.77–1.90×. These compare separate
runs, so the within-run intervals above do not apply to those changes.
Preparation-inclusive throughput peaked at 20.95 million system steps/s
for order 32, batch 256 and 12 steps. For order 64 over 64 steps,
the peak rose from 6.99 to 8.37 million system steps/s. Each rate counts
batch × steps per trajectory including the pullback.

The 34 rows contain 27,280 timed groups. The largest per-system relative
L2 error among Gradbridge outputs was 9.77 × 10⁻¹⁴ on standard inputs
and at most 5.42 × 10⁻¹⁵ on the three additional families. The saved
grouped error metrics for Gradbridge matched the previous run in every
case. These measurements cover fixed matrices, a known terminal
cotangent and the tested compilation settings on one device.

### Diagnostics and GPU residency

An additional seed-2243 check alternated 32 timed single submissions per
mode with preparation. Enabling diagnostics left all four outputs
bitwise unchanged. The largest per-system relative solve residual was
2.61 × 10⁻¹⁵ or less. The extra matrix products and reductions add cost.

| Framework | Batch × order × steps | Default µs | With diagnostics µs |
|---|---|---:|---:|
| PyTorch | 128 × 64 × 64 | 1007.5 | 1460.7 |
| JAX | 128 × 64 × 64 | 1094.9 | 1688.5 |
| PyTorch | 32 × 64 × 256 | 1790.9 | 2222.2 |
| JAX | 32 × 64 × 256 | 1858.0 | 2167.9 |

Nsight Systems recorded 16 warmed host submission ranges at
128 × 64 × 12, covering standard inputs and a mixed batch with
half the matrices on pivoted LU. The two frameworks each ran with
and without diagnostics. Each range contained one graph launch, zero
host synchronization calls and zero observed copies. JAX still
scheduled stream dependencies and host callbacks. The application
waited outside the markers. Compute Sanitizer memcheck reported zero
errors on the separate PyTorch graph replay test. The largest scaled
complex-step discrepancy on nine replay checks was 2.04 × 10⁻¹⁴.
Racecheck reported zero hazards for the LU fallback at orders 32, 64
and 128 on mixed inputs. The strict suite
passed 759 tests and the spring example recovered stiffness 4.0.

### Reproduction

```sh
export PYTHONPATH=src:. XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=2
for seed in 2243 3457; do
    python -m benchmarks.bench_resident "run$seed.jsonl" --seed "$seed" --rounds 44
done
for family in pivoted ill growing; do
    python -m benchmarks.bench_resident "$family.jsonl" --seed 2243 --rounds 44 --family "$family" --cases 32x32x12
done
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --export=sqlite -o trace python -m benchmarks.profile_resident
python validate_5090.py
```

## Dense CUDA timings including setup

On the RTX 5090, Gradbridge reduced total time for all 12 PyTorch
comparisons by a factor of 1.29–1.73. The 95% intervals for these
speedups were all above 1. With JAX, Gradbridge had the lower total
median in 7 of 12 comparisons. Three intervals favored Gradbridge,
four favored native JAX and five included parity. Native JAX was faster
at order 32 and had the lower median for every warm step measurement.
For a long simulation with fixed matrices the step cost matters more
than the one-time planning advantage.

The planner uses symmetric elimination in FP64 for qualifying fixed
batches. It checks symmetry and diagonal dominance during inversion
and discards the result if the batch fails inspection. Torch applies
the inverse to four columns and computes the pullback in one kernel.
JAX uses an XLA matrix product and a rank-two update. See the
[planner guide](../docs/guide.md#choose-precision-and-a-dense-solver)
for supported sizes, precision selection and fallbacks.

### Comparison protocol

Measurements were taken on 30 December 2026 with driver 620.70.10,
PyTorch 2.15.0+cu132, JAX 0.12.0.1 and highest matmul precision.
Each batch contains 256, 128 or 64 matrices at orders 32, 64 or 128
respectively. The matrices are symmetric positive definite and fixed
over 12 steps. The two-column cotangent W is known before each solve.
Each step returns X, the full matrix gradient −V Xᵀ, the RHS gradient V
and the next state X + 0.002 times a fixed load. These are local VJPs.

We time six native controls with the same inputs and outputs. Two
combine the state and adjoint in a pivoted LU or Cholesky solve.
Four precompute an inverse in FP64 via LU or Cholesky, then use either
a matrix product or two explicit outer products for the gradient.
The inverse paths multiply in FP64 and round X and V to the requested
I/O precision before computing the gradient. The controls know the
matrix structure in advance. The planner checks it at runtime.
Each comparison uses the fastest measured native median for that metric.

The total is a directly timed preparation from A plus 12 steps. This
includes rebuilding the Gradbridge plan and all host checks. Step time
uses an already prepared snapshot. Both modes synchronize every step.
JAX jit and Torch full-graph compilation, initial library builds and
warmup are excluded. Each seed uses 56 paired rounds with rotating and
reversing method order and alternating timing modes. Intervals are the
2.5th and 97.5th percentiles of 4,000 paired bootstrap samples,
reselecting the best native control within each draw. They describe
variation within the run on one GPU. Ratios above 1 favor Gradbridge.

| Seed | Order | I/O | Framework | Native µs/step | GB µs/step | Native total µs | GB total µs | Total speedup [95% interval] |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 761 | 32 | FP32 | JAX | 56.8 | 57.5 | 827.6 | 947.9 | 0.873 [0.849, 0.886] |
| 761 | 32 | FP32 | Torch | 49.8 | 39.7 | 827.8 | 643.4 | 1.286 [1.205, 1.324] |
| 761 | 32 | FP64 | JAX | 56.8 | 62.2 | 815.6 | 980.9 | 0.832 [0.798, 0.874] |
| 761 | 32 | FP64 | Torch | 49.2 | 39.3 | 815.3 | 608.3 | 1.340 [1.258, 1.365] |
| 761 | 64 | FP32 | JAX | 74.1 | 75.3 | 1207.0 | 1158.3 | 1.042 [1.018, 1.054] |
| 761 | 64 | FP32 | Torch | 63.6 | 43.9 | 1153.7 | 711.1 | 1.622 [1.527, 1.641] |
| 761 | 64 | FP64 | JAX | 76.1 | 76.9 | 1226.4 | 1218.0 | 1.007 [0.982, 1.028] |
| 761 | 64 | FP64 | Torch | 63.2 | 40.6 | 1150.0 | 665.0 | 1.729 [1.665, 1.749] |
| 761 | 128 | FP32 | JAX | 83.0 | 84.5 | 1813.6 | 1753.7 | 1.034 [1.005, 1.066] |
| 761 | 128 | FP32 | Torch | 90.5 | 74.8 | 1975.8 | 1495.1 | 1.321 [1.307, 1.345] |
| 761 | 128 | FP64 | JAX | 88.0 | 90.1 | 1878.5 | 1791.6 | 1.049 [1.007, 1.075] |
| 761 | 128 | FP64 | Torch | 91.8 | 63.1 | 1987.9 | 1336.0 | 1.488 [1.463, 1.501] |
| 1321 | 32 | FP32 | JAX | 56.1 | 57.6 | 820.8 | 935.6 | 0.877 [0.855, 0.892] |
| 1321 | 32 | FP32 | Torch | 47.9 | 39.6 | 802.4 | 619.7 | 1.295 [1.274, 1.309] |
| 1321 | 32 | FP64 | JAX | 57.8 | 60.1 | 840.5 | 948.5 | 0.886 [0.848, 0.904] |
| 1321 | 32 | FP64 | Torch | 47.6 | 36.8 | 788.2 | 595.2 | 1.324 [1.275, 1.344] |
| 1321 | 64 | FP32 | JAX | 74.2 | 75.2 | 1207.7 | 1173.3 | 1.029 [0.995, 1.046] |
| 1321 | 64 | FP32 | Torch | 61.5 | 42.7 | 1134.5 | 705.5 | 1.608 [1.522, 1.632] |
| 1321 | 64 | FP64 | JAX | 76.7 | 77.7 | 1247.7 | 1261.9 | 0.989 [0.961, 1.032] |
| 1321 | 64 | FP64 | Torch | 61.5 | 39.7 | 1132.5 | 661.5 | 1.712 [1.678, 1.749] |
| 1321 | 128 | FP32 | JAX | 84.2 | 86.0 | 1812.0 | 1786.3 | 1.014 [0.996, 1.048] |
| 1321 | 128 | FP32 | Torch | 88.7 | 74.1 | 1958.1 | 1498.2 | 1.307 [1.290, 1.331] |
| 1321 | 128 | FP64 | JAX | 87.7 | 92.6 | 1867.7 | 1794.2 | 1.041 [0.986, 1.068] |
| 1321 | 128 | FP64 | Torch | 89.4 | 63.1 | 1966.0 | 1332.8 | 1.475 [1.429, 1.491] |

### Synchronized component profile

Median microseconds over 20 warm calls at seed 421. Planning includes inspection and preparation. Apply includes X, dA and dB alone. These isolated timings exclude the state update and should not be added to estimate total latency.

| Order | I/O | Framework | Plan before | Plan after | Apply before | Apply after |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 128 | FP32 | JAX | 1243.9 | 681.0 | 90.0 | 80.0 |
| 128 | FP32 | Torch | 1007.1 | 531.0 | 96.2 | 70.8 |
| 128 | FP64 | JAX | 1168.9 | 677.0 | 90.0 | 81.5 |
| 128 | FP64 | Torch | 999.2 | 521.5 | 120.8 | 59.2 |
| 64 | FP32 | JAX | 633.3 | 234.4 | 74.5 | 82.2 |
| 64 | FP32 | Torch | 469.6 | 129.2 | 67.6 | 40.3 |
| 64 | FP64 | JAX | 583.2 | 239.8 | 77.3 | 80.6 |
| 64 | FP64 | Torch | 461.2 | 120.9 | 76.6 | 36.5 |
| 32 | FP32 | JAX | 419.3 | 178.6 | 53.3 | 53.4 |
| 32 | FP32 | Torch | 223.7 | 80.8 | 42.1 | 36.8 |
| 32 | FP64 | JAX | 362.2 | 180.9 | 72.9 | 48.3 |
| 32 | FP64 | Torch | 231.7 | 70.8 | 46.0 | 34.0 |

### Accuracy checks

The worst local relative L2 errors across state, solution and both
gradient groups were 2.04e-7 for FP32 and 6.17e-15 for FP64, below
the unchanged 5e-6 and 2e-12 limits. All six native variants and
Gradbridge were checked at every step against independent NumPy solves,
with and without rebuilding the factors.

The 32 conditioning cases had worst relative error 5.10e-8 against
the represented problem. As before, promoting an already rounded matrix
cannot undo storage error. For the 90 terminal checks at 12, 64 and
256 steps, maximum projected gradient errors were 1.15e-5 with local
FP32 settings, 5.85e-7 with conservative promotion and 1.01e-13 in
FP64. The conservative policy used FP64 outputs in 22 of 30 cases.
Use that policy when differentiating entire trajectories. These
timings measure local pullbacks only. The full validation run passed
741 tests without skips and recovered spring stiffness 4.0.

### Reproduction

```sh
export PYTHONPATH=src:. XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m benchmarks.profile_dense > profile.jsonl
for seed in 761 1321; do
    python -m benchmarks.bench_dynamics "run$seed.jsonl" --cases dense32 dense64 dense128 --rounds 56 --seed "$seed"
done
python -m benchmarks.check_condition condition.jsonl
python -m benchmarks.check_horizon horizon.jsonl
python validate_5090.py
```

## Earlier adaptive dense solves and native controls

This section records the previous planner and three native controls.
Its dense setup-inclusive comparisons were estimates. The newer dense
comparison above times planning and execution together.

These working-tree results use one GeForce RTX 5090, driver 620.70.10,
PyTorch 2.15.0+cu132 and JAX 0.12.0.1. See the
[planner guide](../docs/guide.md#choose-precision-and-a-dense-solver).
The earlier 40/40 result below used two separate native solves.
The new comparisons supersede it for symmetric systems.

### What was timed

The test matrices are fixed and symmetric positive definite. W is known
before solving for X. We compare three compiled native implementations
on the same inputs. Each computes X and V together using [B, W], then
forms the full dA = −V Xᵀ and returns dB = V. The controls use pivoted LU,
Cholesky, or a precomputed FP64 inverse applied in FP64. The inverse
path rounds the solutions to the requested output precision before the
outer product. It trades setup and memory for faster repeated application.
It is included for these well-conditioned inputs only. Gradbridge can
select the same native implementation. The FP32 label describes the
input and output dtype, which can differ from internal arithmetic.

Each row uses 40 paired rounds of 12 synchronized steps in rotating,
reversing order. Compilation, warmup and initial setup are excluded from
step time. JAX uses jit and Torch uses fullgraph compilation with static
shapes. Both use highest matmul precision. Each step updates state and
computes local first derivatives. The long-horizon tests below separately
check terminal gradients. For the native comparison we take the smallest
median, repeating that selection in each of 4,000 paired bootstrap samples.
The 95% percentile intervals quantify within-run variability on this GPU.
They do not account for machine-to-machine variation. For setup-inclusive
comparisons we minimize warm median setup plus 12 times the median step
time separately. Setup includes inspection and precision selection for
Gradbridge. The native controls already know the structure of A.

On 30 December 2026 the planner beat the fastest measured dense native
control in 5 of 24 warm comparisons across seeds 421 and 997. Four wins
remained after setup, all in PyTorch at order 32. Four dense timing
intervals favored Gradbridge, six favored native and 14 included parity.
The precomputed inverse was the fastest native control for every dense
step. For the same workloads the new planner was 2.41–4.24× faster at
order 128 and 1.13–2.18× faster at order 64 than the original Gradbridge
fused LU path, measured alongside it. At order 32 that ratio ranged from
0.89 to 1.46. These ratios exclude setup.

All 16 tridiagonal and chain comparisons favored Gradbridge, including
their paired intervals. These workloads retain the compiled native
parallel cyclic reduction and explicit chain pullback baselines described
below. They cover one sparse structure and one 16-link planar model.
Worst relative L2 errors over local states, solutions and derivative
groups were 1.38e-6 for FP32 and 4.38e-15 for FP64. The strict suite
passed 739 tests with no skips and recovered spring stiffness 4.0.

### Local step time

Median microseconds per step at seed 421. Native is the fastest of the measured native controls for each framework and precision.

| Workload | I/O | Native JAX | GB JAX | Native Torch | GB Torch |
| --- | --- | ---: | ---: | ---: | ---: |
| Dense 32 | FP32 | 57.0 | 59.5 | 64.7 | 51.4 |
| Dense 32 | FP64 | 81.9 | 78.8 | 59.0 | 55.8 |
| Dense 64 | FP32 | 75.1 | 75.7 | 68.3 | 75.2 |
| Dense 64 | FP64 | 85.5 | 89.5 | 78.9 | 86.2 |
| Dense 128 | FP32 | 85.9 | 89.4 | 97.2 | 102.9 |
| Dense 128 | FP64 | 98.5 | 100.0 | 121.8 | 128.6 |
| Tridiagonal | FP32 | 115.7 | 59.4 | 66.5 | 44.6 |
| Tridiagonal | FP64 | 214.0 | 104.2 | 108.9 | 68.6 |
| Chain | FP32 | 117.7 | 57.9 | 146.8 | 41.9 |
| Chain | FP64 | 239.8 | 131.9 | 196.8 | 90.6 |

### Speedup and timing uncertainty

Native time divided by Gradbridge time. Values above 1 favor Gradbridge. Brackets give paired 95% intervals. The last columns include one warm setup and 12 steps.

| Seed | Case | I/O | JAX | Torch | JAX incl. setup | Torch incl. setup |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 421 | Dense 32 | FP32 | 0.96 [0.93, 1.01] | 1.26 [1.24, 1.40] | 0.75 | 1.19 |
| 421 | Dense 32 | FP64 | 1.04 [1.00, 1.10] | 1.06 [1.04, 1.17] | 0.88 | 1.05 |
| 421 | Dense 64 | FP32 | 0.99 [0.98, 1.02] | 0.91 [0.90, 1.01] | 0.85 | 0.87 |
| 421 | Dense 64 | FP64 | 0.95 [0.94, 1.01] | 0.92 [0.91, 0.98] | 0.85 | 0.88 |
| 421 | Dense 128 | FP32 | 0.96 [0.94, 0.98] | 0.94 [0.93, 1.00] | 0.88 | 0.93 |
| 421 | Dense 128 | FP64 | 0.99 [0.96, 1.01] | 0.95 [0.93, 0.98] | 0.91 | 0.93 |
| 421 | Tridiagonal | FP32 | 1.95 [1.85, 2.00] | 1.49 [1.43, 1.67] | 1.92 | 1.48 |
| 421 | Tridiagonal | FP64 | 2.05 [2.02, 2.08] | 1.59 [1.57, 1.68] | 2.11 | 1.67 |
| 421 | Chain | FP32 | 2.03 [1.97, 2.09] | 3.50 [3.38, 3.75] | 2.03 | 3.50 |
| 421 | Chain | FP64 | 1.82 [1.72, 1.88] | 2.17 [2.15, 2.25] | 1.82 | 2.17 |
| 997 | Dense 32 | FP32 | 0.95 [0.90, 0.97] | 1.24 [1.22, 1.36] | 0.74 | 1.18 |
| 997 | Dense 32 | FP64 | 0.99 [0.96, 1.05] | 1.07 [1.05, 1.16] | 0.85 | 1.04 |
| 997 | Dense 64 | FP32 | 1.00 [0.98, 1.02] | 0.95 [0.90, 1.01] | 0.82 | 0.90 |
| 997 | Dense 64 | FP64 | 0.98 [0.95, 1.01] | 0.93 [0.91, 1.01] | 0.86 | 0.89 |
| 997 | Dense 128 | FP32 | 0.95 [0.91, 0.98] | 0.94 [0.94, 0.98] | 0.85 | 0.93 |
| 997 | Dense 128 | FP64 | 0.92 [0.85, 1.02] | 0.95 [0.94, 1.00] | 0.88 | 0.95 |
| 997 | Tridiagonal | FP32 | 2.04 [1.92, 2.08] | 1.57 [1.44, 1.67] | 2.00 | 1.55 |
| 997 | Tridiagonal | FP64 | 2.00 [1.98, 2.04] | 1.58 [1.56, 1.67] | 2.06 | 1.65 |
| 997 | Chain | FP32 | 1.92 [1.88, 2.00] | 3.47 [3.40, 3.81] | 1.92 | 3.47 |
| 997 | Chain | FP64 | 1.81 [1.78, 1.88] | 2.16 [2.13, 2.18] | 1.81 | 2.16 |

### Precision and terminal gradients

The condition sweep uses four 64 × 64 matrices per batch, two consumers,
FP64, FP32, FP16 and BF16 coefficient storage and four target condition
numbers from 1.3 to one million. Across 32 cases the worst relative L2
error for a solution or gradient against FP64 on represented inputs was
4.78e-8. For FP32 storage at one million, the unpromoted matrix gradient
had 4.28e-3 error against the represented problem. FP64 promotion reduced
it to 1.14e-11. Relative to the matrix before FP32 storage the error was
still 1.61e-3. Some FP16 and BF16 matrices became indefinite. The planner
then solves the represented general system. Use the original FP64 matrix
when its small eigenvalues matter.

The terminal checks compose explicit pullbacks backwards through 12, 64
and 256 steps in each framework. Cases include positive-definite systems
of orders 64 and 128, a nonsymmetric pivoted system of order 32, a
137-row tridiagonal system and a 16-link chain. A separate CPU complex-step
calculation checks eight random directions in each input group at
step size 1e-20. Gradient error is relative L2 across those projections.
Loss error is normalized by the larger of 1 and absolute reference loss.

| Inputs and policy | Runs | FP64 outputs | Worst loss error | Worst gradient error |
|---|---:|---:|---:|---:|
| FP32, local policy | 30 | 0 | 1.39e-5 | 1.15e-5 |
| FP32, conservative rollout | 30 | 22 | 7.65e-7 | 5.85e-7 |
| FP64 | 30 | 30 | 5.02e-14 | 8.87e-14 |

For conservative rollouts the dense planner uses the full horizon and
a condition limit of 8. The diagnostic explicitly promotes tridiagonal
trajectories longer than 32 steps. The chain stays in its input dtype.
The largest errors for unguarded FP32 exceed the local tolerance.
The conservative and FP64 cases enforce 5e-6 for FP32 outputs and 2e-12
for FP64 outputs. These are sampled first-order checks. They do not
certify higher derivatives or every input component.

```sh
export PYTHONPATH=src:. XLA_PYTHON_CLIENT_PREALLOCATE=false
python -m benchmarks.bench_dynamics run421.jsonl --rounds 40 --seed 421
python -m benchmarks.bench_dynamics run997.jsonl --rounds 40 --seed 997
python -m benchmarks.check_condition condition.jsonl
python -m benchmarks.check_horizon horizon.jsonl
python validate_5090.py
```

## Recurrent CUDA solvers and independent comparisons

Historical comparison at revision `33a7887`. Use that checkout for the original two-solve timings and commands.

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
| FP32 | 6.34e-8 | 9.61e-8 | 6.29e-8 | 1.02e-7 |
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
| BF16 mixed | 2.16e-3 | 3.56e-3 | 2.15e-3 | 1.67e-3 | 2.04e-7 |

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
