# Validate on one RTX 5090

Use the complete source tree with the updated tests. Run from the directory
containing `validate_5090.py`. The script puts this checkout's `src` first on
the Python search path. It leaves your installed packages and driver alone.

## Environment

Use Linux with Python 3.12 and a C++ compiler for the native ops. On Windows,
use a CUDA-enabled WSL2 Linux distribution. The [previous Linux run](downstream.md)
lists the versions used on an RTX 5090. That run predates these changes.

Activate an environment with PyTorch built for Blackwell (e.g. cu128),
JAX with matching CUDA plugin and PJRT, GPU-enabled TensorFlow with Keras,
Warp and NumPy below 2.6. Check that the driver sees the card. If your
environment needs pytest or downstream libraries, install them before running.

```bash
nvidia-smi
g++ --version
python -m pip install -e '.[test,downstream]'
python -m pip check
```

The extras above install pytest, SciPy, torchdiffeq, Diffrax and Newton.
They cannot ensure CUDA support in each framework. Use an isolated environment
if you need to change framework versions. Close other GPU-heavy workloads.

## Run

```bash
python validate_5090.py
```

The default GPU index is 0. An existing `CUDA_VISIBLE_DEVICES` takes precedence.
For example, use `CUDA_VISIBLE_DEVICES=1 python validate_5090.py` if the
5090 is device 1. Use `--check-only` for just the four framework probes.
A full run repeats those probes automatically. First runs may spend time
compiling native ops, Warp kernels and Torch Inductor graphs.

1. The probe checks for one visible RTX 5090 (SM 12.0), executes small
   PyTorch, JAX, TensorFlow and Warp operations and reads the results back.
2. Pytest runs the entire CPU and GPU suite. Unexpected host copies and
   CUDA graph fallback warnings fail validation. The suite includes a
   deliberate failed capture that checks recovery. Skips, test errors,
   missing test modules and empty reports prevent a pass.
3. The CUDA spring fit checks the simulated position and stiffness gradient
   against the discrete closed-form solution at each optimization step.

Only **PASS** in `validation-results/5090-*/summary.json` means all stages
completed. **PREFLIGHT ONLY** confirms the environment check alone. A failed
run exits nonzero. An interrupted run can leave **INCOMPLETE**. Use
`--output /path/to/results` to change the parent directory. Each run gets
its own directory.

Read the log named by the summary's stage first. For a preflight failure,
check `driver.log` (when available), `packages.log` and `preflight.log`.
For test failures, see `pytest.log` and `junit.xml` if pytest finished.
For a simulation mismatch, see `spring.log`. Review paths and package names
before sharing logs. The script uploads nothing.

This checks correctness on one GPU. Benchmarks, multiple GPUs and other
driver or framework combinations need separate runs.

## What the numerical tests establish

The multiscale matrix in `tests/test_numerical_contracts.py` exercises
five sources (NumPy, PyTorch, JAX, TensorFlow and Warp) against five CPU
consumers and four GPU consumers in float32 and float64. NumPy executes
on the host by design. The GPU cases check device placement for the
consumer's values and gradients. There is no NumPy GPU consumer.

For the pair of outputs `(sin(x) * y, sum(x²))` and upstream weights
`(c, d)`, the independent reference is

```text
dx = c * cos(x) * y + 2 * d * x
dy = c * sin(x)
```

The reference uses the exact test inputs promoted to float64. Each result
must have the expected shape and dtype. The allowed absolute error per
element is `atol + rtol * abs(reference)`.

| Storage | atol | rtol |
| --- | ---: | ---: |
| float32 | 1e-6 | 1e-5 |
| float64 | 1e-11 | 1e-9 |

The adjoint test also checks `dot(Jv, w) = dot(v, Jᵀw)` through PyTorch
for every source with forward mode. It compares the forward derivative
to the analytic formula because two incorrect implementations can agree
with each other. Warp sources support reverse mode only. The separate
rollout tests check 512 simulation steps with shared state and repeated
backward calls. These tests do not establish a general error bound for
arbitrary simulations, low-precision solvers or other hardware.

### Reproduce the NumPy finite-difference sweep

The default numerical fallback for `sin` previously took steps spanning
multiple periods at large float32 inputs. Run this from an installed
checkout. The warning about the missing analytic VJP is expected.

```python
import numpy as np
import gradbridge as gb

for dtype in (np.float32, np.float64):
    x = np.linspace(-10000, 10000, 2001, dtype=dtype)
    f = gb.to_numpy(gb.from_numpy(np.sin))
    j = f.jvp(x, tangents=np.ones_like(x))
    g, = f.vjp(x, cotangents=np.ones_like(x))
    ref = np.cos(x.astype(np.float64))
    print(dtype, np.max(np.abs(j - ref)), np.max(np.abs(g - ref)))
```

On a Linux CPU with Python 3.12 and NumPy 2.5.5, the observed maximum
absolute errors were as follows. These measurements concern only this
grid, function and direction.

| Input | Forward (JVP) | Reverse (VJP) |
| --- | ---: | ---: |
| float32 | 1.223e-6 | 1.160e-5 |
| float64 | 1.480e-11 | 3.920e-11 |

Finite differences are approximations. Rounding of the output can erase
a real derivative even when input perturbations are representable.
For a new simulation, test several step sizes and directions against a
manufactured solution or an independently derived sensitivity. Supply
explicit derivative rules when accuracy matters. Inspect `gradcheck`'s
note to see whether it used finite differences on both sides.

### Conditioning, long rollouts and allocation lifetime

Run from the repository root with an editable install. Each command writes a
new JSON Lines file. Use a fresh directory for each revision. The strict GPU
runner covers the short regressions. These sweeps are separate experiments.

```bash
mkdir -p validation-results/stability
for device in cpu cuda; do
  for suite in precision rollout stress; do
    python -m benchmarks.stability "$suite" --device "$device" \
      --output "validation-results/stability/$device-$suite.jsonl"
  done
done
python -m benchmarks.stability streams --device cuda \
  --output validation-results/stability/cuda-streams.jsonl
```

An adjoint identity compares two implementations of the same linear map.
For example, multiplying both derivative rules by two still satisfies
`<Jv,w> = <v,Jᵀw>`. Compare each result with an independent derivative.
For the rotated solve, the exact solution is the manufactured input and the
gradient is `Q diag(1, κ) Qᵀ w`. The small eigenvalue magnifies perturbations
along its eigenvector by κ. Even a tiny residual can hide a large error there.

The precision sweep varies coefficient storage, arithmetic and transfer
dtypes independently. The storage reference uses quantized coefficients
with the original right-hand side. The rounded reference uses the actual
operands after input and arithmetic casts, solved in NumPy FP64 or summed
with `math.fsum`. The remaining error includes arithmetic and output casts.
The native comparison isolates any additional bridge discrepancy. Relative
errors use Euclidean norms and are null for a zero reference. Residuals use
`||Ax-b|| / (||A|| ||x|| + ||b||)`. Overflow and underflow flags check casts
to infinity and nonzero inputs or rounded references cast to zero.
A cancellation that sums to zero is recorded in the error metrics.
An indefinite or singular matrix is reported before solving. An `ok`
precision row means agreement with native execution, without an accuracy
guarantee for the chosen precision.

On one RTX 5090 with PyTorch 2.15.0 and Warp 1.19.0, the all-FP32 solve
at κ = 65536 had a normalized residual of 1.45e-8, relative solution error
1.87e-3 and relative gradient error 2.55e-3. The rounded condition number
was 65638.56. BF16 storage made the matrix indefinite at κ = 8192 and
65536 on both CPU and CUDA. Both lost the full reduction signal of 1.024
with FP32 storage and accumulation. Increasing accumulation precision
cannot recover coefficients already rounded away.

The rollout sweep compares native Warp and the PyTorch consumer with
`x² r^(2N)` and `2x w r^(2N)` in FP64. It checks 64, 512, 2048 and 4096
steps. The separate stress sweep checks 16384. Each uses a relative
tolerance of 5e-5 with zero absolute tolerance, and exact agreement with
native Warp. The first failing horizon refers to sampled horizons only.
CUDA graph runs count actual launches. CUDA graph replay and stream
tests require a GPU.

A producer-to-consumer wait orders the first read. The allocation must
also survive the last asynchronous read, including reads through a detached
alias. On two non-default torch streams the old Warp export produced
incorrect values and gradients under allocation pressure. A fresh process
reproduced mismatches in 101 of 260 batches including warmups. Ordering
Warp after the consumer on final view release gave zero in the repeat.
The test uses the original consuming stream for each alias. Callers moving
aliases to additional streams must order those uses themselves.

Compare allocated, reserved and peak bytes within each fixed configuration
after warmup. Allocated bytes track live torch tensors, reserved bytes
include reusable blocks, and device-wide free memory also reflects Warp,
other frameworks and other processes. A stable trace cannot exclude all
races or establish correctness on multiple GPUs.
