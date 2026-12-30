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
