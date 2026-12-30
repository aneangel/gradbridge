"""Run central-difference diagnostics on the explicit CUDA pullbacks."""

import torch
import jax
import numpy as np

import gradbridge as gb


def check(case, fw, a, b):
    op = gb.solver_vjp(case, fw)
    if fw == "jax":
        op = jax.jit(op)

    def run(*args):
        if fw == "jax":
            return tuple(map(np.asarray, op(*args)))
        return tuple(t.cpu().numpy() for t in op(*(torch.tensor(x, device="cuda") for x in args)))

    def value(a, b):
        return run(a, b, np.zeros_like(b))[0]

    def pull(a, b, w):
        return run(a, b, w)[1:]

    fn = gb.from_numpy(value, vjp=pull, name=f"{fw}/{case}")
    report = gb.gradcheck(fn, a, b, eps=1e-5, rtol=1e-6, atol=1e-7)
    print(report, flush=True)
    return report.passed


def main():
    jax.config.update("jax_enable_x64", True)
    assert torch.cuda.is_available() and jax.default_backend() == "gpu"
    rng = np.random.default_rng(17)
    a = np.eye(6)[None, ::-1, :] + rng.normal(size=(1, 6, 6)) * 0.05
    bands = rng.uniform(-0.1, 0.1, (9, 3, 2))
    bands[:, 1] += 1
    cases = {
        "dense": (a, rng.normal(size=(1, 6, 2))),
        "tridiagonal": (bands, rng.normal(size=(9, 2, 2))),
        "chain": (rng.uniform(0.2, 0.6, size=(1, 16, 5)), rng.normal(size=(1, 16))),
    }
    results = [check(case, fw, *args) for fw in ("jax", "torch") for case, args in cases.items()]
    assert all(results)


if __name__ == "__main__":
    main()
