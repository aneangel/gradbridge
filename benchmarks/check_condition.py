"""Separate coefficient storage error from arithmetic error for adaptive dense solves."""

import argparse
import json
from pathlib import Path

import torch
import jax
import numpy as np

import gradbridge as gb
from benchmarks.bench_dynamics import reference
from benchmarks.bench_physics import host, relative


def errors(outputs, targets):
    return {key: relative(t, ref) for key, t, ref in zip(("x", "da", "db"), outputs, targets, strict=True)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=911)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    torch.set_float32_matmul_precision("highest")
    assert jax.default_backend() == "gpu" and torch.cuda.is_available()
    rng = np.random.default_rng(args.seed)
    q = np.linalg.qr(rng.normal(size=(4, 64, 64)))[0]
    b, w = rng.normal(size=(2, 4, 64, 2)).astype("f4")
    with args.output.open("x") as out:
        for kappa in (1.3, 100, 10000, 1000000):
            a = (q * np.geomspace(1, 1 / kappa, 64)) @ q.swapaxes(-1, -2)
            a = (a + a.swapaxes(-1, -2)) / 2
            original = reference("dense", a, b.astype(float), w.astype(float))
            for storage in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
                ts = [torch.tensor(t, device="cuda") for t in (a, b, w)]
                ts[0] = ts[0].to(storage)
                rounded = host(ts[0])
                represented = reference("dense", rounded, b.astype(float), w.astype(float))
                for fw in ("torch", "jax"):
                    mat, rhs, ct = ts if fw == "torch" else map(jax.dlpack.from_dlpack, ts)
                    plan = gb.plan_dense(mat, fw)
                    result = tuple(map(host, plan.apply(plan.factors, rhs, ct)))
                    row = dict(
                        fw=fw,
                        seed=args.seed,
                        kappa=kappa,
                        storage=str(storage),
                        strategy=plan.strategy,
                        compute=str(plan.dtype),
                        condition_bound=plan.condition_bound,
                        min_eigenvalue=float(np.linalg.eigvalsh(rounded).min()),
                        original=errors(result, original),
                        represented=errors(result, represented),
                    )
                    if storage == torch.float32:
                        raw = gb.solver_vjp("dense", fw)(mat, rhs, ct)
                        row["unpromoted"] = errors(tuple(map(host, raw)), represented)
                    print(json.dumps(row, allow_nan=False), file=out, flush=True)
                    assert max(row["represented"].values()) < 5e-6, row
                    if kappa >= 100:
                        assert "64" in row["compute"], row


if __name__ == "__main__":
    main()
