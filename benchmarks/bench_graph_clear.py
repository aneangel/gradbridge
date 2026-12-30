"""Alternate captured Warp rollouts with individual and batched gradient clears."""

import json
import statistics
import subprocess
import time
import warnings
from unittest.mock import patch

import torch
import warp as wp

import gradbridge as gb
from examples import newton_ball_torch as ball
from examples import train_policy_through_warp as projectile
from gradbridge import warp as adapter


def run(name, make, dtype, x):
    x.requires_grad_()
    seed = torch.ones_like(x)

    def step(fn):
        out = fn(x)
        (grad,) = torch.autograd.grad(out, x, seed)
        torch.cuda.synchronize()
        return out.detach(), grad

    methods = {}
    prepare = adapter._gradient_buffers
    sizes = []

    def record(tape, device):
        buffers = prepare(tape, device)
        sizes.append(buffers.size)
        return buffers

    for label, clear in (("individual", lambda *_: None), ("batched", record)):
        with patch.object(adapter, "_gradient_buffers", clear):
            fn = gb.to_torch(gb.from_warp(make(), in_dtypes=[dtype], capture=True))
            for i in range(5):
                result = step(fn)
                if not methods and i == 0:
                    reference = result
                assert all(torch.equal(a, b) for a, b in zip(reference, result))
            methods[label] = fn
    assert len(sizes) == 1
    samples = {label: [] for label in methods}
    for i in range(12):
        for label in reversed(methods) if i % 2 else methods:
            start = time.perf_counter()
            for _ in range(40):
                step(methods[label])
            samples[label].append(1000 * (time.perf_counter() - start) / 40)
    print(
        json.dumps(
            dict(
                workload=name,
                buffers=sizes[0],
                rounds_ms=samples,
                median_ms={k: statistics.median(v) for k, v in samples.items()},
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            )
        )
    )


if __name__ == "__main__":
    warnings.filterwarnings("error", message="gradbridge.from_warp")
    run("projectile", lambda: projectile.simulate, wp.vec2, torch.full((4096, 2), 4.0, device="cuda"))
    run("newton", lambda: ball.BallScene().rollout, wp.vec3, torch.tensor([ball.START_VEL], device="cuda"))
