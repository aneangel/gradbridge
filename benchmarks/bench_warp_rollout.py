"""Compare multi-step CartPole values and control VJPs on CUDA."""

import argparse
import copy
import json
import time

import jax
import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import gradbridge as gb
from benchmarks.bench_warp_cartpole import XML
from gradbridge.cartpole import _rollout, capture_cartpole


def make_path(m, model, angles, example, direct):
    steps, worlds, _ = example.shape
    d = mj.MjData(m)
    d.qpos[:] = [0.05, 0.27]
    d.qvel[:] = [-0.12, 0.35]
    states = [mjw.put_data(m, d, nworld=worlds, nconmax=0, njmax=16)]
    states[0].qpos.assign(np.column_stack([np.full_like(angles, 0.05), angles]))
    states.extend(mjw.make_data(m, nworld=worlds, nconmax=0, njmax=16) for _ in range(steps))

    def step(src, u, dst):
        # Preserve the previous step's control binding for its custom backward.
        src = copy.copy(src)
        src.ctrl = u
        mjw.step(model, src, dst)

    if not direct:
        return gb.capture_warp_rollout(step, states, example, lambda last: last.qvel)

    def run(
        u: wp.array3d[wp.float32],
        seed: wp.array2d[wp.float32],
        velocity: wp.array2d[wp.float32],
        du: wp.array3d[wp.float32],
    ):
        x = wp.array(ptr=u.ptr, shape=u.shape, dtype=u.dtype, device=u.device, grad=du, requires_grad=True)
        with wp.Tape() as tape:
            for t in range(steps):
                step(states[t], x[t], states[t + 1])
        tape.zero()
        tape.backward(grads={states[-1].qvel: seed})
        wp.copy(velocity, states[-1].qvel)

    return wp.jax_callable(
        run,
        num_outputs=2,
        output_dims={"velocity": (worlds, 2), "du": example.shape},
        graph_mode=wp.JaxCallableGraphMode.WARP,
    )


def cpu(m, angle, forces):
    d = mj.MjData(m)
    d.qpos[:] = [0.05, angle]
    d.qvel[:] = [-0.12, 0.35]
    for f in forces:
        d.ctrl[0] = f
        mj.mj_step(m, d)
    return d.qvel.copy()


def main(steps, worlds):
    wp.init()
    wp.set_device("cuda:0")
    m = mj.MjModel.from_xml_string(XML)
    model = mjw.put_model(m)
    model.opt.graph_conditional = False
    rng = np.random.default_rng(132)
    angles = np.resize(np.array([-0.4, 0.0, 0.27, 0.9], np.float32), worlds)
    u = rng.uniform(-2, 2, (steps, worlds, 1)).astype(np.float32)
    seed = rng.uniform(-1, 1, (worlds, 2)).astype(np.float32)
    example = wp.array(u)
    initial = wp.array(np.column_stack((angles, np.full(worlds, -0.12), np.full(worlds, 0.35))))
    params = {
        "cart_mass": m.body_mass[1],
        "pole_mass": m.body_mass[2],
        "com": m.body_ipos[2, 2],
        "pole_inertia": m.body_inertia[2, 1],
        "dt": m.opt.timestep,
        "gravity": -m.opt.gravity[2],
    }
    paths = {}
    args = jax.block_until_ready(jax.device_put((u, seed)))
    report = {"steps": steps, "worlds": worlds, "paths": {}}
    # Load both families of kernels before measuring per-shape setup.
    start = time.perf_counter()
    warm = mjw.put_data(m, mj.MjData(m), nworld=1, nconmax=0, njmax=16)
    dst = mjw.make_data(m, nworld=1, nconmax=0, njmax=16)
    with wp.Tape() as tape:
        mjw.step(model, warm, dst)
    tape.backward(grads={dst.qvel: wp.ones_like(dst.qvel)})
    wp.load_module(module=_rollout.module, device="cuda:0")
    wp.synchronize()
    report["shared_warmup_s"] = time.perf_counter() - start

    for name, factory in (
        ("direct", lambda: make_path(m, model, angles, example, True)),
        ("whole", lambda: make_path(m, model, angles, example, False)),
        ("fused", lambda: capture_cartpole(initial, steps, **params)),
        ("same_kernel", lambda: direct_fused(initial, steps, **params)),
    ):
        start = time.perf_counter()
        fn = factory()
        wp.synchronize()
        setup = time.perf_counter()
        paths[name] = jax.jit(fn).lower(*args).compile()
        compiled = time.perf_counter()
        with jax.transfer_guard("disallow"):
            jax.block_until_ready(paths[name](*args))
        row = {
            "setup_ms": (setup - start) * 1000,
            "compile_ms": (compiled - setup) * 1000,
            "first_ms": (time.perf_counter() - compiled) * 1000,
        }
        report["paths"][name] = row
        print(name, row, flush=True)

    for case in range(3):
        forces, weights = (u, seed) if case == 0 else (-u[::-1].copy(), -seed if case == 1 else seed * 0)
        inputs = args if not case else jax.block_until_ready(jax.device_put((forces, weights)))
        values = {}
        for name, fn in paths.items():
            with jax.transfer_guard("disallow"):
                pair = jax.block_until_ready(fn(*inputs))
            assert all(a.device.platform == "gpu" for a in pair)
            values[name] = tuple(map(np.asarray, pair))
        for left, right in (("whole", "direct"), ("fused", "same_kernel")):
            for a, b in zip(values[left], values[right], strict=True):
                np.testing.assert_array_equal(a, b)
        ref = reference(angles, forces, weights, **params)
        for name in ("direct", "fused"):
            errs = [float(np.max(abs(a - b))) for a, b in zip(values[name], ref, strict=True)]
            print("errors", case, name, errs, flush=True)
            report["paths"][name].setdefault("errors", []).append(errs)
            for a, b in zip(values[name], ref, strict=True):
                assert np.isfinite(a).all()
                if name == "fused":
                    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)
                elif steps <= 64:
                    np.testing.assert_allclose(a, b, rtol=1e-5, atol=2e-5)
            if case == 2:
                np.testing.assert_array_equal(values[name][1], 0)
        if case == 0:
            report["cpu_errors"] = check_cpu(m, angles, forces, weights, ref)

    samples = {name: [] for name in paths}
    with jax.transfer_guard("disallow"):
        for i in range(38):
            for name in rng.permutation(list(paths)):
                fn = paths[name]
                start = time.perf_counter_ns()
                pair = fn(*args)
                submit = time.perf_counter_ns()
                jax.block_until_ready(pair)
                end = time.perf_counter_ns()
                if i >= 8:
                    samples[name].append([(submit - start) / 1000, (end - start) / 1000])
        for name, fn in paths.items():
            for _ in range(5):
                torch.cuda.nvtx.range_push("cart_" + name)
                jax.block_until_ready(fn(*args))
                torch.cuda.nvtx.range_pop()
    for name, times in samples.items():
        report["paths"][name]["submit_total_us"] = times
        print(name, "p10/50/90 us", np.percentile(np.array(times)[:, 1], [10, 50, 90]))
    print("RESULT", json.dumps(report, allow_nan=False))


def direct_fused(initial, steps, *, cart_mass, pole_mass, com, pole_inertia, dt, gravity):
    n = initial.shape[0]
    history = wp.empty((steps, n), dtype=wp.vec4d)
    params = [cart_mass + pole_mass, pole_mass * com, pole_inertia + pole_mass * com**2, gravity, dt]

    def run(
        u: wp.array3d[wp.float32],
        seed: wp.array2d[wp.float32],
        velocity: wp.array2d[wp.float32],
        du: wp.array3d[wp.float32],
    ):
        wp.launch(_rollout, dim=n, inputs=[u, seed, initial, history, *params], outputs=[velocity, du])

    return wp.jax_callable(
        run,
        num_outputs=2,
        output_dims={"velocity": (n, 2), "du": (steps, n, 1)},
        graph_mode=wp.JaxCallableGraphMode.WARP,
    )


def reference(angles, u, seed, *, cart_mass, pole_mass, com, pole_inertia, dt, gravity):
    # Complex-step derivatives of a separate scalar elimination, across every world.
    mass = cart_mass + pole_mass
    r = pole_mass * com
    inertia = pole_inertia + r * com

    def simulate(k):
        theta = angles.astype(np.complex128)
        v, w = -0.12, 0.35
        for t, row in enumerate(u):
            c = r * np.cos(theta)
            rhs = row[:, 0].astype(np.complex128) + r * np.sin(theta) * w * w
            if t == k:
                rhs += 1e-25j
            b = (r * gravity * np.sin(theta) - c * rhs / mass) / (inertia - c * c / mass)
            v = v + dt * (rhs - c * b) / mass
            w = w + dt * b
            theta = theta + dt * w
        return np.column_stack((v, w))

    grad = np.stack([(simulate(k).imag * seed).sum(axis=1) / 1e-25 for k in range(len(u))])
    return simulate(-1).real, grad[:, :, None]


def check_cpu(m, angles, u, seed, ref):
    errors = np.zeros(3)
    for i in range(min(4, len(angles))):
        f = u[:, i, 0].astype(np.float64)
        errors[0] = max(errors[0], max(abs(cpu(m, angles[i], f) - ref[0][i])))
        for j, h in enumerate((1e-4, 1e-5), 1):
            for t in range(len(f)):
                e = np.zeros_like(f)
                e[t] = h
                g = (cpu(m, angles[i], f + e) - cpu(m, angles[i], f - e)) @ seed[i] / (2 * h)
                errors[j] = max(errors[j], abs(g - ref[1][t, i, 0]))
    print("CPU errors", errors)
    assert errors[0] < 1e-10 and max(errors[1:]) < 1e-6
    return errors.tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", type=int)
    parser.add_argument("worlds", type=int)
    main(**vars(parser.parse_args()))
