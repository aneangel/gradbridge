"""Compare a contact-free CartPole step and its control pullback."""

import time

import jax
import jax.numpy as jnp
import mujoco as mj
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

import gradbridge as gb
from benchmarks.warp_measure import measure

XML = """
<mujoco>
  <option timestep="0.02" solver="Newton" integrator="Euler">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <body name="cart">
      <joint name="slide" type="slide" axis="1 0 0"/>
      <geom type="box" size="0.1 0.1 0.05" mass="1"/>
      <body name="pole">
        <joint type="hinge" axis="0 1 0"/>
        <geom type="capsule" fromto="0 0 0 0 0 1" size="0.03" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <actuator><motor joint="slide"/></actuator>
</mujoco>
"""


def main():
    wp.init()
    wp.set_device("cuda:0")
    print(mjw.__file__, mj.__version__, wp.__version__, jax.devices(), flush=True)
    m = mj.MjModel.from_xml_string(XML)
    d = mj.MjData(m)
    d.qpos[:] = [0.05, 0.27]
    d.qvel[:] = [-0.12, 0.35]
    model = mjw.put_model(m)
    model.opt.graph_conditional = False
    u = np.array([[-0.75], [0.0], [0.25], [1.5]], dtype=np.float32)
    weights = np.array([[0.3, -0.7]], dtype=np.float32)
    count = len(u)
    angles = np.array([-0.4, 0.0, 0.27, 0.9], dtype=np.float32)

    def make_step():
        # The custom adjoint retains the source state. Each graph needs its own buffers.
        src = mjw.put_data(m, d, nworld=count, nconmax=0, njmax=16)
        dst = mjw.make_data(m, nworld=count, nconmax=0, njmax=16)

        src.qpos.assign(np.column_stack([np.full(count, 0.05, dtype=np.float32), angles]))

        def step(ctrl):
            src.ctrl = ctrl
            mjw.step(model, src, dst)
            return dst.qvel

        return step

    step = make_step()

    def reference(force, angle):
        data = mj.MjData(m)
        data.qpos[:] = d.qpos
        data.qpos[1] = angle
        data.qvel[:] = d.qvel
        data.ctrl[0] = force
        mj.mj_step(m, data)
        return data.qvel.copy()

    def velocities(force, shift=0.0):
        return np.stack([reference(float(v) + shift, a) for v, a in zip(force[:, 0], angles, strict=True)])

    y = velocities(u)

    def fd(h):
        return (velocities(u, h) - velocities(u, -h)) @ weights.T / (2 * h)

    g = fd(1e-5)
    print("MuJoCo", y.tolist(), g.ravel(), "FD spread", np.max(abs(g - fd(1e-4))), flush=True)
    ctrl = wp.array(u, requires_grad=True)
    seed = wp.array(np.tile(weights, (count, 1)))

    def native(weight=seed):
        with wp.Tape() as tape:
            out = step(ctrl)
        tape.zero()
        tape.backward(grads={out: weight})
        return out, ctrl.grad

    def check(label, values):
        errors = [np.max(abs(x - ref)) for x, ref in zip(values, (y, g), strict=True)]
        print(label, "errors", errors, flush=True)
        for x, ref in zip(values, (y, g), strict=True):
            np.testing.assert_allclose(x, ref, atol=2e-6, rtol=1e-5)

    start = time.perf_counter()
    values = native()
    wp.synchronize()
    print("native first seconds", time.perf_counter() - start, flush=True)
    check("tape", [x.numpy() for x in values])
    bridge = gb.from_warp(make_step(), device="cuda:0")
    pt = gb.to_torch(bridge)
    x = torch.tensor(u, device="cuda", requires_grad=True)
    w = torch.tensor(weights, device="cuda").expand(count, 2).contiguous()

    def torch_eval():
        out = pt(x)
        return out, torch.autograd.grad(out, x, w)[0]

    check(
        "torch",
        [z.detach().cpu().numpy() for z in measure("torch", torch_eval, lambda _: torch.cuda.synchronize())],
    )
    fn = gb.to_jax(bridge)

    def pull(x, w):
        out, back = jax.vjp(fn, x)
        return out, back(w)[0]

    jx, jw = jnp.asarray(u), jnp.asarray(seed.numpy())
    check("jax", [np.asarray(z) for z in measure("jax", lambda: pull(jx, jw), jax.block_until_ready)])
    values = measure("native tape", native, lambda _: wp.synchronize())
    check("native repeated", [v.numpy() for v in values])

    def direct(
        control: wp.array2d[wp.float32],
        weight: wp.array2d[wp.float32],
        velocity: wp.array2d[wp.float32],
        grad: wp.array2d[wp.float32],
    ):
        wp.copy(ctrl, control)
        result, deriv = native(weight)
        wp.copy(velocity, result)
        wp.copy(grad, deriv)

    start = time.perf_counter()
    wrapped = wp.jax_callable(
        direct,
        num_outputs=2,
        output_dims={"velocity": (count, 2), "grad": (count, 1)},
        graph_mode=wp.JaxCallableGraphMode.WARP,
    )

    print("direct_setup_ms", (time.perf_counter() - start) * 1000)

    def compile_call(label, func, *args):
        start = time.perf_counter()
        fn = jax.jit(func).lower(*args).compile()
        print(label, "lower_compile_ms", (time.perf_counter() - start) * 1000)
        return fn

    compiled = compile_call("wp.jax_callable", wrapped, jx, jw)
    values = measure("wp.jax_callable", lambda: compiled(jx, jw), jax.block_until_ready)
    check("direct JAX", [np.asarray(z) for z in values])
    compiled_pull = compile_call("Gradbridge JIT", pull, jx, jw)
    values = measure("Gradbridge JIT", lambda: compiled_pull(jx, jw), jax.block_until_ready)
    check("Gradbridge JIT", [np.asarray(z) for z in values])
    alt = jx[::-1]
    alt_y = velocities(u[::-1])
    for label, pair in (("direct changed", compiled(alt, jw)), ("bridge changed", compiled_pull(alt, -jw))):
        np.testing.assert_allclose(np.asarray(pair[0]), alt_y, atol=2e-6, rtol=1e-5)
        np.testing.assert_allclose(
            np.asarray(pair[1]), (-1 if label.startswith("bridge") else 1) * g, atol=2e-6
        )
        print(label, "passed")

    # Prime the graph on a Warp-owned stream before entering the XLA callback.
    start = time.perf_counter()
    fast_bridge = gb.from_warp(make_step(), device="cuda:0", capture=True)
    for _ in range(3):
        _, residuals = fast_bridge.fwd(ctrl)
        fast_bridge.bwd(residuals, seed)
    wp.synchronize()
    print("prime_ms", (time.perf_counter() - start) * 1000)
    fast = gb.to_jax(fast_bridge)

    def captured(arg, weight):
        out, back = jax.vjp(fast, arg)
        return out, back(weight)[0]

    captured = compile_call("GB primed", captured, jx, jw)
    values = measure("GB primed", lambda: captured(jx, jw), jax.block_until_ready)
    check("GB primed", [np.asarray(z) for z in values])
    alt_pair = captured(alt, -jw)
    np.testing.assert_allclose(np.asarray(alt_pair[0]), alt_y, atol=2e-6)
    np.testing.assert_allclose(np.asarray(alt_pair[1]), -g, atol=2e-6)
    print("primed changed passed")
    whole_step = make_step()
    wp.synchronize()
    start = time.perf_counter()
    whole = gb.capture_warp_vjp(whole_step, ctrl)
    print("whole_setup_ms", (time.perf_counter() - start) * 1000)
    whole = compile_call("GB whole", whole, jx, jw)
    values = measure("GB whole", lambda: whole(jx, jw), jax.block_until_ready)
    check("GB whole", [np.asarray(z) for z in values])

    paths = {"direct": compiled, "whole": whole, "bridge": captured}
    rng = np.random.default_rng(42)
    errors = np.zeros(2)
    for i in range(20):
        force = rng.uniform(-3, 3, u.shape).astype(np.float32)
        cot = rng.uniform(-1, 1, jw.shape).astype(np.float32)
        if i < 3:
            cot[:] = [(1, 0), (0, 1), (0, 0)][i]
        ref = velocities(force)
        deriv = (velocities(force, 1e-5) - velocities(force, -1e-5)) / 2e-5
        grad = np.sum(deriv * cot, axis=1, keepdims=True)
        args = jnp.asarray(force), jnp.asarray(cot)
        for name, func in paths.items():
            with jax.transfer_guard("disallow"):
                pair = jax.block_until_ready(func(*args))
            assert all(z.device.platform == "gpu" for z in pair)
            actual = tuple(map(np.asarray, pair))
            for z, expected in zip(actual, (ref, grad), strict=True):
                np.testing.assert_allclose(z, expected, atol=2e-6, rtol=1e-5)
            if name == "direct":
                baseline = actual
            if name == "whole":
                for z, direct_z in zip(actual, baseline, strict=True):
                    np.testing.assert_array_equal(z, direct_z)
                errors = np.maximum(errors, [abs(actual[0] - ref).max(), abs(actual[1] - grad).max()])
    print("20 changed batches, whole max errors", errors, flush=True)

    times = {name: [] for name in paths}
    for i in range(110):
        for name in rng.permutation(list(paths)):
            func = paths[name]
            start = time.perf_counter_ns()
            values = func(jx, jw)
            submitted = time.perf_counter_ns()
            jax.block_until_ready(values)
            end = time.perf_counter_ns()
            if i >= 10:
                times[name].append([(submitted - start) / 1e3, (end - submitted) / 1e3, (end - start) / 1e3])
    for name, samples in times.items():
        print(
            name,
            "paired submit/wait/total us",
            np.median(samples, axis=0),
            "total p10/p90",
            np.percentile(np.array(samples)[:, 2], [10, 90]),
        )
    paired = np.array(times["direct"])[:, 2] - np.array(times["whole"])[:, 2]
    medians = np.median(rng.choice(paired, size=(10000, len(paired))), axis=1)
    print("direct minus whole us, paired median and bootstrap 95% CI", np.median(paired),
          np.percentile(medians, [2.5, 97.5]))
    for label, func in paths.items():
        for _ in range(5):
            torch.cuda.nvtx.range_push("cart_" + label)
            values = func(jx, jw)
            jax.block_until_ready(values)
            torch.cuda.nvtx.range_pop()


if __name__ == "__main__":
    main()
