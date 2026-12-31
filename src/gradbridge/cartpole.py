"""Fused contact-free CartPole dynamics and terminal velocity pullback."""

import math

import warp as wp


@wp.kernel(enable_backward=False)
def _rollout(
    u: wp.array3d[wp.float32],
    seed: wp.array2d[wp.float32],
    initial: wp.array2d[wp.float64],
    history: wp.array2d[wp.vec4d],
    mass: wp.float64,
    moment: wp.float64,
    inertia: wp.float64,
    gravity: wp.float64,
    dt: wp.float64,
    velocity: wp.array2d[wp.float32],
    du: wp.array3d[wp.float32],
):
    i = wp.tid()
    theta = initial[i, 0]
    v = initial[i, 1]
    w = initial[i, 2]
    for t in range(u.shape[0]):
        # Solve the symmetric two-coordinate mass system.
        s = moment * wp.sin(theta)
        c = moment * wp.cos(theta)
        det = mass * inertia - c * c
        f = wp.float64(u[t, i, 0]) + s * w * w
        torque = gravity * s
        a = (inertia * f - c * torque) / det
        b = (mass * torque - c * f) / det
        history[t, i] = wp.vec4d(c, c * w * w + s * b, gravity * c + s * a, s * w)
        v = v + dt * a
        w = w + dt * b
        theta = theta + dt * w

    velocity[i, 0] = wp.float32(v)
    velocity[i, 1] = wp.float32(w)
    dv = wp.float64(seed[i, 0])
    dw = wp.float64(seed[i, 1])
    dq = wp.float64(0.0)
    for k in range(u.shape[0]):
        t = u.shape[0] - 1 - k
        h = history[t, i]
        dw = dw + dt * dq
        # M^-T times the acceleration cotangent. Include the derivative of M.
        scale = dt / (mass * inertia - h[0] * h[0])
        p = scale * (inertia * dv - h[0] * dw)
        q = scale * (mass * dw - h[0] * dv)
        du[t, i, 0] = wp.float32(p)
        dq = dq + h[1] * p + h[2] * q
        dw = dw + (h[3] + h[3]) * p


def capture_cartpole(initial, steps, *, cart_mass, pole_mass, com, pole_inertia, dt, gravity=9.81):
    """Build a JAX callable for frictionless, upright-zero, semi-implicit Euler CartPole.

    Supply a CUDA float64 Warp array of initial (angle, cart speed, pole speed)
    rows. The pole inertia is about its center of mass. The motor applies a
    horizontal force directly to the cart. The callable accepts float32 forces
    (steps, worlds, 1) and terminal velocity seeds (worlds, 2). It returns
    final velocities and force gradients. Use one instance per concurrent stream.
    """
    if (
        not isinstance(initial, wp.array)
        or not initial.device.is_cuda
        or initial.dtype != wp.float64
        or initial.ndim != 2
        or initial.shape[1] != 3
        or not initial.shape[0]
    ):
        raise ValueError("expected a CUDA float64 initial state of shape (worlds, 3)")
    if type(steps) is not int or steps < 1:
        raise ValueError("expected a positive integer horizon")
    if not all(math.isfinite(x) and x > 0 for x in (cart_mass, pole_mass, com, pole_inertia, dt, gravity)):
        raise ValueError("expected positive finite physical parameters")
    device = initial.device
    n = initial.shape[0]
    shape = (steps, n, 1)
    state = wp.clone(initial, requires_grad=False)
    history = wp.empty((steps, n), dtype=wp.vec4d, device=device)
    params = [cart_mass + pole_mass, pole_mass * com, pole_inertia + pole_mass * com * com, gravity, dt]
    wp.synchronize_stream(wp.get_stream(device))

    def run(
        u: wp.array3d[wp.float32],
        seed: wp.array2d[wp.float32],
        velocity: wp.array2d[wp.float32],
        du: wp.array3d[wp.float32],
    ):
        if u.device != device:
            raise ValueError(f"expected JAX inputs on {device}")
        wp.launch(
            _rollout, dim=n, inputs=[u, seed, state, history, *params], outputs=[velocity, du], device=device
        )

    ffi = wp.jax_callable(
        run,
        num_outputs=2,
        output_dims={"velocity": (n, 2), "du": shape},
        graph_mode=wp.JaxCallableGraphMode.WARP,
        vmap_method="sequential",
    )

    def call(u, seed):
        if u.shape != shape or seed.shape != (n, 2) or u.dtype != "float32" or seed.dtype != "float32":
            raise ValueError(f"expected float32 controls {shape} and seeds {(n, 2)}")
        return tuple(ffi(u, seed))

    return call
