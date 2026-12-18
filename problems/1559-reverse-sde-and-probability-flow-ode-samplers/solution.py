import numpy as np


def reverse_sde_step(x, t, dt, beta_fn, score_fn, rng):
    """
    One Euler-Maruyama step of the VP reverse SDE.
    """
    x = np.asarray(x)

    beta = beta_fn(t)
    score = score_fn(x, t)

    drift = 0.5 * beta * x + beta * score
    noise = np.sqrt(beta * dt) * rng.standard_normal(x.shape)

    return x + drift * dt + noise


def pf_ode_step(x, t, dt, beta_fn, score_fn):
    """
    One Euler step of the VP probability-flow ODE.
    """
    x = np.asarray(x)

    beta = beta_fn(t)
    score = score_fn(x, t)

    drift = 0.5 * beta * x + 0.5 * beta * score

    return x + drift * dt


def sample_vp(x_T, ts, beta_fn, score_fn, mode="ode", rng=None):
    """
    Run the VP sampler over a decreasing time grid.
    """
    x = np.asarray(x_T).copy()
    ts = np.asarray(ts)

    if mode not in ("ode", "sde"):
        raise ValueError("mode must be 'ode' or 'sde'")

    if mode == "sde" and rng is None:
        raise ValueError("rng is required for sde mode")

    for i in range(len(ts) - 1):
        t = ts[i]
        dt = ts[i] - ts[i + 1]

        if dt <= 0:
            raise ValueError("ts must be strictly decreasing")

        if mode == "ode":
            x = pf_ode_step(
                x, t, dt, beta_fn, score_fn
            )
        else:
            x = reverse_sde_step(
                x, t, dt, beta_fn, score_fn, rng
            )

    return x