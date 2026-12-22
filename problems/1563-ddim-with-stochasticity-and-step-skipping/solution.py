import numpy as np


def ddim_timesteps(T, S, spacing="linear"):
    if spacing == "linear":
        values = np.linspace(0, T - 1, S)
    elif spacing == "quadratic":
        values = np.linspace(0, np.sqrt(T - 1), S) ** 2
    else:
        raise ValueError("spacing must be 'linear' or 'quadratic'")

    return np.rint(values).astype(int).tolist()


def ddim_sigma(a_t, a_prev, eta):
    a_t = float(a_t)
    a_prev = float(a_prev)
    eta = float(eta)

    if eta == 0:
        return 0.0

    value = (
        (1.0 - a_prev) / (1.0 - a_t)
    ) * (
        1.0 - a_t / a_prev
    )

    return float(eta * np.sqrt(max(value, 0.0)))


def ddim_step(x_t, eps, a_t, a_prev, eta, rng=None):
    x_t = np.asarray(x_t)
    eps = np.asarray(eps)

    sqrt_at = np.sqrt(a_t)
    sqrt_one_minus_at = np.sqrt(max(1.0 - a_t, 0.0))

    # Predicted clean sample
    x0_pred = (
        x_t - sqrt_one_minus_at * eps
    ) / sqrt_at

    sigma = ddim_sigma(a_t, a_prev, eta)

    # Direction coefficient
    direction = np.sqrt(
        max(1.0 - a_prev - sigma ** 2, 0.0)
    )

    result = (
        np.sqrt(a_prev) * x0_pred
        + direction * eps
    )

    # Add stochastic noise only when sigma is positive
    if sigma > 0:
        if rng is None:
            raise ValueError("rng is required when eta produces nonzero noise")

        z = rng.standard_normal(x_t.shape)
        result = result + sigma * z

    return result


def ddim_sample(x_T, eps_model, alpha_bar, timesteps, eta, rng=None):
    x = np.array(x_T, dtype=float, copy=True)

    times = list(timesteps)

    for i in range(len(times) - 1, -1, -1):
        t = times[i]

        if i > 0:
            t_prev = times[i - 1]
            a_prev = float(alpha_bar[t_prev])
        else:
            a_prev = 1.0

        a_t = float(alpha_bar[t])

        # Exactly one model call per timestep
        eps = eps_model(x, t)

        x = ddim_step(
            x,
            eps,
            a_t,
            a_prev,
            eta,
            rng
        )

    return x