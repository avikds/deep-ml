import numpy as np


def ddpm_posterior(x0, xt, t, betas):
    x0 = np.asarray(x0, dtype=float)
    xt = np.asarray(xt, dtype=float)
    betas = np.asarray(betas, dtype=float)

    if t < 1 or t > len(betas):
        raise ValueError("t must be between 1 and T")

    beta_t = betas[t - 1]
    alpha_t = 1.0 - beta_t

    alpha_bar = np.prod(1.0 - betas[:t])
    alpha_bar_prev = np.prod(1.0 - betas[:t - 1]) if t > 1 else 1.0

    posterior_var = beta_t * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

    coef_x0 = beta_t * np.sqrt(alpha_bar_prev) / (1.0 - alpha_bar)
    coef_xt = np.sqrt(alpha_t) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)

    mean = coef_x0 * x0 + coef_xt * xt

    return mean, float(posterior_var)


def per_step_kl(x0, xt, t, betas, model_mean, decimals=6):
    x0 = np.asarray(x0, dtype=float)
    xt = np.asarray(xt, dtype=float)
    model_mean = np.asarray(model_mean, dtype=float)
    betas = np.asarray(betas, dtype=float)

    if t < 2 or t > len(betas):
        raise ValueError("t must be between 2 and T")

    posterior_mean, posterior_var = ddpm_posterior(
        x0, xt, t, betas
    )

    beta_t = betas[t - 1]
    alpha_t = 1.0 - beta_t

    alpha_bar = np.prod(1.0 - betas[:t])
    alpha_bar_prev = np.prod(1.0 - betas[:t - 1])

    beta_tilde = posterior_var

    kl = np.sum(
        (posterior_mean - model_mean) ** 2
    ) / (2.0 * beta_tilde)

    eps_true = (
        xt - np.sqrt(alpha_bar) * x0
    ) / np.sqrt(1.0 - alpha_bar)

    eps_model = (
        xt - (1.0 / np.sqrt(alpha_t)) * (
            xt - beta_t / np.sqrt(1.0 - alpha_bar) * eps_true
        )
    )

    # Recover epsilon implied by the model mean.
    eps_model = (
        xt - np.sqrt(alpha_t) * model_mean
    ) * np.sqrt(1.0 - alpha_bar) / beta_t

    weighted_eps_mse = (
        beta_t ** 2
        / (2.0 * beta_tilde * alpha_t * (1.0 - alpha_bar))
        * np.sum((eps_true - eps_model) ** 2)
    )

    return {
        "posterior_mean": np.round(
            posterior_mean, decimals
        ).tolist(),
        "posterior_var": round(
            float(posterior_var), decimals
        ),
        "kl": round(float(kl), decimals),
        "eps_true": np.round(
            eps_true, decimals
        ).tolist(),
        "eps_model": np.round(
            eps_model, decimals
        ).tolist(),
        "weighted_eps_mse": round(
            float(weighted_eps_mse), decimals
        )
    }