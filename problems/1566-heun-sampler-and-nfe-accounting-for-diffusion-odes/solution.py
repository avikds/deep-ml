import numpy as np

def karras_grid(sigma_min, sigma_max, N, rho=7.0):
    if N < 1:
        raise ValueError("N must be at least 1")

    ramp = np.linspace(0.0, 1.0, N)

    sigmas = (
        sigma_max ** (1.0 / rho)
        + ramp * (
            sigma_min ** (1.0 / rho)
            - sigma_max ** (1.0 / rho)
        )
    ) ** rho

    return np.append(sigmas, 0.0)


def heun_step(f, x, t, t_next):
    dt = t_next - t

    d = f(x, t)
    x_euler = x + dt * d

    if t_next == 0:
        return x_euler, 1

    d_next = f(x_euler, t_next)

    x_next = x + dt * (d + d_next) / 2.0

    return x_next, 2


def sample_ode(f, x_T, t_grid, method="heun"):
    if method not in ("euler", "heun"):
        raise ValueError("method must be 'euler' or 'heun'")

    x = np.array(x_T, dtype=float, copy=True)
    nfe = 0

    for i in range(len(t_grid) - 1):
        t = t_grid[i]
        t_next = t_grid[i + 1]
        dt = t_next - t

        if method == "euler":
            x = x + dt * f(x, t)
            nfe += 1
        else:
            x, calls = heun_step(f, x, t, t_next)
            nfe += calls

    return {"x": x, "nfe": nfe}


def compare_at_budget(f, x_T, x_exact, sigma_min, sigma_max, nfe, rho=7.0):
    if nfe < 1:
        raise ValueError("nfe must be positive")

    # Euler uses exactly nfe function evaluations.
    euler_grid = karras_grid(
        sigma_min, sigma_max, nfe, rho
    )

    euler = sample_ode(
        f, x_T, euler_grid, method="euler"
    )

    # Heun uses 2*N - 1 evaluations when the grid ends at zero.
    heun_N = (nfe + 1) // 2

    heun_grid = karras_grid(
        sigma_min, sigma_max, heun_N, rho
    )

    heun = sample_ode(
        f, x_T, heun_grid, method="heun"
    )

    exact = np.asarray(x_exact)

    return {
        "euler": {
            "x": euler["x"],
            "nfe": euler["nfe"],
            "error": float(np.sqrt(np.mean(
                (euler["x"] - exact) ** 2
            )))
        },
        "heun": {
            "x": heun["x"],
            "nfe": heun["nfe"],
            "error": float(np.sqrt(np.mean(
                (heun["x"] - exact) ** 2
            )))
        }
    }