import numpy as np
from math import erf, sqrt


def ratio_metric(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)

    return round(float(np.sum(num) / np.sum(den)), 4)


def delta_method_var(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)

    n = len(num)

    mu_n = np.mean(num)
    mu_d = np.mean(den)

    R = mu_n / mu_d

    var_n = np.var(num, ddof=1)
    var_d = np.var(den, ddof=1)
    cov_nd = np.cov(num, den, ddof=1)[0, 1]

    variance = (
        var_n - 2 * R * cov_nd + R**2 * var_d
    ) / (n * mu_d**2)

    return float(variance)


def naive_variance(num, den):
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)

    p = np.sum(num) / np.sum(den)
    N = np.sum(den)

    return float(p * (1 - p) / N)


def ratio_ab_test(num_a, den_a, num_b, den_b):
    # Calculate both ratio metrics
    ratio_a = np.sum(num_a) / np.sum(den_a)
    ratio_b = np.sum(num_b) / np.sum(den_b)

    # Difference: B minus A
    diff = ratio_b - ratio_a

    # Delta-method variances
    var_a = delta_method_var(num_a, den_a)
    var_b = delta_method_var(num_b, den_b)

    # Standard error
    se = sqrt(max(0.0, var_a + var_b))

    # Z statistic and two-sided p-value
    if se > 0:
        z = diff / se
        p = 2.0 * (1.0 - 0.5 * (
            1.0 + erf(abs(z) / sqrt(2.0))
        ))
    else:
        z = 0.0 if diff == 0 else float('inf') * np.sign(diff)
        p = 1.0 if diff == 0 else 0.0

    return (
        round(float(diff), 4),
        round(float(se), 4),
        round(float(z), 4),
        round(float(p), 4)
    )