import numpy as np

def normalized_laplacian(A):
    A = np.asarray(A, dtype=np.float64)

    n = A.shape[0]
    degrees = np.sum(A, axis=1)

    inv_sqrt = np.zeros(n, dtype=np.float64)

    mask = degrees > 0
    inv_sqrt[mask] = 1.0 / np.sqrt(degrees[mask])

    normalized_adj = (
        inv_sqrt[:, None] * A * inv_sqrt[None, :]
    )

    return np.eye(n, dtype=np.float64) - normalized_adj


def scaled_laplacian(A, lam_max=None):
    L = normalized_laplacian(A)

    if lam_max is None:
        if L.shape[0] == 0:
            return L
        lam_max = np.linalg.eigvalsh(L)[-1]

    if abs(lam_max) < 1e-12:
        return -np.eye(L.shape[0], dtype=np.float64)

    return 2.0 * L / lam_max - np.eye(L.shape[0])


def chebyshev_basis(L_tilde, X, K):
    L_tilde = np.asarray(L_tilde)
    X = np.asarray(X)

    if K < 0:
        return []

    T = [X]

    if K == 0:
        return T

    T.append(L_tilde @ X)

    for k in range(2, K + 1):
        next_term = (
            2.0 * (L_tilde @ T[-1]) - T[-2]
        )
        T.append(next_term)

    return T


def chebyshev_filter(L_tilde, X, thetas):
    thetas = np.asarray(thetas)

    if len(thetas) == 0:
        return np.zeros_like(X, dtype=np.result_type(X, float))

    basis = chebyshev_basis(
        L_tilde, X, len(thetas) - 1
    )

    result = np.zeros_like(
        basis[0],
        dtype=np.result_type(X, thetas, float)
    )

    for theta, T in zip(thetas, basis):
        result += theta * T

    return result


def filter_gain(thetas, lam, lam_max=2.0):
    thetas = np.asarray(thetas)
    lam = np.asarray(lam)

    if len(thetas) == 0:
        result = np.zeros_like(lam, dtype=np.float64)
        return result.item() if result.ndim == 0 else result

    x = 2.0 * lam / lam_max - 1.0

    T0 = np.ones_like(x, dtype=np.float64)

    result = thetas[0] * T0

    if len(thetas) == 1:
        return result.item() if result.ndim == 0 else result

    T1 = x
    result = result + thetas[1] * T1

    for k in range(2, len(thetas)):
        T2 = 2.0 * x * T1 - T0
        result = result + thetas[k] * T2
        T0, T1 = T1, T2

    return result.item() if np.ndim(result) == 0 else result


def exact_spectral_filter(A, X, thetas, lam_max=None):
    A = np.asarray(A, dtype=np.float64)
    X = np.asarray(X)

    L = normalized_laplacian(A)

    if L.shape[0] == 0:
        return np.zeros_like(X, dtype=np.float64)

    eigenvalues, U = np.linalg.eigh(L)

    if lam_max is None:
        lam_max = eigenvalues[-1]

    gains = filter_gain(
        thetas, eigenvalues, lam_max
    )

    projected = U.T @ X

    if X.ndim == 1:
        filtered = gains * projected
    else:
        filtered = gains[:, None] * projected

    return U @ filtered