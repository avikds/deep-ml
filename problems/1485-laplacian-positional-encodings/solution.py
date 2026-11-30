import numpy as np


def laplacian(A, normalized=True):
    A = np.asarray(A, dtype=np.float64)

    degree = np.sum(A, axis=1)

    if not normalized:
        return np.diag(degree) - A

    inv_sqrt = np.zeros_like(degree)
    mask = degree > 0
    inv_sqrt[mask] = 1.0 / np.sqrt(degree[mask])

    normalized_adj = (
        inv_sqrt[:, None] * A * inv_sqrt[None, :]
    )

    return np.eye(A.shape[0]) - normalized_adj


def canonical_sign(U):
    U = np.array(U, dtype=np.float64, copy=True)

    if U.ndim == 1:
        U = U.reshape(-1, 1)

    for j in range(U.shape[1]):
        col = U[:, j]
        indices = np.flatnonzero(np.abs(col) > 1e-8)

        if len(indices) > 0 and col[indices[0]] < 0:
            U[:, j] *= -1

    return U


def laplacian_pe(A, k, normalized=True):
    L = laplacian(A, normalized=normalized)

    eigenvalues, eigenvectors = np.linalg.eigh(L)

    valid = np.flatnonzero(eigenvalues >= 1e-8)
    selected = valid[:k]

    values = eigenvalues[selected]
    P = eigenvectors[:, selected]

    P = canonical_sign(P)

    return values, P


def pe_distances(P):
    P = np.asarray(P, dtype=np.float64)

    squared_norms = np.sum(P * P, axis=1)

    distances_squared = (
        squared_norms[:, None]
        + squared_norms[None, :]
        - 2.0 * (P @ P.T)
    )

    distances_squared = np.maximum(distances_squared, 0.0)

    return np.sqrt(distances_squared)


def random_sign_flip(P, signs):
    P = np.asarray(P)
    signs = np.asarray(signs)

    return P * signs.reshape(1, -1)