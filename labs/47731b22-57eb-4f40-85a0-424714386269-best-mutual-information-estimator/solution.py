import numpy as np
from scipy.spatial import cKDTree
from scipy.special import digamma
from scipy.stats import rankdata


def estimate_mi(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    n = len(x)

    if n < 5:
        return 0.0

    # Remove constant columns
    def clean(a):
        return a[:, np.std(a, axis=0) > 1e-12]

    x = clean(x)
    y = clean(y)

    if x.shape[1] == 0 or y.shape[1] == 0:
        return 0.0

    # Exact empirical MI for fully discrete blocks
    def is_discrete(a):
        return all(
            len(np.unique(a[:, j])) <= min(32, max(8, n // 20))
            for j in range(a.shape[1])
        )

    def discrete_mi(a, b):
        ab = np.hstack([a, b])

        _, ca = np.unique(a, axis=0, return_counts=True)
        _, cb = np.unique(b, axis=0, return_counts=True)
        _, cab = np.unique(ab, axis=0, return_counts=True)

        pa = ca / n
        pb = cb / n
        pab = cab / n

        # Empirical joint and marginal entropies
        ha = -np.sum(pa * np.log(pa))
        hb = -np.sum(pb * np.log(pb))
        hab = -np.sum(pab * np.log(pab))

        return max(0.0, float(ha + hb - hab))

    dx = x.shape[1]
    dy = y.shape[1]

    xd = is_discrete(x)
    yd = is_discrete(y)

    if xd and yd:
        return discrete_mi(x, y)

    # Gaussian rank transformation
    def transform(a):
        out = np.empty_like(a)

        for j in range(a.shape[1]):
            r = rankdata(a[:, j], method="average")
            out[:, j] = (r - 0.5) / n

        return out

    gx = transform(x)
    gy = transform(y)

    # Gaussian copula estimate
    def copula_mi(a, b):
        z = np.hstack([a, b])
        z = (z - z.mean(axis=0)) / (
            z.std(axis=0) + 1e-10
        )

        C = np.corrcoef(z, rowvar=False)
        C = np.nan_to_num(C)

        dx = a.shape[1]

        Cxx = C[:dx, :dx]
        Cyy = C[dx:, dx:]
        Cxy = C[:dx, dx:]

        # Mild regularization
        Cxx += 1e-6 * np.eye(dx)
        Cyy += 1e-6 * np.eye(b.shape[1])

        try:
            Lx = np.linalg.cholesky(Cxx)
            Ly = np.linalg.cholesky(Cyy)

            A = np.linalg.solve(Lx, Cxy)
            A = np.linalg.solve(Ly, A.T).T

            s = np.linalg.svd(A, compute_uv=False)
            s = np.clip(s, 0.0, 1.0 - 1e-7)

            return float(
                -0.5 * np.sum(np.log1p(-s ** 2))
            )
        except np.linalg.LinAlgError:
            return 0.0

    # KSG nearest-neighbour estimator
    def ksg(a, b, k):
        joint = np.hstack([a, b])

        tree_joint = cKDTree(joint)
        tree_x = cKDTree(a)
        tree_y = cKDTree(b)

        distances, _ = tree_joint.query(
            joint, k=k + 1, p=np.inf
        )

        eps = np.nextafter(distances[:, -1], 0.0)

        nx = tree_x.query_ball_point(
            a, eps, p=np.inf, return_length=True
        )

        ny = tree_y.query_ball_point(
            b, eps, p=np.inf, return_length=True
        )

        return float(
            digamma(k)
            + digamma(n)
            - np.mean(digamma(nx) + digamma(ny))
        )

    # Use several neighbourhood sizes
    estimates = []

    for k in (3, 5, 8, 12):
        if k < n:
            try:
                estimates.append(ksg(gx, gy, k))
            except (ValueError, FloatingPointError):
                pass

    if not estimates:
        return float(max(0.0, copula_mi(gx, gy)))

    kmi = float(np.median(estimates))
    gmi = copula_mi(gx, gy)

    # Prefer the local estimator for nonlinear relationships.
    # Use the copula estimate when both estimates agree.
    difference = abs(kmi - gmi)

    if difference < max(0.12, 0.15 * max(gmi, 0.1)):
        result = 0.5 * kmi + 0.5 * gmi
    else:
        result = kmi

    return float(max(0.0, result))