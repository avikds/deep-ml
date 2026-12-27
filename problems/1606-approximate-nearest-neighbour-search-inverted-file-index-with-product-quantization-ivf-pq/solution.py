import numpy as np

def lloyd(X, k, iters):
    X = np.asarray(X, dtype=float)
    n, d = X.shape

    centroids = X[:k].copy()

    for _ in range(iters):
        distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(distances, axis=1)

        new_centroids = centroids.copy()

        for j in range(k):
            mask = labels == j
            if np.any(mask):
                new_centroids[j] = X[mask].mean(axis=0)

        centroids = new_centroids

    return centroids


def build_ivf(X, centroids):
    X = np.asarray(X, dtype=float)
    centroids = np.asarray(centroids, dtype=float)

    distances = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    labels = np.argmin(distances, axis=1)

    return [
        np.flatnonzero(labels == j).tolist()
        for j in range(len(centroids))
    ]


def train_pq(X, m, k, iters):
    X = np.asarray(X, dtype=float)
    n, d = X.shape

    if d % m != 0:
        raise ValueError("Dimensions must be divisible by m")

    subdim = d // m
    codebooks = np.empty((m, k, subdim), dtype=float)

    for j in range(m):
        subvector = X[:, j * subdim:(j + 1) * subdim]
        codebooks[j] = lloyd(subvector, k, iters)

    return codebooks


def encode_pq(X, codebooks):
    X = np.asarray(X, dtype=float)
    codebooks = np.asarray(codebooks, dtype=float)

    n, d = X.shape
    m, k, subdim = codebooks.shape

    codes = np.empty((n, m), dtype=int)

    for j in range(m):
        subvector = X[:, j * subdim:(j + 1) * subdim]
        distances = (
            (subvector[:, None, :] - codebooks[j][None, :, :]) ** 2
        ).sum(axis=2)

        codes[:, j] = np.argmin(distances, axis=1)

    return codes


def adc_distances(q, codes, codebooks):
    q = np.asarray(q, dtype=float)
    codes = np.asarray(codes, dtype=int)
    codebooks = np.asarray(codebooks, dtype=float)

    m, k, subdim = codebooks.shape
    n = len(codes)

    table = np.empty((m, k), dtype=float)

    for j in range(m):
        qsub = q[j * subdim:(j + 1) * subdim]

        table[j] = (
            (codebooks[j] - qsub) ** 2
        ).sum(axis=1)

    distances = np.zeros(n, dtype=float)

    for j in range(m):
        distances += table[j, codes[:, j]]

    return distances


def ivf_pq_search(q, codes, codebooks, centroids, ivf, nprobe, k):
    q = np.asarray(q, dtype=float)
    centroids = np.asarray(centroids, dtype=float)
    codes = np.asarray(codes, dtype=int)

    if nprobe <= 0 or k <= 0:
        return []

    # Find the closest IVF cells.
    centroid_distances = (
        (centroids - q) ** 2
    ).sum(axis=1)

    nearest_cells = np.argsort(
        centroid_distances, kind="stable"
    )[:nprobe]

    # Collect candidate global indices.
    candidates = []

    for cell in nearest_cells:
        candidates.extend(ivf[cell])

    if not candidates:
        return []

    candidates = np.asarray(candidates, dtype=int)

    # Calculate approximate distances only for candidates.
    candidate_codes = codes[candidates]

    distances = adc_distances(
        q, candidate_codes, codebooks
    )

    # Sort by distance, breaking ties using lower global index.
    order = np.lexsort((candidates, distances))

    return candidates[order[:k]].tolist()


def recall_at_k(found, exact):
    found = set(found)
    exact = list(exact)

    if len(exact) == 0:
        return 0.0

    recall = sum(idx in found for idx in exact) / len(exact)

    return round(float(recall), 4)