import numpy as np

def reader_metric(R, W_r, d_vec):
    """Attention from the last position over all positions, then d_vec . output."""
    R = np.asarray(R, dtype=float)
    W_r = np.asarray(W_r, dtype=float)
    d_vec = np.asarray(d_vec, dtype=float)

    # Attention scores: s_p = r_last.T @ W_r @ r_p
    scores = R @ W_r.T @ R[-1]

    # Numerically stable softmax
    scores = scores - np.max(scores)
    weights = np.exp(scores)
    weights /= np.sum(weights)

    # Weighted attention output
    output = weights @ R

    return float(np.dot(d_vec, output))


def assemble(embed, writes):
    """Combine embedding and all component writes."""
    embed = np.asarray(embed, dtype=float)
    writes = np.asarray(writes, dtype=float)

    return embed + np.sum(writes, axis=0)


def patching_grid(
    embed_clean,
    writes_clean,
    embed_corrupt,
    writes_corrupt,
    W_r,
    d_vec,
    decimals=4
):
    """Return (C, P) normalised restoration scores."""

    writes_clean = np.asarray(writes_clean, dtype=float)
    writes_corrupt = np.asarray(writes_corrupt, dtype=float)

    # Original clean and corrupt metrics
    R_clean = assemble(embed_clean, writes_clean)
    R_corrupt = assemble(embed_corrupt, writes_corrupt)

    m_clean = reader_metric(R_clean, W_r, d_vec)
    m_corrupt = reader_metric(R_corrupt, W_r, d_vec)

    denominator = m_clean - m_corrupt

    C, P, _ = writes_clean.shape
    grid = np.zeros((C, P), dtype=float)

    # Avoid division by zero
    if abs(denominator) < 1e-15:
        return grid

    # Restore one component-position write at a time
    for c in range(C):
        for p in range(P):

            patched = writes_corrupt.copy()

            patched[c, p] = writes_clean[c, p]

            R_patched = assemble(embed_corrupt, patched)

            m_patched = reader_metric(
                R_patched,
                W_r,
                d_vec
            )

            grid[c, p] = (
                (m_patched - m_corrupt) / denominator
            )

    return np.round(grid, decimals=decimals)


def best_patch(grid):
    """Return (component, position, value) of the largest entry."""

    grid = np.asarray(grid)

    if grid.size == 0:
        raise ValueError("Grid cannot be empty")

    # np.argmax selects the first occurrence in row-major order
    index = int(np.argmax(grid))

    c, p = np.unravel_index(index, grid.shape)

    return (int(c), int(p), float(grid[c, p]))