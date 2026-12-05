import numpy as np


def _block_partial(q, K, V, start, end, scale):
    """Compute (maximum, exponential sum, weighted value sum)."""
    scores = (K[start:end] @ q) * scale

    m = np.max(scores)
    weights = np.exp(scores - m)

    l = np.sum(weights)
    a = weights @ V[start:end]

    return m, l, a


def _merge(p0, p1):
    """Merge two online-softmax partials."""
    m0, l0, a0 = p0
    m1, l1, a1 = p1

    m = max(m0, m1)

    e0 = np.exp(m0 - m)
    e1 = np.exp(m1 - m)

    l = l0 * e0 + l1 * e1
    a = a0 * e0 + a1 * e1

    return m, l, a


def _compute_blocks(q, K, V, block):
    n = K.shape[0]
    d = q.shape[0]

    scale = 1.0 / float(np.sqrt(d))
    partials = []

    for start in range(0, n, block):
        end = min(start + block, n)
        partials.append(
            _block_partial(q, K, V, start, end, scale)
        )

    return partials


def _merge_partials(partials, d, dtype):
    if len(partials) == 0:
        return np.zeros(d, dtype=dtype)

    result = partials[0]

    for p in partials[1:]:
        result = _merge(result, p)

    return result[2] / result[1]


def attention_single_pass(q, K, V, block):
    """
    Whole-sequence online-softmax attention.
    """
    q = np.asarray(q)
    K = np.asarray(K)
    V = np.asarray(V)

    partials = _compute_blocks(q, K, V, block)

    return _merge_partials(
        partials, q.shape[0], K.dtype
    )


def attention_split_kv(q, K, V, block, num_splits):
    """
    Split-KV attention with global-order partial merging.
    """
    q = np.asarray(q)
    K = np.asarray(K)
    V = np.asarray(V)

    n = K.shape[0]
    d = q.shape[0]

    num_blocks = (n + block - 1) // block
    num_splits = max(1, int(num_splits))

    blocks_per_split = (
        num_blocks + num_splits - 1
    ) // num_splits

    scale = 1.0 / float(np.sqrt(d))

    partials = [None] * num_blocks

    for split in range(num_splits):
        first = split * blocks_per_split
        last = min(
            first + blocks_per_split,
            num_blocks
        )

        for bi in range(first, last):
            start = bi * block
            end = min(start + block, n)

            partials[bi] = _block_partial(
                q, K, V, start, end, scale
            )

    return _merge_partials(partials, d, K.dtype)


def batch_invariant_attention(Q, K, V, block, num_sms):
    """
    Batch-invariant decode attention.
    """
    Q = np.asarray(Q)
    K = np.asarray(K)
    V = np.asarray(V)

    B, d = Q.shape
    n = K.shape[1]

    num_blocks = (n + block - 1) // block

    if B >= num_sms:
        kernel = "single"

        out = np.empty((B, d), dtype=K.dtype)

        for b in range(B):
            out[b] = attention_single_pass(
                Q[b], K[b], V[b], block
            )

    else:
        kernel = "split"

        num_splits = max(
            1,
            min(num_blocks, num_sms // B)
        )

        out = np.empty((B, d), dtype=K.dtype)

        for b in range(B):
            out[b] = attention_split_kv(
                Q[b], K[b], V[b],
                block, num_splits
            )

    return out, kernel