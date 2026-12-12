import numpy as np


def compress_blocks(kv, seq_ids, m):
    kv = np.asarray(kv)
    seq_ids = np.asarray(seq_ids)

    if m <= 0:
        raise ValueError("m must be positive")

    n, c = kv.shape
    result = []

    seen = set()

    for i, sid in enumerate(seq_ids):
        if sid in seen:
            continue

        seen.add(sid)
        indices = np.flatnonzero(seq_ids == sid)

        for start in range(0, len(indices) - m + 1, m):
            rows = indices[start:start + m]
            result.append(np.mean(kv[rows], axis=0))

    if not result:
        return np.empty((0, c), dtype=np.result_type(kv.dtype, np.float64))

    return np.asarray(result)


def cp_two_stage(shards, seq_ids, m):
    shards = [np.asarray(x) for x in shards]
    seq_ids = np.asarray(seq_ids)

    if m <= 0:
        raise ValueError("m must be positive")

    cp_size = len(shards)

    if cp_size == 0:
        return {
            "compressed": np.empty((0, 0)),
            "valid": [],
            "per_rank_counts": []
        }

    s, c = shards[0].shape

    if any(x.shape != (s, c) for x in shards):
        raise ValueError("Invalid shard shapes")

    if len(seq_ids) != cp_size * s:
        raise ValueError("Invalid seq_ids length")

    kv = np.concatenate(shards, axis=0)
    dtype = np.result_type(kv.dtype, np.float64)

    # Stage one: assign each complete block to the rank
    # containing its final token.
    blocks_by_rank = [[] for _ in range(cp_size)]

    seen = set()

    for sid in seq_ids:
        if sid in seen:
            continue

        seen.add(sid)
        indices = np.flatnonzero(seq_ids == sid)

        num_blocks = len(indices) // m

        for b in range(num_blocks):
            rows = indices[b * m:(b + 1) * m]

            owner = int(rows[-1]) // s
            mean = np.mean(kv[rows], axis=0)

            blocks_by_rank[owner].append(mean)

    # Collect each rank's real compressed blocks.
    per_rank_counts = [
        len(blocks) for blocks in blocks_by_rank
    ]

    # Stage two: concatenate real rows in rank order.
    real_blocks = []

    for blocks in blocks_by_rank:
        if blocks:
            real_blocks.extend(blocks)

    target_size = cp_size * (s // m)

    if len(real_blocks) > target_size:
        raise ValueError("Too many compressed blocks")

    compressed = np.zeros((target_size, c), dtype=dtype)

    if real_blocks:
        compressed[:len(real_blocks)] = np.asarray(
            real_blocks, dtype=dtype
        )

    # IMPORTANT: valid describes the final output buffer,
    # not the intermediate stage-one buffers.
    valid = (
        [True] * len(real_blocks)
        + [False] * (target_size - len(real_blocks))
    )

    return {
        "compressed": compressed,
        "valid": valid,
        "per_rank_counts": per_rank_counts
    }