import numpy as np


def transe_distance(E, R, triples):
    E = np.asarray(E, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    triples = np.asarray(triples, dtype=np.int64)

    h = triples[:, 0]
    r = triples[:, 1]
    t = triples[:, 2]

    diff = E[h] + R[r] - E[t]
    return np.linalg.norm(diff, axis=1)


def corrupt_triples(triples, replacements, mode):
    result = np.array(triples, copy=True)
    replacements = np.asarray(replacements, dtype=np.int64)

    if mode == "head":
        result[:, 0] = replacements
    elif mode == "tail":
        result[:, 2] = replacements
    else:
        raise ValueError("mode must be 'head' or 'tail'")

    return result


def margin_loss(d_pos, d_neg, margin):
    d_pos = np.asarray(d_pos)
    d_neg = np.asarray(d_neg)

    return float(np.maximum(0.0, margin + d_pos - d_neg).mean())


def transe_step(E, R, pos, neg, margin, lr):
    E = np.asarray(E, dtype=np.float64).copy()
    R = np.asarray(R, dtype=np.float64).copy()

    pos = np.asarray(pos, dtype=np.int64)
    neg = np.asarray(neg, dtype=np.int64)

    n = len(pos)

    if n == 0:
        return E, R, 0.0

    # Positive triple distances
    hp, rp, tp = pos[:, 0], pos[:, 1], pos[:, 2]
    dp = E[hp] + R[rp] - E[tp]
    d_pos = np.linalg.norm(dp, axis=1)

    # Negative triple distances
    hn, rn, tn = neg[:, 0], neg[:, 1], neg[:, 2]
    dn = E[hn] + R[rn] - E[tn]
    d_neg = np.linalg.norm(dn, axis=1)

    # Loss before the update
    loss_before = margin_loss(d_pos, d_neg, margin)

    # Find triples with an active hinge
    active = (margin + d_pos - d_neg) > 0

    if np.any(active):
        gp = np.zeros_like(dp)
        gn = np.zeros_like(dn)

        mask_p = d_pos > 1e-12
        mask_n = d_neg > 1e-12

        gp[mask_p] = dp[mask_p] / d_pos[mask_p, None]
        gn[mask_n] = dn[mask_n] / d_neg[mask_n, None]

        gp *= active[:, None]
        gn *= active[:, None]

        grad_E = np.zeros_like(E)
        grad_R = np.zeros_like(R)

        # Positive triples
        np.add.at(grad_E, hp, gp)
        np.add.at(grad_R, rp, gp)
        np.add.at(grad_E, tp, -gp)

        # Negative triples
        np.add.at(grad_E, hn, -gn)
        np.add.at(grad_R, rn, -gn)
        np.add.at(grad_E, tn, gn)

        # Mean-loss gradient descent update
        E -= lr * grad_E / n
        R -= lr * grad_R / n

    # Normalize every entity embedding to unit L2 norm
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    E /= np.maximum(norms, 1e-12)

    return E, R, float(loss_before)


def rank_tail(E, R, h, r, t):
    E = np.asarray(E, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)

    target = E[h] + R[r]

    distances = np.linalg.norm(target[None, :] - E, axis=1)

    true_distance = distances[t]

    return int(1 + np.sum(distances < true_distance))