import numpy as np


def neg_log_partial_likelihood(beta, X, times, events):
    X = np.asarray(X, dtype=float)
    beta = np.asarray(beta, dtype=float)
    times = np.asarray(times)
    events = np.asarray(events, dtype=bool)

    scores = X @ beta
    loss = 0.0

    for i in np.where(events)[0]:
        risk = times >= times[i]
        risk_scores = scores[risk]

        m = np.max(risk_scores)
        log_sum = m + np.log(np.sum(np.exp(risk_scores - m)))

        loss += log_sum - scores[i]

    return float(loss)


def gradient(beta, X, times, events):
    X = np.asarray(X, dtype=float)
    beta = np.asarray(beta, dtype=float)
    times = np.asarray(times)
    events = np.asarray(events, dtype=bool)

    scores = X @ beta
    grad = np.zeros(X.shape[1], dtype=float)

    for i in np.where(events)[0]:
        risk = times >= times[i]

        risk_X = X[risk]
        risk_scores = scores[risk]

        m = np.max(risk_scores)
        weights = np.exp(risk_scores - m)
        weights /= np.sum(weights)

        expected_X = np.sum(
            risk_X * weights[:, None],
            axis=0
        )

        grad += expected_X - X[i]

    return grad


def fit_cox(X, times, events, lr=0.1, n_iter=500):
    X = np.asarray(X, dtype=float)

    beta = np.zeros(X.shape[1], dtype=float)

    for _ in range(n_iter):
        beta -= lr * gradient(beta, X, times, events)

    return beta


def hazard_ratio(beta):
    return np.exp(np.asarray(beta, dtype=float))