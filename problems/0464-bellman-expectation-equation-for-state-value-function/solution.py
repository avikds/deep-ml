import numpy as np

def bellman_expectation_value(P, R, policy, gamma):
    """
    Compute the exact state-value function V^pi.
    """
    P = np.asarray(P, dtype=float)
    R = np.asarray(R, dtype=float)
    policy = np.asarray(policy, dtype=float)

    num_states, num_actions, _ = P.shape

    # Policy-weighted transition probabilities
    P_pi = np.sum(policy[:, :, None] * P, axis=1)

    # Expected immediate rewards
    R_pi = np.sum(
        policy[:, :, None] * P * R,
        axis=(1, 2)
    )

    # Solve: (I - gamma * P_pi) V = R_pi
    A = np.eye(num_states) - gamma * P_pi

    V = np.linalg.solve(A, R_pi)

    return V