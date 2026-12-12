import numpy as np


def submission_score(outcomes, penalty_medians):
    for k, solved in enumerate(outcomes):
        if solved:
            return float(penalty_medians[min(k, len(penalty_medians) - 1)])
    return 0.0


def contest_rank(score, human_scores):
    return 1 + sum(s > score for s in human_scores)


def performance_rating(rank, human_ratings, lo=0.0, hi=4000.0, iters=50):
    human_ratings = np.asarray(human_ratings, dtype=float)

    for _ in range(iters):
        mid = (lo + hi) / 2.0

        seed = 1.0 + np.sum(
            1.0 / (1.0 + 10.0 ** ((mid - human_ratings) / 400.0))
        )

        if seed > rank:
            lo = mid
        else:
            hi = mid

    return (lo + hi) / 2.0


def estimate_elo(results, penalty_medians, human_scores, human_ratings,
                 n_samples=100, n_pick=10, seed=0):

    rng = np.random.default_rng(seed)

    ratings = []
    scores = []

    num_problems = len(results)

    for _ in range(n_samples):
        total_score = 0.0

        for p in range(num_problems):
            candidates = results[p]
            n = len(candidates)

            if n == 0:
                continue

            order = rng.permutation(n)[:min(n_pick, n)]

            sampled_outcomes = [candidates[i] for i in order]

            total_score += submission_score(
                sampled_outcomes,
                penalty_medians[p]
            )

        rank = contest_rank(total_score, human_scores)

        rating = performance_rating(rank, human_ratings)

        scores.append(total_score)
        ratings.append(rating)

    return {
        "expected_rating": round(float(np.mean(ratings)), 2),
        "mean_score": round(float(np.mean(scores)), 2),
        "min_rating": round(float(np.min(ratings)), 2),
        "max_rating": round(float(np.max(ratings)), 2)
    }