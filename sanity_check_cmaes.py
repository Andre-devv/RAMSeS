"""Standalone sanity check for the CMA-ES weighted-sum ensemble core.

Constructs a synthetic problem where ONE detector is perfect (its score equals
the labels) and the rest are pure noise, then verifies that CMA-ES concentrates
weight on the perfect detector and recovers F1 ≈ 1.

This exercises the optimizer + linear combiner wiring in isolation — no datasets,
no trained models, no inference. If this fails, the bug is in the CMA-ES/combiner
core, not in the data pipeline.

Run:  python sanity_check_cmaes.py
"""
import numpy as np

from Metrics.Ensemble_CMAES import _optimize_weights, _threshold_search_f1


def main():
    rng = np.random.default_rng(0)
    N, M = 500, 6
    perfect_idx = 2

    # Labels: ~12% anomalies (both classes present)
    y = (rng.random(N) < 0.12).astype(int)

    # Score matrix: column `perfect_idx` == labels; every other column is noise
    X = rng.random((N, M)).astype(np.float32)
    X[:, perfect_idx] = y.astype(np.float32)

    best_w, es, n_evals = _optimize_weights(
        X, y, M, sigma0=0.3, maxiter=100, popsize=None, seed=42
    )

    f1, thr = _threshold_search_f1(X @ best_w, y)

    print(f"weights          : {np.round(best_w, 3)}")
    print(f"perfect detector : idx={perfect_idx}, weight={best_w[perfect_idx]:.3f}")
    print(f"recovered F1     : {f1:.4f} @ threshold={thr:.3f}")
    print(f"fitness evals    : {n_evals}")
    print(f"stop criterion   : {es.result.stop}")

    # The perfect detector must dominate the convex combination. With a [0,1] score
    # set, a weight > 0.5 on the perfect column already guarantees linear separability
    # (every anomaly scores >0.5, every normal point <0.5), hence F1 = 1.
    assert best_w.argmax() == perfect_idx, "perfect detector should carry the most weight"
    assert best_w[perfect_idx] > 0.5, "perfect detector should dominate the weighted sum"
    assert f1 > 0.99, "should recover near-perfect F1"

    print("\n✅ SANITY CHECK PASSED — CMA-ES core finds the obvious winner.")


if __name__ == "__main__":
    main()
