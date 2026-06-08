import time

import cma
import numpy as np
from loguru import logger

from Metrics.metrics import prauc, f1_score
from Metrics.Ensemble_GA import (
    evaluate_individual_models,
    evaluate_model_consistently,
    inject_synthetic_anomalies,
)


def _normalize_weights(raw_weights):
    """ReLU + L1-normalize → non-negative weights summing to 1."""
    w = np.clip(raw_weights, 0.0, None)
    total = w.sum()
    if total < 1e-8:
        w = np.ones_like(w)
        total = float(len(w))
    return w / total


def _threshold_search_f1(y_scores, y_true, n_thresholds=50):
    """Sweep thresholds in [0.1, 0.9] and return (best_f1, best_threshold)."""
    thresholds = np.linspace(0.1, 0.9, n_thresholds)
    best_f1, best_thresh = 0.0, 0.5
    for thresh in thresholds:
        y_pred = (y_scores >= thresh).astype(int)
        f1_val, *_ = f1_score(y_pred, y_true)
        if f1_val > best_f1:
            best_f1, best_thresh = f1_val, thresh
    return best_f1, best_thresh


def _optimize_weights(X_train, y_train, M, sigma0=0.3, maxiter=200, popsize=None, seed=42):
    """
    Run CMA-ES to find detector weights maximizing train F1 of the weighted sum.

    Pure numerical core — takes score matrices, not datasets — so it can be unit
    tested in isolation (see sanity_check_cmaes.py).

    Returns
    -------
    (best_weights, es, n_evals)
        best_weights : np.ndarray, normalized (non-negative, sums to 1)
        es           : the CMAEvolutionStrategy object (for .result.stop etc.)
        n_evals      : number of fitness evaluations performed
    """
    eval_count = [0]

    def neg_f1(raw_weights):
        # CMA-ES minimises, so return −F1. Fit strictly on the train split.
        w = _normalize_weights(np.asarray(raw_weights))
        y_scores = X_train @ w   # linear weighted sum
        f1_val, _ = _threshold_search_f1(y_scores, y_train)
        eval_count[0] += 1
        return -float(f1_val)

    x0 = np.ones(M) / M   # uniform initialisation — no prior bias toward any detector
    opts = {'maxiter': maxiter, 'seed': seed, 'verbose': -9}  # verbose -9 silences pycma
    if popsize is not None:
        opts['popsize'] = popsize

    es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
    es.optimize(neg_f1)

    return _normalize_weights(es.result.xbest), es, eval_count[0]


def cmaes_ensemble(
    dataset, entity,
    train_data, test_data,
    algorithm_list, trained_models,
    sigma0=0.3,
    maxiter=200,
    popsize=None,
    seed=42,
    threshold_policy='oracle',
):
    """
    CMA-ES ensemble with a linear weighted-sum combiner.

    Optimizes one weight per detector so that the weighted sum of detector
    scores maximizes F1 on the training split.  Final metrics are reported on
    the held-out test split.

    The return tuple mirrors genetic_algorithm() so this function can serve
    as a drop-in replacement in the model-selection pipeline.

    Parameters
    ----------
    dataset, entity : str
        Identifiers used for logging.
    train_data, test_data : Dataset
        Pre-loaded datasets (same objects passed to genetic_algorithm).
    algorithm_list : list[str]
        Ordered list of detector names — defines the weight vector dimension.
    trained_models : dict[str, model]
        Trained detector instances keyed by name.
    sigma0 : float
        Initial CMA-ES step size (spread of initial search distribution).
    maxiter : int
        Maximum CMA-ES iterations (generations).
    popsize : int or None
        CMA-ES population size λ. None uses the pycma default:
        4 + floor(3 * ln(M)).
    seed : int
        Random seed for reproducibility.
    threshold_policy : {'oracle', 'frozen'}
        How the binarisation threshold for the reported test F1 is chosen:
          'oracle' — best-F1 threshold picked on TEST. Leaks test labels, but
                     reproduces RAMSeS's GA exactly (Ensemble_GA.py:346-361), so
                     it is the apples-to-apples number for the GA-vs-CMA-ES
                     comparison. Default, to match the Phase-0 baseline.
          'frozen' — best-F1 threshold picked on TRAIN, frozen, applied to TEST.
                     No leakage → the honest number for the thesis once the GA is
                     re-run under the same policy.
        Both numbers are always logged regardless of this choice.

    Returns
    -------
    10-tuple matching genetic_algorithm():
        best_weights_dict, best_f1, best_pr_auc, best_fitness,
        individual_predictions, base_model_predictions_train,
        base_model_predictions_test, y_true_train, y_true_test, 'cmaes'
    """
    M = len(algorithm_list)
    logger.info(
        f"[CMA-ES] dataset={dataset} entity={entity} | "
        f"M={M} detectors | sigma0={sigma0} maxiter={maxiter} seed={seed}"
    )

    # ------------------------------------------------------------------
    # 1. Collect base detector score matrices
    #    Reuses the same helper functions as GA so data handling is identical.
    # ------------------------------------------------------------------
    logger.info("[CMA-ES] Evaluating individual models on test split...")
    individual_predictions, _, _, _ = evaluate_individual_models(
        algorithm_list, test_data, trained_models
    )

    logger.info("[CMA-ES] Collecting score matrix for train split...")
    y_true_train, base_model_predictions_train, _, _ = evaluate_model_consistently(
        train_data, trained_models, algorithm_list, is_ensemble=True
    )

    # Build test matrix from already-computed individual predictions (no re-inference)
    y_true_test = None
    test_cols = []
    for name in algorithm_list:
        if name in individual_predictions:
            yt, ys = individual_predictions[name]
            test_cols.append(ys)
            if y_true_test is None:
                y_true_test = yt
    base_model_predictions_test = np.array(test_cols).T  # (N_test, M)

    def _clean(X):
        return np.nan_to_num(
            np.array(X, dtype=np.float32),
            nan=0.0, posinf=1.0, neginf=0.0,
        )

    base_model_predictions_train = _clean(base_model_predictions_train)
    base_model_predictions_test = _clean(base_model_predictions_test)

    # Guard against single-class labels (mirrors GA behaviour)
    if len(np.unique(y_true_train)) < 2:
        logger.warning(
            "[CMA-ES] Single class in train labels — injecting synthetic anomalies."
        )
        y_true_train = inject_synthetic_anomalies(y_true_train.copy())

    # ------------------------------------------------------------------
    # 2-3. Optimise detector weights with CMA-ES (fit on the train split).
    #      The numerical core lives in _optimize_weights so it can be unit tested.
    # ------------------------------------------------------------------
    logger.info("[CMA-ES] Starting CMA-ES optimisation...")
    t0 = time.time()
    best_w, es, n_evals = _optimize_weights(
        base_model_predictions_train, y_true_train, M,
        sigma0=sigma0, maxiter=maxiter, popsize=popsize, seed=seed,
    )
    elapsed = time.time() - t0
    logger.info(
        f"[CMA-ES] Finished in {elapsed:.2f}s | {n_evals} fitness evals | "
        f"stop: {es.result.stop}"
    )

    weight_report = {algorithm_list[i]: round(float(best_w[i]), 4) for i in range(M)}
    logger.info(f"[CMA-ES] Best weights: {weight_report}")

    # ------------------------------------------------------------------
    # 4. Threshold handling + metrics.
    #    Compute BOTH thresholding policies so the honest and GA-matched numbers
    #    are always visible; `threshold_policy` only decides which one is returned.
    #    See the docstring for the leakage/fairness rationale.
    # ------------------------------------------------------------------
    y_scores_train = base_model_predictions_train @ best_w
    y_scores_test = base_model_predictions_test @ best_w
    best_pr_auc = prauc(y_true_test, y_scores_test)   # threshold-free, never leaks

    train_f1, train_thresh = _threshold_search_f1(y_scores_train, y_true_train)

    # Honest: freeze the train-chosen threshold and apply it to test (no leakage)
    y_pred_frozen = (y_scores_test >= train_thresh).astype(int)
    test_f1_frozen, *_ = f1_score(y_pred_frozen, y_true_test)

    # GA-matched: oracle threshold chosen on test (reproduces RAMSeS protocol)
    test_f1_oracle, oracle_thresh = _threshold_search_f1(y_scores_test, y_true_test)

    logger.info(f"[CMA-ES] Train F1={train_f1:.4f} (thr={train_thresh:.3f})")
    logger.info(
        f"[CMA-ES] Test  F1 (frozen-thr, honest)    ={test_f1_frozen:.4f} "
        f"| train→test gap={train_f1 - test_f1_frozen:+.4f}"
    )
    logger.info(
        f"[CMA-ES] Test  F1 (oracle-thr, GA-matched)={test_f1_oracle:.4f} "
        f"(thr={oracle_thresh:.3f})"
    )
    logger.info(f"[CMA-ES] Test  PR-AUC={best_pr_auc:.4f} (threshold-free)")

    if threshold_policy == 'frozen':
        best_f1 = test_f1_frozen
    elif threshold_policy == 'oracle':
        best_f1 = test_f1_oracle
    else:
        raise ValueError(f"Unknown threshold_policy: {threshold_policy!r}")

    # ------------------------------------------------------------------
    # 5. Return same 10-tuple shape as genetic_algorithm()
    #    best_weights_dict replaces the list-of-names "best_ensemble"
    # ------------------------------------------------------------------
    best_weights_dict = {algorithm_list[i]: float(best_w[i]) for i in range(M)}

    return (
        best_weights_dict,
        best_f1,
        best_pr_auc,
        best_f1,                       # fitness == best_f1, same convention as GA
        individual_predictions,
        base_model_predictions_train,
        base_model_predictions_test,
        y_true_train,
        y_true_test,
        'cmaes',
    )
