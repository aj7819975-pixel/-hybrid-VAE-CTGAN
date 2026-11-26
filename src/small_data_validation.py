"""Training-only out-of-fold calibration and real-data reference scores.

Every scored real row is excluded from that fold's VAE, CTGAN, preprocessing,
class frequencies and dependency templates. Generation seeds are replications,
not extra real observations. Final test and external validation rows are never
accepted by this function.
"""

from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.calibration_selection import (
    CALIBRATION_CANDIDATES, _candidate_improves, _classification_scores,
    _decoded_categories, _paired_accuracy_lower_bound, summarize_candidate,
)
from src.evaluator import excluded_prediction_target_proxies
from src.reproducibility import get_config_seed
from src.tstr_confusion_matrix import _random_forest


# Bound training/evaluation time and the number of strategies being selected.
SMALL_DATA_CANDIDATE_NAMES = {"incumbent", "decoder_only", "stronger_joint", "balanced_sample_joint"}


def select_small_data_calibration(engine, training_df, *, tstr_features=None):
    model = engine.model_config
    target = engine.calibration_profile.get("target_column")
    report = {
        "reference": "training_out_of_fold", "test_used_for_selection": False,
        "training_rows": len(training_df), "validation_rows": len(training_df),
        "target_column": target, "selected": "incumbent", "candidates": [],
        "status": "skipped", "reason": "Insufficient training class support for out-of-fold selection.",
    }
    if target not in training_df or len(training_df) > int(model.get("small_data_cv_max_rows", 500)):
        return report
    data = training_df.reset_index(drop=True)
    actual = data[target].fillna("Missing").astype(str)
    support = actual.value_counts()
    minimum_support = max(3, int(model.get("calibration_validation_min_class_rows", 5)))
    report["class_support"] = {str(label): int(count) for label, count in support.items()}
    if len(support) < 2 or int(support.min()) < minimum_support:
        return report
    features = [c for c in data if c != target]
    if tstr_features is not None:
        features = list(dict.fromkeys(c for c in tstr_features if c in features))
    if not features:
        return report
    confidence = float(model.get("calibration_validation_confidence", .95))
    minimum_gain = float(model.get("calibration_validation_min_gain", 1.0))
    max_recall_drop = float(model.get("calibration_validation_max_class_recall_drop", 0.0))
    if not np.isfinite(confidence) or not .5 < confidence < 1:
        raise ValueError("calibration_validation_confidence must be between 0.5 and 1.")
    if not np.isfinite(minimum_gain) or minimum_gain < 0:
        raise ValueError("calibration_validation_min_gain must be finite and nonnegative.")
    if not np.isfinite(max_recall_drop) or not 0 <= max_recall_drop <= 100:
        raise ValueError("calibration_validation_max_class_recall_drop must be between 0 and 100.")
    folds = min(3, int(support.min()))
    repetitions = max(1, min(3, int(model.get("small_data_cv_generation_repeats", 2))))
    seed = get_config_seed(engine.config)
    seeds = [seed + i for i in range(repetitions)]
    samples = max(100, int(model.get("calibration_validation_samples", 2000)))
    candidates = [(name, settings) for name, settings in CALIBRATION_CANDIDATES
                  if name in SMALL_DATA_CANDIDATE_NAMES]
    predictions = {name: np.empty((repetitions, len(data)), dtype=object) for name, _ in candidates}
    real_predictions = np.empty(len(data), dtype=object)
    majority_predictions = np.empty(len(data), dtype=object)
    base_config = deepcopy(engine.config)
    split_reports = []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (fit_indices, score_indices) in enumerate(splitter.split(data, actual), start=1):
        fold_config = deepcopy(base_config)
        fold_config["model"].update({
            "target_column": target, "calibration_validation": False,
            "small_data_cross_validation": False, "information_diagnostics": False,
            "decoder_conditioning_validation": False,
            "hybrid_verbose": False,
        })
        child = type(engine)(fold_config, device=engine.device)
        fit_frame, score_frame = data.iloc[fit_indices], data.iloc[score_indices]
        excluded = excluded_prediction_target_proxies(fit_frame, target, features)
        fold_features = [column for column in features if column not in excluded]
        if not fold_features:
            report["reason"] = "No prediction features remain in a training fold."
            return report
        if engine.progress_callback:
            engine.progress_callback({"stage": "small_data_validation", "fold": fold,
                                      "total_folds": folds, "phase": "training"})
        child.fit(fit_frame, progress_callback=lambda event: None)
        fold_base_config = deepcopy(child.config)
        real_x = pd.get_dummies(score_frame[fold_features].fillna("Missing"))
        # Reference models use the same excluded rows and features. Their scores
        # contextualize TSTR; they never enter generation-strategy selection.
        train_x = pd.get_dummies(fit_frame[fold_features].fillna("Missing"))
        real_predictions[score_indices] = _random_forest().fit(
            train_x, actual.iloc[fit_indices],
        ).predict(real_x.reindex(columns=train_x.columns, fill_value=0))
        majority_predictions[score_indices] = actual.iloc[fit_indices].value_counts().index[0]
        raw_batches = [child._generate_uncalibrated(samples, seed=s) for s in seeds]
        for name, settings in candidates:
            child.config = deepcopy(fold_base_config)
            child.config["model"].update(settings)
            for repeat, (generation_seed, (raw, probabilities)) in enumerate(zip(seeds, raw_batches)):
                decoded = _decoded_categories(child, raw, probabilities, generation_seed)
                synthetic = child._calibrate_synthetic(decoded, seed=generation_seed,
                                                       category_probabilities=probabilities)
                synth_x = pd.get_dummies(synthetic[fold_features].fillna("Missing"))
                predicted = _random_forest().fit(
                    synth_x, synthetic[target].fillna("Missing").astype(str),
                ).predict(real_x.reindex(columns=synth_x.columns, fill_value=0))
                predictions[name][repeat, score_indices] = predicted
        split_reports.append({
            "fold": fold, "training_rows": len(fit_indices), "scored_rows": len(score_indices),
            "training_class_support": actual.iloc[fit_indices].value_counts().to_dict(),
            "scored_class_support": actual.iloc[score_indices].value_counts().to_dict(),
            "excluded_target_proxies": excluded,
        })
        del child
        if engine.progress_callback:
            engine.progress_callback({"stage": "small_data_validation", "fold": fold,
                                      "total_folds": folds, "phase": "complete"})
    classes = sorted(actual.unique())
    results = []
    for name, settings in candidates:
        scores = [{"seed": s, **_classification_scores(actual, predicted, classes)}
                  for s, predicted in zip(seeds, predictions[name])]
        result = summarize_candidate(name, settings, scores, report["class_support"])
        result["accuracy_gain_lower_bound_pct"] = (0.0 if name == "incumbent" else
            _paired_accuracy_lower_bound(actual, predictions["incumbent"], predictions[name],
                                         seed, confidence, len(candidates) - 1))
        results.append(result)
    incumbent = selected = results[0]
    for candidate in results[1:]:
        if _candidate_improves(candidate, incumbent, selected, minimum_gain, max_recall_drop):
            selected = candidate
    engine.config = deepcopy(base_config)
    engine.config["model"].update(selected["settings"])
    report.update({
        "status": "completed", "reason": "", "selected": selected["name"], "candidates": results,
        "folds": split_reports, "generation_seeds": seeds, "samples_per_seed": samples,
        "tstr_features": features, "bootstrap_unit": "real_out_of_fold_row",
        "bootstrap_stratification": "target_class", "bootstrap_repetitions": 2000,
        "comparison_correction": "Bonferroni over alternative strategies",
        "confidence": confidence, "minimum_gain_pct": minimum_gain,
        "max_class_recall_drop_pct": max_recall_drop,
        "selection_metrics": ["accuracy", "weighted_f1", "macro_f1", "macro_recall"],
        "reference_models": {
            "reference": "same_training_out_of_fold_rows",
            "used_for_selection": False,
            "real_trained": _classification_scores(actual, real_predictions, classes),
            "majority_class": _classification_scores(actual, majority_predictions, classes),
        },
    })
    return report
