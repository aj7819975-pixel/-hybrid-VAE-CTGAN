"""Compare VAE decoder conditioning on excluded training folds, never test rows."""

from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.calibration_selection import (
    _candidate_improves, _classification_scores, _paired_accuracy_lower_bound,
    summarize_candidate,
)
from src.evaluator import excluded_prediction_target_proxies
from src.reproducibility import get_config_seed
from src.tstr_confusion_matrix import _random_forest


def select_decoder_conditioning(engine, training_df, *, tstr_features=None, checkpoint_dir=None):
    """Keep the incumbent unless the other decoder passes paired utility checks.

    Each mode gets its own fold-fitted VAE, CTGAN, encoders and calibration
    profiles. Both modes use the same fit/scored rows, seeds, sample counts,
    classifier and features. Child fits cannot recursively select models.
    """
    model = engine.model_config
    incumbent_mode = bool(model.get("hybrid_decoder_conditioning", False))
    names = {False: "plain_decoder", True: "class_conditioned_decoder"}
    target = engine.calibration_profile.get("target_column")
    report = {
        "status": "skipped", "reference": "training_out_of_fold",
        "test_used_for_selection": False, "training_rows": len(training_df),
        "target_column": target, "selected": names[incumbent_mode],
        "candidates": [], "reason": "Decoder comparison requires a categorical target and CTGAN target conditioning.",
    }
    if engine.split_profile.get("validation_mode") == "explicit_no_validation":
        report["reason"] = "An explicit zero validation fraction disables automatic decoder comparison."
        return report
    if (target not in engine.categorical_cols or not model.get("hybrid_target_conditioning", False)):
        return report
    max_rows = int(model.get("decoder_conditioning_cv_max_rows", 500))
    if len(training_df) > max_rows:
        report["reason"] = f"Decoder comparison is limited to {max_rows} training rows."
        return report
    data = training_df.reset_index(drop=True)
    actual = data[target].fillna("Missing").astype(str)
    support = actual.value_counts()
    report["class_support"] = {str(label): int(count) for label, count in support.items()}
    minimum_support = max(3, int(model.get("calibration_validation_min_class_rows", 5)))
    if len(support) < 2 or int(support.min()) < minimum_support:
        report["reason"] = f"Every training class requires at least {minimum_support} real examples."
        return report
    features = [column for column in data if column != target]
    if tstr_features is not None:
        features = list(dict.fromkeys(column for column in tstr_features if column in features))
    if not features:
        report["reason"] = "No prediction features remain."
        return report
    confidence = float(model.get("calibration_validation_confidence", .95))
    minimum_gain = float(model.get("calibration_validation_min_gain", 1.0))
    recall_drop = float(model.get("calibration_validation_max_class_recall_drop", 0.0))
    if not np.isfinite(confidence) or not .5 < confidence < 1:
        raise ValueError("calibration_validation_confidence must be between 0.5 and 1.")
    if not np.isfinite(minimum_gain) or minimum_gain < 0:
        raise ValueError("calibration_validation_min_gain must be finite and nonnegative.")
    if not np.isfinite(recall_drop) or not 0 <= recall_drop <= 100:
        raise ValueError("calibration_validation_max_class_recall_drop must be between 0 and 100.")
    seed = get_config_seed(engine.config)
    repeats = max(1, min(3, int(model.get("decoder_conditioning_cv_generation_repeats", 2))))
    seeds = [seed + repeat for repeat in range(repeats)]
    samples = max(100, int(model.get("calibration_validation_samples", 2000)))
    modes = [incumbent_mode, not incumbent_mode]
    predictions = {mode: np.empty((repeats, len(data)), dtype=object) for mode in modes}
    base_config = deepcopy(engine.config)
    folds = []
    for fold, (fit_indices, score_indices) in enumerate(
        StratifiedKFold(3, shuffle=True, random_state=seed).split(data, actual), start=1,
    ):
        fit_frame, score_frame = data.iloc[fit_indices], data.iloc[score_indices]
        excluded = excluded_prediction_target_proxies(fit_frame, target, features)
        fold_features = [column for column in features if column not in excluded]
        if not fold_features:
            report["reason"] = "No prediction features remain in a training fold."
            return report
        real_x = pd.get_dummies(score_frame[fold_features].fillna("Missing"))
        for mode in modes:
            child_config = deepcopy(base_config)
            child_config.setdefault("model", {}).update({
                "target_column": target, "hybrid_decoder_conditioning": mode,
                "decoder_conditioning_validation": False, "calibration_validation": False,
                "small_data_cross_validation": False, "information_diagnostics": False,
                "hybrid_verbose": False,
            })
            if engine.progress_callback:
                engine.progress_callback({
                    "stage": "decoder_conditioning_validation", "fold": fold,
                    "total_folds": 3, "candidate": names[mode], "phase": "training",
                })
            child = type(engine)(child_config, device=engine.device)
            last_update = time.monotonic()

            def training_progress(event):
                nonlocal last_update
                now = time.monotonic()
                if engine.progress_callback and now - last_update >= 20:
                    engine.progress_callback({
                        "stage": "decoder_conditioning_validation", "fold": fold,
                        "total_folds": 3, "candidate": names[mode], "phase": "training",
                        "component": event["stage"], "epoch": event.get("epoch"),
                    })
                    last_update = now

            child.fit(fit_frame, progress_callback=training_progress)
            for repeat, generation_seed in enumerate(seeds):
                synthetic = child.generate(samples, seed=generation_seed)
                synth_x = pd.get_dummies(synthetic[fold_features].fillna("Missing"))
                predictions[mode][repeat, score_indices] = _random_forest().fit(
                    synth_x, synthetic[target].fillna("Missing").astype(str),
                ).predict(real_x.reindex(columns=synth_x.columns, fill_value=0))
            if checkpoint_dir is not None:
                child.save(Path(checkpoint_dir) / f"fold_{fold}_{names[mode]}")
            del child
            if engine.progress_callback:
                engine.progress_callback({
                    "stage": "decoder_conditioning_validation", "fold": fold,
                    "total_folds": 3, "candidate": names[mode], "phase": "complete",
                })
        folds.append({
            "fold": fold, "training_rows": len(fit_indices), "scored_rows": len(score_indices),
            "training_class_support": actual.iloc[fit_indices].value_counts().to_dict(),
            "scored_class_support": actual.iloc[score_indices].value_counts().to_dict(),
            "excluded_target_proxies": excluded,
        })
    classes = sorted(actual.unique())
    results = []
    for mode in modes:
        scores = [{"seed": generation_seed, **_classification_scores(actual, predicted, classes)}
                  for generation_seed, predicted in zip(seeds, predictions[mode])]
        candidate = summarize_candidate(names[mode], {"hybrid_decoder_conditioning": mode},
                                        scores, report["class_support"])
        candidate["accuracy_gain_lower_bound_pct"] = (0.0 if mode == incumbent_mode else
            _paired_accuracy_lower_bound(actual, predictions[incumbent_mode], predictions[mode],
                                         seed, confidence, 1))
        results.append(candidate)
    incumbent, alternative = results
    selected = (alternative if _candidate_improves(alternative, incumbent, incumbent, minimum_gain, recall_drop)
                else incumbent)
    # The parent is only changed after every fold and acceptance check finishes.
    engine.config = deepcopy(base_config)
    engine.config.setdefault("model", {}).update(selected["settings"])
    report.update({
        "status": "completed", "reason": "", "selected": selected["name"], "candidates": results,
        "folds": folds, "generation_seeds": seeds, "samples_per_seed": samples,
        "tstr_features": features, "confidence": confidence, "minimum_gain_pct": minimum_gain,
        "max_class_recall_drop_pct": recall_drop, "bootstrap_unit": "real_out_of_fold_row",
        "bootstrap_stratification": "target_class", "bootstrap_repetitions": 2000,
        "comparison_correction": "one alternative decoder",
        "selection_metrics": ["accuracy", "weighted_f1", "macro_f1", "macro_recall"],
    })
    return report
