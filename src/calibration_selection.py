"""Choose generation calibration on development data, never the final holdout."""

from copy import deepcopy
import hashlib
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

from src.evaluator import excluded_prediction_target_proxies
from src.reproducibility import get_config_seed
from src.tstr_confusion_matrix import _random_forest


# Compare a small, fixed set of strategies. Seeds are shared across strategies;
# they are replication seeds, not another hyperparameter to optimize.
CALIBRATION_CANDIDATES = (
    ("incumbent", {}),
    ("decoder_only", {"quality_calibration": False}),
    ("sample_decoder", {"quality_calibration": False, "hybrid_categorical_sampling": "sample"}),
    ("legacy_calibration", {
        "quality_calibration": True, "category_calibration_mode": "random",
        "correlation_calibration_mode": "random", "dependency_donor_sampling": "random",
        "dependency_calibration_strength": 0.5, "calibration_noise_scale": 0.1,
    }),
    ("preserve_decoder", {
        "category_calibration_mode": "confidence",
        "correlation_calibration_mode": "preserve",
        "dependency_calibration_strength": 0.0,
        "calibration_noise_scale": 0.02,
    }),
    ("preserve_joint", {
        "category_calibration_mode": "confidence",
        "correlation_calibration_mode": "preserve",
        "dependency_donor_sampling": "nearest",
        "dependency_calibration_strength": 0.3,
        "calibration_noise_scale": 0.02,
    }),
    ("stronger_joint", {
        "category_calibration_mode": "confidence",
        "correlation_calibration_mode": "preserve",
        "dependency_donor_sampling": "nearest",
        "dependency_calibration_strength": 0.7,
        "calibration_noise_scale": 0.02,
    }),
    ("sample_joint", {
        "hybrid_categorical_sampling": "sample",
        "category_calibration_mode": "confidence",
        "correlation_calibration_mode": "preserve",
        "dependency_donor_sampling": "nearest",
        "dependency_calibration_strength": 0.3,
        "calibration_noise_scale": 0.02,
    }),
    ("balanced_joint", {
        "synthetic_target_distribution": "balanced",
        "category_calibration_mode": "confidence",
        "correlation_calibration_mode": "preserve",
        "dependency_donor_sampling": "nearest",
        "dependency_calibration_strength": 0.7,
        "calibration_noise_scale": 0.02,
    }),
    ("balanced_sample_joint", {
        "synthetic_target_distribution": "balanced",
        "hybrid_categorical_sampling": "sample",
        "category_calibration_mode": "confidence",
        "correlation_calibration_mode": "preserve",
        "dependency_donor_sampling": "nearest",
        "dependency_calibration_strength": 0.3,
        "calibration_noise_scale": 0.02,
    }),
    # --- Extended candidates added for improved accuracy ---
    # stronger_correlation: pushes harder on inter-feature correlation
    # matching while also strengthening dependency blending.  Useful on
    # structured tabular datasets where numeric relationships are the
    # primary signal for the downstream classifier.
    ("stronger_correlation", {
        "category_calibration_mode": "confidence",
        "correlation_calibration_mode": "preserve",
        "correlation_calibration_strength": 0.70,
        "dependency_donor_sampling": "nearest",
        "dependency_calibration_strength": 0.50,
        "calibration_noise_scale": 0.02,
    }),
    # full_preserve: maximum structure preservation — tight correlation,
    # nearest-donor dependency blending, and low noise.  Best for
    # well-structured datasets where the training manifold is dense.
    ("full_preserve", {
        "category_calibration_mode": "confidence",
        "correlation_calibration_mode": "preserve",
        "correlation_calibration_strength": 0.80,
        "dependency_donor_sampling": "nearest",
        "dependency_calibration_strength": 0.80,
        "calibration_noise_scale": 0.01,
    }),
)


def _decoded_categories(engine, raw, probabilities, seed):
    """Compare categorical sampling using the same CTGAN latent draws."""
    frame = raw.copy(deep=True)
    mode = engine.model_config.get("hybrid_categorical_sampling", "argmax")
    if mode not in {"argmax", "sample"}:
        raise ValueError("hybrid_categorical_sampling must be 'argmax' or 'sample'.")
    rng = np.random.default_rng(seed)
    for column, scores in probabilities.items():
        weights = scores.to_numpy(dtype=float)
        if mode == "sample":
            indices = (rng.random(len(weights))[:, None] > weights.cumsum(axis=1)).sum(axis=1)
            indices = np.minimum(indices, weights.shape[1] - 1)
        else:
            indices = weights.argmax(axis=1)
        # The decoder draws for every categorical field before overriding the
        # explicit condition. Consume that draw here too, preserving later RNG
        # positions even when the target is not the last categorical field.
        if column != engine.condition_target_column:
            frame[column] = scores.columns.to_numpy()[indices]
    return frame


def _paired_accuracy_lower_bound(actual, reference, candidate, seed, confidence, comparisons):
    """Bootstrap real rows jointly across seeds, with a multiple-comparison guard.

    Generation repetitions are not independent real test observations. Average
    their paired correctness differences per real row before resampling rows.
    Multinomial counts give the exact same bootstrap-mean distribution without
    allocating a bootstrap-by-validation-row matrix for large datasets.
    """
    reference_correct = np.asarray(reference) == actual.to_numpy()[None, :]
    candidate_correct = np.asarray(candidate) == actual.to_numpy()[None, :]
    differences = candidate_correct.mean(axis=0) - reference_correct.mean(axis=0)
    rng = np.random.default_rng(seed)
    bootstrap_means = np.zeros(2000)
    # Resample paired real rows within each class. This retains minority-class
    # support in every replicate without treating generation seeds as rows.
    for label in actual.unique():
        group = differences[actual.to_numpy() == label]
        values, counts = np.unique(group, return_counts=True)
        draws = rng.multinomial(len(group), counts / len(group), size=2000)
        bootstrap_means += draws @ values / len(actual)
    alpha = (1.0 - confidence) / max(1, comparisons)
    return float(100.0 * np.quantile(bootstrap_means, alpha))


def _classification_scores(actual, predicted, classes):
    """Measure correct predictions for every real validation class."""
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    per_class = {}
    for label in classes:
        positive = actual == label
        support = int(positive.sum())
        tp = int(np.sum(positive & (predicted == label)))
        per_class[label] = {
            "support": support, "tp": tp, "fn": support - tp,
            "recall_pct": 100.0 * tp / support if support else 0.0,
        }
    return {
        "accuracy_pct": 100.0 * accuracy_score(actual, predicted),
        "f1_pct": 100.0 * f1_score(actual, predicted, average="weighted", zero_division=0),
        "macro_f1_pct": 100.0 * f1_score(
            actual, predicted, labels=classes, average="macro", zero_division=0,
        ),
        "macro_recall_pct": 100.0 * recall_score(
            actual, predicted, labels=classes, average="macro", zero_division=0,
        ),
        "per_class": per_class,
    }


def _candidate_improves(candidate, incumbent, selected, minimum_gain, max_recall_drop):
    """Reject an aggregate gain that hides poorer class detection."""
    reasons = []
    if candidate["selection_score"] <= incumbent["selection_score"] + minimum_gain:
        reasons.append("Insufficient improvement over the incumbent.")
    if candidate["selection_score"] <= selected["selection_score"]:
        reasons.append("Does not exceed the best eligible candidate.")
    if candidate["accuracy_gain_lower_bound_pct"] <= 0.0:
        reasons.append("Accuracy gain is not supported by the paired bootstrap.")
    for key in ("mean_accuracy_pct", "mean_f1_pct", "mean_macro_recall_pct", "mean_macro_f1_pct"):
        if candidate[key] + 1e-9 < incumbent[key]:
            reasons.append(f"{key} decreases.")
    for label, reference in incumbent["per_class"].items():
        if candidate["per_class"][label]["mean_recall_pct"] + max_recall_drop + 1e-9 < reference["mean_recall_pct"]:
            reasons.append(f"Class {label} recall decreases beyond the permitted tolerance.")
    candidate["selection_reasons"] = reasons
    return not reasons


def summarize_candidate(name, settings, scores, class_support):
    """Use the same metrics and real class counts for held-out and OOF checks."""
    result = {"name": name, "settings": settings, "scores": scores}
    for metric in ("accuracy_pct", "f1_pct", "macro_f1_pct", "macro_recall_pct"):
        result[f"mean_{metric}"] = float(np.mean([score[metric] for score in scores]))
    result["per_class"] = {
        label: {
            "support": support,
            "mean_tp": float(np.mean([score["per_class"][label]["tp"] for score in scores])),
            "mean_fn": float(np.mean([score["per_class"][label]["fn"] for score in scores])),
            "mean_recall_pct": float(np.mean([score["per_class"][label]["recall_pct"] for score in scores])),
        } for label, support in class_support.items()
    }
    result["selection_score"] = float(np.mean([
        result["mean_accuracy_pct"], result["mean_f1_pct"],
        result["mean_macro_f1_pct"], result["mean_macro_recall_pct"],
    ]))
    return result


def has_unconfirmed_gain(report, minimum_accuracy_gain=5.0):
    """Identify a sizable validation gain that needs more independent checking.

    This does not accept the candidate or weaken its bootstrap threshold. It
    only triggers the training-only OOF check on small datasets.
    """
    minimum_accuracy_gain = float(minimum_accuracy_gain)
    if not np.isfinite(minimum_accuracy_gain) or minimum_accuracy_gain < 0:
        raise ValueError("small_data_cv_min_practical_gain must be finite and nonnegative.")
    candidates = report.get("candidates", [])
    if report.get("status") != "completed" or report.get("selected") != "incumbent" or not candidates:
        return False
    incumbent = candidates[0]
    tolerance = float(report.get("max_class_recall_drop_pct", 0.0))
    for candidate in candidates[1:]:
        if candidate["mean_accuracy_pct"] < incumbent["mean_accuracy_pct"] + minimum_accuracy_gain:
            continue
        if candidate.get("accuracy_gain_lower_bound_pct", 0.0) > 0:
            continue
        if any(candidate[key] < incumbent[key] for key in (
            "mean_f1_pct", "mean_macro_f1_pct", "mean_macro_recall_pct",
        )):
            continue
        if any(candidate["per_class"][label]["mean_recall_pct"] + tolerance < reference["mean_recall_pct"]
               for label, reference in incumbent["per_class"].items()):
            continue
        if any(alternative["accuracy_pct"] <= reference["accuracy_pct"]
               for reference, alternative in zip(incumbent["scores"], candidate["scores"])):
            continue
        return True
    return False


def select_calibration(engine, training_df, validation_df, *, tstr_features=None):
    """Select calibration by validation accuracy, F1, and class recall.

    Only training rows supply frequencies, templates, and proxy exclusion.
    Validation rows score candidates; no real test data is accepted here.
    The incumbent wins ties and stays active unless a candidate improves by
    the configured minimum without reducing accuracy, weighted/macro F1, or
    macro recall. Per-class recall must also stay within its allowed drop.
    A paired bootstrap must also support a positive accuracy gain after
    correcting for the number of alternative strategies being compared.
    """
    started = time.perf_counter()
    target = engine.calibration_profile.get("target_column")
    report = {
        "reference": "validation", "test_used_for_selection": False,
        "training_rows": len(training_df),
        "validation_rows": 0 if validation_df is None else len(validation_df),
        "target_column": target, "selected": "incumbent", "candidates": [],
    }
    if (validation_df is None or len(validation_df) < 10 or target is None
            or target not in training_df or target not in validation_df
            or validation_df[target].nunique(dropna=False) < 2):
        report["status"] = "skipped"
        report["reason"] = "At least ten validation rows and two target classes are required."
        return report

    available = [c for c in training_df if c != target and c in validation_df]
    features = available if tstr_features is None else list(dict.fromkeys(
        c for c in tstr_features if c in available
    ))
    excluded = excluded_prediction_target_proxies(training_df, target, features)
    features = [c for c in features if c not in excluded]
    report.update({"tstr_features": features, "excluded_target_proxies": excluded})
    if not features:
        report.update({"status": "skipped", "reason": "No prediction features remain."})
        return report

    training_classes = set(training_df[target].fillna("Missing").astype(str))
    support = validation_df[target].fillna("Missing").astype(str).value_counts()
    minimum_support = max(1, int(engine.model_config.get("calibration_validation_min_class_rows", 5)))
    report["class_support"] = {str(label): int(count) for label, count in support.items()}
    if set(support.index) != training_classes or int(support.min()) < minimum_support:
        report.update({
            "status": "skipped",
            "reason": f"Validation must contain every training class with at least {minimum_support} real rows per class.",
        })
        if engine.model_config.get("information_diagnostics", True):
            # A skipped search should still explain the available predictive
            # signal. Fit only the real training partition; never fit on the
            # validation rows and never use this diagnostic to choose settings.
            train_x = pd.get_dummies(training_df[features].fillna("Missing"))
            validation_x = pd.get_dummies(validation_df[features].fillna("Missing"))
            train_y = training_df[target].fillna("Missing").astype(str)
            actual = validation_df[target].fillna("Missing").astype(str)
            classes = sorted(training_classes | set(actual))
            predicted = _random_forest().fit(train_x, train_y).predict(
                validation_x.reindex(columns=train_x.columns, fill_value=0))
            report["validation_reference"] = {
                "reference": "validation", "used_for_selection": False,
                "real_trained": _classification_scores(actual, predicted, classes),
                "majority_class": _classification_scores(
                    actual, np.repeat(train_y.mode().iloc[0], len(actual)), classes,
                ),
                "training_class_support": {str(k): int(v) for k, v in train_y.value_counts().items()},
                "note": "A diagnostic reference, not an accuracy ceiling. Rare validation classes make utility estimates uncertain.",
            }
        return report

    original_config = engine.config
    base_config = deepcopy(original_config)
    model = base_config.get("model", {})
    samples = max(100, int(model.get("calibration_validation_samples", 2000)))
    repetitions = max(1, min(5, int(model.get("calibration_validation_repeats", 3))))
    seeds = [get_config_seed(base_config) + i for i in range(repetitions)]
    minimum_gain = float(model.get("calibration_validation_min_gain", 1.0))
    if not np.isfinite(minimum_gain) or minimum_gain < 0:
        raise ValueError("calibration_validation_min_gain must be finite and nonnegative.")
    confidence = float(model.get("calibration_validation_confidence", 0.95))
    if not np.isfinite(confidence) or not 0.5 < confidence < 1:
        raise ValueError("calibration_validation_confidence must be between 0.5 and 1.")
    max_recall_drop = float(model.get("calibration_validation_max_class_recall_drop", 0.0))
    if not np.isfinite(max_recall_drop) or not 0 <= max_recall_drop <= 100:
        raise ValueError("calibration_validation_max_class_recall_drop must be between 0 and 100.")
    report.update({
        "samples_per_seed": samples, "seeds": seeds, "minimum_gain_pct": minimum_gain,
        "confidence": confidence, "bootstrap_unit": "real_validation_row",
        "bootstrap_repetitions": 2000,
        "bootstrap_stratification": "target_class",
        "comparison_correction": "Bonferroni over alternative strategies",
        "selection_metrics": ["accuracy", "weighted_f1", "macro_f1", "macro_recall"],
        "max_class_recall_drop_pct": max_recall_drop,
    })
    actual = validation_df[target].fillna("Missing").astype(str)
    classes = sorted(actual.unique())
    report["class_support"] = {label: int((actual == label).sum()) for label in classes}
    real_x = pd.get_dummies(validation_df[features].fillna("Missing"))
    prediction_cache = {}
    cache_hits = 0

    def predict(frame):
        # Cache the actual classifier inputs, including labels and row order.
        # Settings that produce identical data must not fit another forest.
        nonlocal cache_hits
        x = pd.get_dummies(frame[features].fillna("Missing"))
        y = frame[target].fillna("Missing").astype(str)
        digest = hashlib.sha256()
        digest.update(repr([(str(c), str(t)) for c, t in x.dtypes.items()]).encode())
        digest.update(pd.util.hash_pandas_object(x, index=False).values.tobytes())
        digest.update(pd.util.hash_pandas_object(y, index=False).values.tobytes())
        key = digest.digest()
        if key not in prediction_cache:
            prediction_cache[key] = _random_forest().fit(x, y).predict(
                real_x.reindex(columns=x.columns, fill_value=0))
        else:
            cache_hits += 1
        return prediction_cache[key]

    try:
        # Cache decoded records so every strategy sees identical latent draws.
        raw_batches = [engine._generate_uncalibrated(samples, seed=seed) for seed in seeds]
        results = []
        reference_predictions = None
        for name, settings in CALIBRATION_CANDIDATES:
            engine.config = deepcopy(base_config)
            engine.config.setdefault("model", {}).update(settings)
            scores = []
            predictions_by_seed = []
            for seed, (raw, probabilities) in zip(seeds, raw_batches):
                decoded = _decoded_categories(engine, raw, probabilities, seed)
                synthetic = engine._calibrate_synthetic(
                    decoded, seed=seed, category_probabilities=probabilities,
                )
                predictions = predict(synthetic)
                predictions_by_seed.append(predictions)
                scores.append({
                    "seed": seed,
                    **_classification_scores(actual, predictions, classes),
                })
            result = summarize_candidate(name, settings, scores, report["class_support"])
            if reference_predictions is None:
                reference_predictions = predictions_by_seed
                result["accuracy_gain_lower_bound_pct"] = 0.0
            else:
                result["accuracy_gain_lower_bound_pct"] = _paired_accuracy_lower_bound(
                    actual, reference_predictions, predictions_by_seed,
                    get_config_seed(base_config), confidence, len(CALIBRATION_CANDIDATES) - 1,
                )
            results.append(result)
            if engine.progress_callback:
                engine.progress_callback({
                    "stage": "calibration_validation", "candidate": name,
                    "completed": len(results), "total": len(CALIBRATION_CANDIDATES),
                    "accuracy_pct": result["mean_accuracy_pct"], "f1_pct": result["mean_f1_pct"],
                    "macro_recall_pct": result["mean_macro_recall_pct"],
                })
        incumbent = results[0]
        selected = incumbent
        for candidate in results[1:]:
            if _candidate_improves(candidate, incumbent, selected, minimum_gain, max_recall_drop):
                selected = candidate
        engine.config = deepcopy(base_config)
        engine.config.setdefault("model", {}).update(selected["settings"])
        report.update({"status": "completed", "selected": selected["name"], "candidates": results})
        if model.get("information_diagnostics", True) and engine.vae is not None:
            diagnostic_started = time.perf_counter()
            # Only reconstruct TRAINING rows: reconstructing validation rows
            # and fitting on them would leak the validation outcomes.
            real_scores = _classification_scores(actual, predict(training_df), classes)
            reconstructed = engine.reconstruct(training_df)
            reconstruction_scores = _classification_scores(actual, predict(reconstructed), classes)
            raw_scores = [
                {"seed": seed, **_classification_scores(actual, predict(raw), classes)}
                for seed, (raw, _) in zip(seeds, raw_batches)
            ]
            raw_summary = summarize_candidate("raw_generated", {}, raw_scores, report["class_support"])
            report["stage_diagnostics"] = {
                "reference": "validation", "test_used": False,
                "training_rows": len(training_df), "generated_rows": samples,
                "majority_class_reference": _classification_scores(
                    actual,
                    np.repeat(training_df[target].fillna("Missing").astype(str).mode().iloc[0], len(actual)),
                    classes,
                ),
                "real_training": real_scores,
                "vae_reconstructed_training": reconstruction_scores,
                "raw_generated": raw_summary,
                "selected_calibration": selected["name"],
                "accuracy_changes_pct": {
                    "vae_reconstruction_minus_real": reconstruction_scores["accuracy_pct"] - real_scores["accuracy_pct"],
                    "raw_generation_minus_reconstruction": raw_summary["mean_accuracy_pct"] - reconstruction_scores["accuracy_pct"],
                    "calibration_minus_raw": selected["mean_accuracy_pct"] - raw_summary["mean_accuracy_pct"],
                },
                "note": "Diagnostic comparisons, not causal attribution: generated row counts differ; VAE reconstructions are not independent synthetic samples.",
                "elapsed_seconds": round(time.perf_counter() - diagnostic_started, 4),
            }
        report["runtime"] = {
            "elapsed_seconds": round(time.perf_counter() - started, 4),
            "classifier_fits": len(prediction_cache), "reused_predictions": cache_hits,
            "generator_refits": 0, "generation_batches": len(raw_batches),
        }
        return report
    except Exception:
        engine.config = original_config
        raise
