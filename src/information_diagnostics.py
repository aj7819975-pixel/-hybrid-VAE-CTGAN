"""Aggregate checks for information retained at each hybrid generation stage."""

import numpy as np
import pandas as pd


def _numeric(frame, column):
    return pd.to_numeric(frame[column], errors="coerce").replace([np.inf, -np.inf], np.nan)


def _correlation(values):
    if len(values) == 0:
        return np.zeros((values.shape[1], values.shape[1]))
    centered = values - values.mean(axis=0)
    norms = np.sqrt(np.sum(centered ** 2, axis=0))
    normalized = np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 1e-10)
    return normalized.T @ normalized


def _encoded_values(frame, fields):
    values = []
    for column, category in fields:
        if category is None:
            series = _numeric(frame, column)
            values.append(series.fillna(series.mean() if series.notna().any() else 0).to_numpy(dtype=float))
        else:
            values.append(frame[column].fillna("Missing").astype(str).eq(category).to_numpy(dtype=float))
    return np.column_stack(values) if values else np.empty((len(frame), 0))


def build_information_reference(frame, numerical_cols, categorical_cols, scope):
    """Capture aggregate reference statistics, without retaining reference rows."""
    numeric = {}
    for column in numerical_cols:
        series = _numeric(frame, column).dropna()
        numeric[column] = {
            "mean": float(series.mean()) if len(series) else 0.0,
            "std": float(series.std(ddof=0)) if len(series) else 0.0,
        }
    categorical = {
        column: frame[column].fillna("Missing").astype(str).value_counts(normalize=True).to_dict()
        for column in categorical_cols
    }
    # Bound the diagnostic covariance matrix for very wide/high-cardinality tables.
    # The per-field checks above still cover every original field.
    fields = [[column, None] for column in numerical_cols[:64]]
    for column in categorical_cols:
        for category in list(categorical[column])[:16]:
            if len(fields) < 256:
                fields.append([column, category])
    values = _encoded_values(frame, fields)
    return {
        "scope": scope, "rows": len(frame), "numeric": numeric, "categorical": categorical,
        "relationship_fields": fields,
        "relationship_correlation": _correlation(values).tolist(),
        "relationship_active": (np.std(values, axis=0) > 1e-10).tolist() if len(values) else [False] * len(fields),
    }


def summarize_information(reference, sample, paired_reference=None):
    """Report distribution/relationship errors; paired errors require actual pairs.

    Errors are lower-is-better. Correlation error measures association, not
    complete joint-distribution equality or a percentage of information retained.
    """
    numeric_errors, category_errors = {}, {}
    paired = paired_reference is not None and len(paired_reference) == len(sample) and len(sample) > 0
    for column, stats in reference["numeric"].items():
        values = _numeric(sample, column)
        scale = max(stats["std"], 1e-8)
        numeric_errors[column] = {
            "mean_error_std": float(abs(values.mean() - stats["mean"]) / scale) if values.notna().any() else None,
        }
        if paired:
            original = _numeric(paired_reference, column).to_numpy(dtype=float)
            error = np.abs(values.to_numpy(dtype=float) - original)
            finite = np.isfinite(error)
            numeric_errors[column]["reconstruction_mae"] = float(error[finite].mean()) if finite.any() else None
            numeric_errors[column]["reconstruction_mae_std"] = float(error[finite].mean() / scale) if finite.any() else None
    for column, expected in reference["categorical"].items():
        labels = sample[column].fillna("Missing").astype(str)
        observed = labels.value_counts(normalize=True).to_dict()
        category_errors[column] = {
            "total_variation": float(sum(abs(expected.get(key, 0) - observed.get(key, 0)) for key in set(expected) | set(observed)) / 2),
            "outside_reference_category_rate": float((~labels.isin(expected)).mean()) if len(labels) else None,
        }
        if paired:
            actual = paired_reference[column].fillna("Missing").astype(str).to_numpy()
            category_errors[column]["reconstruction_accuracy_pct"] = float(100 * np.mean(labels.to_numpy() == actual))

    fields = reference["relationship_fields"]
    original_corr = np.asarray(reference["relationship_correlation"], dtype=float)
    observed_corr = _correlation(_encoded_values(sample, fields))
    active = np.asarray(reference["relationship_active"], dtype=bool)
    mask = np.triu(np.outer(active, active), k=1)
    error = np.abs(observed_corr - original_corr) if fields else np.empty((0, 0))
    numeric_field = np.asarray([category is None for _, category in fields], dtype=bool)
    numeric_mask = mask & np.outer(numeric_field, numeric_field)
    return {
        "rows": len(sample), "reference_scope": reference["scope"], "reference_rows": reference["rows"],
        "mixed_relationship_mae": float(error[mask].mean()) if mask.any() else None,
        "numeric_correlation_mae": float(error[numeric_mask].mean()) if numeric_mask.any() else None,
        "relationship_pairs_inspected": int(mask.sum()),
        "numeric_fields": numeric_errors, "categorical_fields": category_errors,
    }
