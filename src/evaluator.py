import os
import re

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src.tstr_confusion_matrix import summarize_confusion_matrix


def clamp_to_percentage(value):
    if pd.isna(value) or np.isinf(value):
        return 0.0
    return float(np.clip(value, 0.0, 100.0))


def mean_similarity_score(real_value, synth_value):
    # Formula use: compare one real statistic with one synthetic statistic
    # and convert the difference into a 0-100 similarity percentage.
    denominator = max(abs(real_value), 1e-8)
    return clamp_to_percentage(100.0 * (1.0 - abs(real_value - synth_value) / denominator))


def use_full_data_fidelity_metrics(evaluation, full_real_df, synthetic_df):
    """Use full real data for mean, variance, and NND; update the overall score."""
    numeric_columns = [
        column for column in full_real_df.select_dtypes(include=[np.number]).columns
        if column in synthetic_df.columns
    ]
    if not numeric_columns:
        return evaluation
    synthetic_numeric = synthetic_df[numeric_columns].apply(pd.to_numeric, errors="coerce")
    scores = [
        mean_similarity_score(full_real_df[column].mean(), synthetic_numeric[column].mean())
        for column in numeric_columns
    ]
    evaluation.loc[evaluation["Metric"].eq("Mean Similarity (%)"), "Score"] = round(float(np.mean(scores)), 2)
    variance_scores = [
        mean_similarity_score(
            full_real_df[column].var(ddof=0), synthetic_numeric[column].var(ddof=0)
        )
        for column in numeric_columns
    ]
    evaluation.loc[
        evaluation["Metric"].eq("Population-Variance Similarity (%)"), "Score"
    ] = round(float(np.mean(variance_scores)), 2)
    if len(numeric_columns) < 2:
        correlation_score = 100.0
    else:
        real_corr = full_real_df[numeric_columns].corr().to_numpy(dtype=float)
        synthetic_corr = synthetic_numeric.corr().to_numpy(dtype=float)
        real_corr = np.nan_to_num(real_corr, nan=0.0, posinf=0.0, neginf=0.0)
        synthetic_corr = np.nan_to_num(synthetic_corr, nan=0.0, posinf=0.0, neginf=0.0)
        upper = np.triu_indices(real_corr.shape[0], k=1)
        mean_gap = float(np.abs(real_corr[upper] - synthetic_corr[upper]).mean())
        correlation_score = clamp_to_percentage(100.0 * (1.0 - mean_gap / 2.0))
    evaluation.loc[
        evaluation["Metric"].eq("Correlation Similarity (%)"), "Score"
    ] = round(correlation_score, 3)
    real_numeric = full_real_df[numeric_columns].replace([np.inf, -np.inf], np.nan).fillna(0)
    synthetic_for_nnd = synthetic_numeric.replace([np.inf, -np.inf], np.nan).fillna(0)
    nnd_mask = evaluation["Metric"].eq("NND (Overfit Check)")
    if nnd_mask.any():
        evaluation.loc[nnd_mask, "Score"] = round(
            nearest_neighbor_distance(real_numeric, synthetic_for_nnd), 4
        )
    score_map = dict(zip(evaluation["Metric"], evaluation["Score"]))
    overall = float(np.mean([
        score_map.get("Mean Similarity (%)", 0),
        score_map.get("Population-Variance Similarity (%)", 0),
        score_map.get("Correlation Similarity (%)", 0),
    ]))
    overall_mask = evaluation["Metric"].eq("Overall Similarity (%)")
    if overall_mask.any():
        evaluation.loc[overall_mask, "Score"] = round(overall, 2)
    else:
        evaluation.loc[len(evaluation)] = ["Overall Similarity (%)", round(overall, 2), ""]
    return evaluation


def determine_column_roles(real_df, synth_df, categoricals=None):
    """Split shared fields into numeric and categorical evaluation roles."""
    shared_cols = [col for col in real_df.columns if col in synth_df.columns]
    explicit_categoricals = set(categoricals or [])
    categorical_cols = []
    numeric_cols = []
    for col in shared_cols:
        is_numeric = (
            pd.api.types.is_numeric_dtype(real_df[col])
            and pd.api.types.is_numeric_dtype(synth_df[col])
        )
        if col in explicit_categoricals or not is_numeric:
            categorical_cols.append(col)
        else:
            numeric_cols.append(col)
    return numeric_cols, categorical_cols


def prepare_numeric_frames(real_df, synth_df, numeric_cols=None):
    if numeric_cols is None:
        numeric_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
        numeric_cols = [col for col in numeric_cols if col in synth_df.columns]
    if not numeric_cols:
        return numeric_cols, pd.DataFrame(), pd.DataFrame()

    r_num = real_df[numeric_cols].copy()
    s_num = synth_df[numeric_cols].copy()
    for col in numeric_cols:
        mean_val = r_num[col].mean()
        if pd.isna(mean_val):
            mean_val = 0.0
        # Formula use: missing numeric values are filled with the real mean so
        # metric formulas compare complete real and synthetic columns.
        r_num[col] = r_num[col].fillna(mean_val)
        s_num[col] = s_num[col].fillna(mean_val)
    return numeric_cols, r_num, s_num


def categorical_distribution_fidelity(real_df, synth_df, categorical_cols):
    """Compare categorical distributions with total variation similarity."""
    fidelity_scores = []
    for col in categorical_cols:
        real_values = real_df[col].fillna("Missing").astype(str)
        synth_values = synth_df[col].fillna("Missing").astype(str)
        categories = sorted(set(real_values.unique()).union(synth_values.unique()))
        if not categories:
            continue

        real_prob = real_values.value_counts(normalize=True).reindex(
            categories, fill_value=0.0
        ).to_numpy(dtype=float)
        synth_prob = synth_values.value_counts(normalize=True).reindex(
            categories, fill_value=0.0
        ).to_numpy(dtype=float)

        # Total variation distance compares the complete category probability
        # distribution and gives every original categorical field one score.
        total_variation = 0.5 * float(np.abs(real_prob - synth_prob).sum())
        fidelity_scores.append(clamp_to_percentage(100.0 * (1.0 - total_variation)))
    return fidelity_scores


def numeric_correlation_similarity(real_num, synth_num):
    """Compare Pearson relationships between numerical columns only."""
    if real_num.shape[1] < 2 or len(real_num) < 2 or len(synth_num) < 2:
        return 100.0 

    with np.errstate(divide="ignore", invalid="ignore"):
        real_corr = np.corrcoef(real_num.to_numpy(dtype=float), rowvar=False)
        synth_corr = np.corrcoef(synth_num.to_numpy(dtype=float), rowvar=False)
    real_corr = np.nan_to_num(real_corr, nan=0.0, posinf=0.0, neginf=0.0)
    synth_corr = np.nan_to_num(synth_corr, nan=0.0, posinf=0.0, neginf=0.0)

    upper_triangle = np.triu_indices(real_corr.shape[0], k=1)
    mean_gap = float(np.abs(real_corr[upper_triangle] - synth_corr[upper_triangle]).mean())
    # Pearson correlations range from -1 to +1, so the maximum gap is 2.
    return clamp_to_percentage(100.0 * (1.0 - mean_gap / 2.0))


def cramers_v_association(left, right):
    """Return Cramer's V association for two categorical series."""
    table = pd.crosstab(
        left.fillna("Missing").astype(str),
        right.fillna("Missing").astype(str),
    ).to_numpy(dtype=float)
    total = float(table.sum())
    if total == 0 or min(table.shape) < 2:
        return 0.0
    expected = np.outer(table.sum(axis=1), table.sum(axis=0)) / total
    valid = expected > 0
    chi_squared = float((((table - expected) ** 2)[valid] / expected[valid]).sum())
    return float(np.sqrt(chi_squared / (total * min(table.shape[0] - 1, table.shape[1] - 1))))


def categorical_association_similarity(real_df, synth_df, categorical_cols):
    """Compare pairwise Cramer's V values between categorical fields."""
    scores = []
    for left_index, left_col in enumerate(categorical_cols):
        for right_col in categorical_cols[left_index + 1:]:
            real_v = cramers_v_association(real_df[left_col], real_df[right_col])
            synth_v = cramers_v_association(synth_df[left_col], synth_df[right_col])
            scores.append(clamp_to_percentage(100.0 * (1.0 - abs(real_v - synth_v))))
    return float(np.mean(scores)) if scores else 100.0


def categorical_fidelity_details(real_df, synth_df, categoricals=None):
    """Return one categorical distribution score and every association pair."""
    _, categorical_cols = determine_column_roles(real_df, synth_df, categoricals)
    distribution_scores = categorical_distribution_fidelity(
        real_df, synth_df, categorical_cols
    )
    association_labels = []
    association_scores = []
    for left_index, left_col in enumerate(categorical_cols):
        for right_col in categorical_cols[left_index + 1:]:
            real_v = cramers_v_association(real_df[left_col], real_df[right_col])
            synth_v = cramers_v_association(synth_df[left_col], synth_df[right_col])
            association_labels.append(f"{left_col} × {right_col}")
            association_scores.append(
                clamp_to_percentage(100.0 * (1.0 - abs(real_v - synth_v)))
            )
    return {
        "categorical_labels": [str(column) for column in categorical_cols],
        "categorical_similarity": [round(score, 2) for score in distribution_scores],
        "categorical_association_labels": association_labels,
        "categorical_association_similarity": [
            round(score, 2) for score in association_scores
        ],
    }


def nearest_neighbor_distance(real_num, synth_num):
    if real_num.empty or synth_num.empty or len(real_num) == 0 or len(synth_num) == 0:
        return 0.0

    scaler = StandardScaler()
    # Formula use: standardize first so distance treats every numeric column
    # fairly, even when columns use different units or ranges.
    r_scaled = scaler.fit_transform(real_num)
    s_scaled = scaler.transform(synth_num)
    # Formula use: nearest-neighbor distance measures how close each synthetic
    # row is to its closest real row; very tiny distances can indicate copying.
    distances, _ = NearestNeighbors(n_neighbors=1).fit(r_scaled).kneighbors(s_scaled)
    return float(np.mean(distances))


def nearest_neighbor_distance_ratio(real_num, synth_num):
    """Compare synthetic-to-real NND with real leave-one-out NND."""
    if real_num.empty or synth_num.empty or len(real_num) < 2 or len(synth_num) == 0:
        return 0.0, False
    scaler = StandardScaler()
    real_scaled = scaler.fit_transform(real_num)
    synth_scaled = scaler.transform(synth_num)
    neighbors = NearestNeighbors(n_neighbors=2).fit(real_scaled)
    real_distances, _ = neighbors.kneighbors(real_scaled)
    synth_distances, _ = neighbors.kneighbors(synth_scaled, n_neighbors=1)
    real_reference = float(np.mean(real_distances[:, 1]))
    if real_reference <= 1e-12:
        return 0.0, False
    return float(np.mean(synth_distances) / real_reference), True


def sample_rows(frame, maximum=2000):
    if len(frame) <= maximum:
        return frame.reset_index(drop=True)
    return frame.sample(n=maximum, random_state=42).reset_index(drop=True)


def _gower_nearest_distance(reference_df, query_df, numeric_cols, categorical_cols):
    """Mean nearest Gower distance for mixed, numeric-only, or categorical-only data."""
    columns = [col for col in numeric_cols + categorical_cols if col in reference_df and col in query_df]
    if not columns or reference_df.empty or query_df.empty:
        return 0.0, False

    reference = sample_rows(reference_df[columns])
    query = sample_rows(query_df[columns])
    numeric_cols = [col for col in numeric_cols if col in columns]
    categorical_cols = [col for col in categorical_cols if col in columns]

    numeric_reference = {}
    numeric_query = {}
    numeric_ranges = {}
    for col in numeric_cols:
        ref_values = pd.to_numeric(reference[col], errors="coerce")
        fill_value = ref_values.median()
        if pd.isna(fill_value):
            fill_value = 0.0
        ref_array = ref_values.fillna(fill_value).to_numpy(dtype=float)
        query_array = pd.to_numeric(query[col], errors="coerce").fillna(fill_value).to_numpy(dtype=float)
        numeric_reference[col] = ref_array
        numeric_query[col] = query_array
        numeric_ranges[col] = float(np.ptp(ref_array))

    categorical_reference = {
        col: reference[col].fillna("Missing").astype(str).to_numpy()
        for col in categorical_cols
    }
    categorical_query = {
        col: query[col].fillna("Missing").astype(str).to_numpy()
        for col in categorical_cols
    }

    feature_count = len(numeric_cols) + len(categorical_cols)
    nearest_distances = []
    chunk_size = 256
    for start in range(0, len(query), chunk_size):
        end = min(start + chunk_size, len(query))
        distances = np.zeros((end - start, len(reference)), dtype=np.float32)
        for col in numeric_cols:
            value_range = numeric_ranges[col]
            if value_range > 1e-12:
                distances += (
                    np.abs(
                        numeric_query[col][start:end, None]
                        - numeric_reference[col][None, :]
                    )
                    / value_range
                ).astype(np.float32)
        for col in categorical_cols:
            distances += (
                categorical_query[col][start:end, None]
                != categorical_reference[col][None, :]
            ).astype(np.float32)
        nearest_distances.extend((distances.min(axis=1) / feature_count).tolist())
    return float(np.mean(nearest_distances)), True


def _gowernearest_neighbor_distance_ratio(training_df, holdout_df, synth_df, numeric_cols, categorical_cols):
    holdout_distance, holdout_available = _gower_nearest_distance(
        training_df, holdout_df, numeric_cols, categorical_cols
    )
    synthetic_distance, synthetic_available = _gower_nearest_distance(
        training_df, synth_df, numeric_cols, categorical_cols
    )
    if not holdout_available or not synthetic_available:
        return 0.0, False
    # Low-dimensional categorical datasets often have natural exact matches.
    # When both holdout and synthetic nearest distances are zero, their spacing
    # is equivalent rather than evidence of memorization.
    if holdout_distance <= 1e-12:
        return (1.0, True) if synthetic_distance <= 1e-12 else (2.0, True)
    return synthetic_distance / holdout_distance, True


def _exact_copy_rate(real_df, synth_df):
    """Return the percentage of synthetic rows exactly present in real data."""
    shared_cols = [col for col in real_df.columns if col in synth_df.columns]
    if not shared_cols or synth_df.empty:
        return 0.0
    real_rows = set(
        map(tuple, real_df[shared_cols].fillna("<MISSING>").astype(str).to_numpy())
    )
    copied = sum(
        tuple(row) in real_rows
        for row in synth_df[shared_cols].fillna("<MISSING>").astype(str).to_numpy()
    )
    return 100.0 * copied / len(synth_df)


def _category_coverage(real_df, synth_df, categorical_cols):
    """Measure how many real category levels occur in the synthetic data."""
    scores = []
    for col in categorical_cols:
        real_categories = set(real_df[col].fillna("Missing").astype(str).unique())
        synth_categories = set(synth_df[col].fillna("Missing").astype(str).unique())
        if real_categories:
            scores.append(100.0 * len(real_categories & synth_categories) / len(real_categories))
    return float(np.mean(scores)) if scores else 100.0


def _choose_classification_target(real_df, synth_df, target_column, categoricals):
    if target_column:
        if target_column not in real_df.columns or target_column not in synth_df.columns:
            return None
        real_classes = real_df[target_column].dropna().astype(str).nunique()
        synth_classes = synth_df[target_column].dropna().astype(str).nunique()
        return target_column if real_classes >= 2 and synth_classes >= 1 else None

    candidate_cols = categoricals or real_df.select_dtypes(exclude=[np.number]).columns.tolist()
    candidate_cols = [col for col in candidate_cols if col in synth_df.columns]
    for col in reversed(candidate_cols):
        real_classes = real_df[col].dropna().astype(str).nunique()
        synth_classes = synth_df[col].dropna().astype(str).nunique()
        if real_classes >= 2 and synth_classes >= 1:
            return col

    # CSV files often store class labels as numbers (for example 0-4). When
    # there are no categorical fields, use the last low-cardinality column so
    # TSTR still evaluates the intended classification task.
    max_auto_classes = min(20, max(2, int(np.sqrt(max(len(real_df), 1)))))
    for col in reversed(real_df.columns):
        if col not in synth_df.columns:
            continue
        real_classes = real_df[col].dropna().nunique()
        synth_classes = synth_df[col].dropna().nunique()
        if 2 <= real_classes <= max_auto_classes and synth_classes >= 1:
            return col
    return None


def deterministic_numeric_target_proxies(training_df, target_column, feature_columns):
    """Find numeric X fields whose class ranges do not overlap in training data.

    Such a field can directly encode a categorized target (for example, a
    grade average and its performance band). Inspect only training rows so the
    holdout cannot influence feature selection.
    """
    if training_df is None or target_column not in training_df:
        return []
    labels = training_df[target_column].dropna().astype(str)
    if labels.nunique() < 2 or labels.value_counts().min() < 3:
        return []

    excluded = []
    for column in feature_columns:
        if column not in training_df or column == target_column:
            continue
        values = pd.to_numeric(training_df.loc[labels.index, column], errors="coerce")
        if values.notna().mean() < 0.95:
            continue
        class_values = [values[labels == label].dropna() for label in labels.unique()]
        if any(len(group) < 3 or group.nunique() < 2 for group in class_values):
            continue
        ranges = sorted((float(group.min()), float(group.max())) for group in class_values)
        if all(left[1] < right[0] for left, right in zip(ranges, ranges[1:])):
            excluded.append(column)
    return excluded


def is_gwa_feature(column):
    """Recognize GWA abbreviations and the full survey question as one field."""
    words = re.sub(r"[^a-z0-9]+", " ", str(column).casefold()).split()
    return "gwa" in words or "general weighted average" in " ".join(words)


TARGET_PROXY_POLICY_VERSION = 4


def excluded_prediction_target_proxies(training_df, target_column, feature_columns):
    """Exclude detected target shortcuts, including GWA, from primary utility."""
    return deterministic_numeric_target_proxies(
        training_df, target_column, feature_columns
    )


def _wilson_lower_bound(successes, trials):
    """Lower end of a two-sided 95% Wilson interval for a proportion."""
    if trials <= 0:
        return 0.0
    probability = successes / trials
    z_squared = 1.96 ** 2
    denominator = 1.0 + z_squared / trials
    center = probability + z_squared / (2.0 * trials)
    spread = 1.96 * np.sqrt(
        probability * (1.0 - probability) / trials
        + z_squared / (4.0 * trials ** 2)
    )
    return float(max(0.0, (center - spread) / denominator))


def conservative_tstr_scores(actual, predicted):
    """Estimate held-out utility conservatively without altering raw metrics.

    Accuracy uses a Wilson lower bound. Weighted precision and recall use
    per-class Wilson bounds; F1 is calculated from those class bounds.
    """
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    total = len(actual)
    if total == 0:
        return 0.0, 0.0, 0.0, 0.0
    accuracy = _wilson_lower_bound(int(np.sum(actual == predicted)), total)
    precision = recall = f1 = 0.0
    for label in np.unique(actual):
        support = int(np.sum(actual == label))
        predicted_count = int(np.sum(predicted == label))
        true_positives = int(np.sum((actual == label) & (predicted == label)))
        class_precision = _wilson_lower_bound(true_positives, predicted_count)
        class_recall = _wilson_lower_bound(true_positives, support)
        class_f1 = (
            2.0 * class_precision * class_recall / (class_precision + class_recall)
            if class_precision + class_recall > 0.0 else 0.0
        )
        weight = support / total
        precision += weight * class_precision
        recall += weight * class_recall
        f1 += weight * class_f1
    return tuple(score * 100.0 for score in (accuracy, precision, recall, f1))


def evaluate_tstr(
    real_df,
    synthetic_df,
    target_column=None,
    categoricals=None,
    tstr_features=None,
    training_reference_df=None,
    include_confusion_matrices=False,
    include_gwa_target_proxies=False,
):
    """Exclude detected target proxies from primary TSTR and TRTR by default.

    GWA stays eligible when it does not directly encode the target in training
    data. A separate GWA-assisted comparison preserves the shortcut-inclusive
    result; explicit True selects that task as primary. Neither mode caps or
    modifies measured scores, and source/generated data remain unchanged.
    """
    arguments = dict(
        target_column=target_column, categoricals=categoricals,
        tstr_features=tstr_features, training_reference_df=training_reference_df,
        include_confusion_matrices=include_confusion_matrices,
    )
    primary = _evaluate_tstr_once(
        real_df, synthetic_df, **arguments,
        include_gwa_target_proxies=include_gwa_target_proxies,
    )
    rows = [{
        "Metric": "TSTR Target Proxy Policy Version", "Score": TARGET_PROXY_POLICY_VERSION,
        "Details": (
            "Primary TSTR and TRTR include selected GWA features."
            if include_gwa_target_proxies else
            "Primary TSTR excludes detected target proxies, including GWA."
        ),
    }]
    proxies = primary.attrs.get("gwa_target_proxies", [])
    assisted = None
    if proxies and not include_gwa_target_proxies:
        assisted = _evaluate_tstr_once(
            real_df, synthetic_df, **arguments, include_gwa_target_proxies=True,
        )
        scores = dict(zip(assisted["Metric"], assisted["Score"]))
        explanation = (
            "GWA directly maps to the target in training data. This assisted "
            "comparison uses the same real test rows; it is separate from primary TSTR."
        )
        rows.extend(
            {"Metric": f"GWA-Assisted {metric}", "Score": scores[metric], "Details": explanation}
            for metric in ("TSTR Accuracy (%)", "TSTR Precision (%)", "TSTR Recall (%)", "TSTR F1-Score (%)")
        )
        rows.extend([
            {"Metric": "GWA-Assisted Available", "Score": scores["TSTR Available"], "Details": explanation},
            {"Metric": "GWA-Assisted Target Proxy Count", "Score": len(proxies), "Details": ", ".join(proxies)},
        ])
    result = pd.concat([primary, pd.DataFrame(rows)], ignore_index=True)
    result.attrs.update(primary.attrs)
    if assisted is not None and include_confusion_matrices:
        # Keep the primary matrices aligned with the headline scores. The
        # assisted comparison retains its own inputs and measured predictions.
        result.attrs["confusion_matrices"]["gwa_assisted"] = assisted.attrs["confusion_matrices"]
    return result


def _evaluate_tstr_once(
    real_df,
    synthetic_df,
    target_column=None,
    categoricals=None,
    tstr_features=None,
    training_reference_df=None,
    include_confusion_matrices=False,
    include_gwa_target_proxies=False,
):
    """Evaluate fidelity and TSTR utility on an optional X subset.

    When requested, ``attrs['confusion_matrices']`` contains TSTR counts from
    these same predictions and TRTR counts using the separate training reference.
    """
    r_df = real_df.copy()
    s_df = synthetic_df.copy()
    training_df = training_reference_df.copy() if training_reference_df is not None else r_df.copy()

    numeric_cols, categorical_cols = determine_column_roles(r_df, s_df, categoricals)
    numeric_cols, r_num, s_num = prepare_numeric_frames(r_df, s_df, numeric_cols)
    mean_sims = []
    var_sims = []

    if numeric_cols:
        # Formula use: mean similarity checks whether synthetic columns keep
        # the same average values as the real columns.
        mean_sims.extend(
            mean_similarity_score(r_num[col].mean(), s_num[col].mean())
            for col in numeric_cols
        )
        # Formula use: variance similarity checks whether synthetic columns
        # keep the same spread as the real columns.
        var_sims.extend(
            mean_similarity_score(r_num[col].var(ddof=0), s_num[col].var(ddof=0))
            for col in numeric_cols
        )
        nnd_score = nearest_neighbor_distance(r_num, s_num)
    else:
        nnd_score = 0.0

    categorical_scores = categorical_distribution_fidelity(
        r_df,
        s_df,
        categorical_cols,
    )

    # Mean and variance intentionally cover numerical fields only. Categorical
    # distributions are reported separately instead of being mixed into them.
    mean_sim_score = float(np.mean(mean_sims)) if mean_sims else 100.0
    var_sim_score = float(np.mean(var_sims)) if var_sims else 100.0
    categorical_score = float(np.mean(categorical_scores)) if categorical_scores else 100.0
    corr_score = numeric_correlation_similarity(r_num, s_num)
    categorical_association_score = categorical_association_similarity(
        r_df, s_df, categorical_cols
    )
    synthetic_copy_rate = _exact_copy_rate(training_df, s_df)
    natural_holdout_copy_rate = _exact_copy_rate(training_df, r_df)
    # Subtract copying that naturally occurs in the untouched holdout. This
    # prevents categorical-only or two-column datasets from being falsely
    # labeled overfit simply because they have few possible row combinations.
    exact_copy_rate = max(0.0, synthetic_copy_rate - natural_holdout_copy_rate)
    gower_ratio, gower_ratio_available = _gowernearest_neighbor_distance_ratio(
        training_df, r_df, s_df, numeric_cols, categorical_cols
    )
    category_coverage = _category_coverage(r_df, s_df, categorical_cols)

    acc = prec = rec = f1 = 0.0
    conservative_scores = (0.0, 0.0, 0.0, 0.0)
    tstr_rows = 0
    excluded_proxy_features = []
    included_proxy_features = []
    included_gwa_features = []
    gwa_target_proxies = []
    matrices = None
    unavailable_reason = "No shared classification target with at least two classes is available."
    if target_column in s_df.columns and s_df[target_column].fillna("Missing").astype(str).nunique() < 2:
        unavailable_reason = "Synthetic target contains only one generated class."
    target = _choose_classification_target(r_df, s_df, target_column, categoricals)

    if target:
        r_target = r_df[target].fillna("Missing").astype(str)
        s_target = s_df[target].fillna("Missing").astype(str)

        if (
            r_target.nunique() >= 2
            and s_target.nunique() >= 1
            and len(r_df.columns) > 1
            and len(s_df.columns) > 1
        ):
            label_encoder = LabelEncoder()
            label_encoder.fit(pd.concat([r_target, s_target], ignore_index=True))
            r_target_encoded = label_encoder.transform(r_target)
            s_target_encoded = label_encoder.transform(s_target)
            available_feature_columns = [
                col
                for col in r_df.columns
                if col != target and col in s_df.columns
            ]
            if tstr_features is None:
                feature_columns = available_feature_columns
            else:
                requested_features = list(
                    dict.fromkeys(str(column) for column in tstr_features)
                )
                feature_columns = [
                    column
                    for column in requested_features
                    if column in available_feature_columns
                ]
            if not feature_columns:
                return _evaluation_frame(
                    mean_sim_score, var_sim_score, categorical_score,
                    categorical_association_score, corr_score,
                    nnd_score, exact_copy_rate,
                    gower_ratio, gower_ratio_available, category_coverage,
                    acc, prec, rec, f1,
                    unavailable_reason="No shared prediction features were selected.",
                )
            detected_proxy_features = deterministic_numeric_target_proxies(
                training_reference_df, target, feature_columns
            )
            gwa_target_proxies = [column for column in detected_proxy_features if is_gwa_feature(column)]
            included_proxy_features = gwa_target_proxies if include_gwa_target_proxies else []
            excluded_proxy_features = [column for column in detected_proxy_features if column not in included_proxy_features]
            feature_columns = [
                column for column in feature_columns
                if column not in excluded_proxy_features
            ]
            if not feature_columns:
                unavailable = _evaluation_frame(
                    mean_sim_score, var_sim_score, categorical_score,
                    categorical_association_score, corr_score,
                    nnd_score, exact_copy_rate,
                    gower_ratio, gower_ratio_available, category_coverage,
                    acc, prec, rec, f1,
                    excluded_proxy_features=excluded_proxy_features,
                    unavailable_reason="No prediction features remain after target-proxy exclusion.",
                )
                unavailable.attrs["gwa_target_proxies"] = gwa_target_proxies
                return unavailable
            included_gwa_features = [column for column in feature_columns if is_gwa_feature(column)]
            # Y is deliberately absent from both TSTR feature matrices. Keeping
            # one explicit shared list also guarantees identical feature order.
            X_r = r_df[feature_columns].copy()
            X_s = s_df[feature_columns].copy()
            X_r = X_r.fillna("Missing")
            X_s = X_s.fillna("Missing")

            X_s_encoded = pd.get_dummies(X_s)
            X_r_encoded = pd.get_dummies(X_r)
            X_r_encoded = X_r_encoded.reindex(columns=X_s_encoded.columns, fill_value=0)

            clf = RandomForestClassifier(
                random_state=42,
                n_estimators=150,
                max_depth=10,
                min_samples_split=10,
                min_samples_leaf=5,
                max_features="sqrt",
                max_samples=0.7,
                ccp_alpha=0.001,
                class_weight="balanced",
                n_jobs=int(os.environ.get("HYBRID_CLASSIFIER_JOBS", "-1")),
            )
            
            # Fit once on synthetic data and score the entire untouched real
            # test set. Averaging metrics over unequal test chunks is biased
            # and is not cross-validation of a synthetic-trained classifier.
            clf.fit(X_s_encoded, s_target_encoded)
            preds = clf.predict(X_r_encoded)
            acc = accuracy_score(r_target_encoded, preds) * 100.0
            prec = precision_score(r_target_encoded, preds, average="weighted", zero_division=0) * 100.0
            rec = recall_score(r_target_encoded, preds, average="weighted", zero_division=0) * 100.0
            f1 = f1_score(r_target_encoded, preds, average="weighted", zero_division=0) * 100.0
            conservative_scores = conservative_tstr_scores(
                r_target_encoded, preds
            )
            tstr_rows = len(r_target_encoded)

            if include_confusion_matrices:
                class_names = sorted(set(r_target) | set(s_target))
                if training_reference_df is not None and target in training_df:
                    train_target = training_df[target].fillna("Missing").astype(str)
                    class_names = sorted(set(class_names) | set(train_target))
                matrices = {
                    "available": True,
                    "target_column": target,
                    "feature_columns": feature_columns,
                    "excluded_proxy_features": excluded_proxy_features,
                    "included_gwa_features": included_gwa_features,
                    "included_proxy_features": included_proxy_features,
                    "synthetic": summarize_confusion_matrix(
                        r_target, label_encoder.inverse_transform(preds), class_names,
                    ),
                    "real": {"available": False, "reason": "A separate real training reference is required for TRTR."},
                }
                # Fit the real baseline only on its training reference. Each
                # model learns its own dummy columns and predicts the same holdout.
                if (
                    training_reference_df is not None and not training_df.empty
                    and target in training_df
                    and all(column in training_df for column in feature_columns)
                ):
                    train_x = pd.get_dummies(training_df[feature_columns].fillna("Missing"))
                    test_x = pd.get_dummies(X_r).reindex(columns=train_x.columns, fill_value=0)
                    real_classifier = clone(clf)
                    real_classifier.fit(train_x, train_target)
                    matrices["real"] = summarize_confusion_matrix(
                        r_target, real_classifier.predict(test_x), class_names,
                    )

    result = _evaluation_frame(
        mean_sim_score, var_sim_score, categorical_score,
        categorical_association_score, corr_score,
        nnd_score, exact_copy_rate,
        gower_ratio, gower_ratio_available, category_coverage,
        acc, prec, rec, f1,
        excluded_proxy_features=excluded_proxy_features,
        included_gwa_features=included_gwa_features,
        included_proxy_features=included_proxy_features,
        conservative_scores=conservative_scores,
        tstr_rows=tstr_rows,
        unavailable_reason=unavailable_reason,
        evaluation_note=(
            "Synthetic target contains only one class (class collapse); these measured scores reflect constant-class predictions."
            if target and s_target.nunique() == 1 else ""
        ),
    )
    if matrices is not None:
        result.attrs["confusion_matrices"] = matrices
    result.attrs["gwa_target_proxies"] = gwa_target_proxies
    return result


def _evaluation_frame(
    mean_sim_score, var_sim_score, categorical_score,
    categorical_association_score, corr_score,
    nnd_score, exact_copy_rate,
    gower_ratio, gower_ratio_available, category_coverage,
    acc, prec, rec, f1,
    excluded_proxy_features=(),
    conservative_scores=(0.0, 0.0, 0.0, 0.0),
    tstr_rows=0,
    unavailable_reason="No valid classification evaluation is available.",
    evaluation_note="",
    included_gwa_features=(),
    included_proxy_features=(),
):
    result = pd.DataFrame(
        {
            "Metric": [
                "Mean Similarity (%)",
                "Population-Variance Similarity (%)",
                "Correlation Similarity (%)",
                "Category-Distribution Similarity (%)",
                "Categorical-Association Similarity (%)",
                "NND (Overfit Check)",
                "Adjusted Exact Copy Rate (%)",
                "Gower NND Ratio",
                "Gower NND Ratio Available",
                "Category Coverage (%)",
                "TSTR Accuracy (%)",
                "TSTR Precision (%)",
                "TSTR Recall (%)",
                "TSTR F1-Score (%)",
                "TSTR Conservative Accuracy (%)",
                "TSTR Conservative Precision (%)",
                "TSTR Conservative Recall (%)",
                "TSTR Conservative F1-Score (%)",
                "TSTR Evaluation Rows",
            ],
            "Score": [
                round(clamp_to_percentage(mean_sim_score), 2),
                round(clamp_to_percentage(var_sim_score), 2),
                round(clamp_to_percentage(corr_score), 3),
                round(clamp_to_percentage(categorical_score), 2),
                round(clamp_to_percentage(categorical_association_score), 2),
                round(nnd_score, 4),
                round(clamp_to_percentage(exact_copy_rate), 2),
                round(max(0.0, gower_ratio), 4),
                int(bool(gower_ratio_available)),
                round(clamp_to_percentage(category_coverage), 2),
                round(clamp_to_percentage(acc), 2),
                round(clamp_to_percentage(prec), 2),
                round(clamp_to_percentage(rec), 2),
                round(clamp_to_percentage(f1), 2),
                *conservative_scores,
                tstr_rows,
            ],
        }
    )
    result["Details"] = ""
    available = tstr_rows > 0
    if not available:
        score_rows = result["Metric"].str.startswith("TSTR ") & result["Metric"].str.endswith("(%)")
        result.loc[score_rows, "Score"] = np.nan
        result.loc[score_rows, "Details"] = unavailable_reason
    result.loc[
        result["Metric"].str.startswith("TSTR Conservative "), "Details"
    ] = ("Finite-sample estimate: Wilson lower bounds on held-out class results. Raw TSTR scores are listed above."
         if available else unavailable_reason)
    result.loc[len(result)] = ["TSTR Available", int(available), evaluation_note if available else unavailable_reason]
    result.loc[len(result)] = [
        "TSTR Excluded Target Proxy Count",
        len(excluded_proxy_features),
        ", ".join(str(column) for column in excluded_proxy_features),
    ]
    result.loc[len(result)] = [
        "TSTR Included GWA Feature Count", len(included_gwa_features),
        ", ".join(str(column) for column in included_gwa_features),
    ]
    result.loc[len(result)] = [
        "TSTR Included Target Proxy Count", len(included_proxy_features),
        ", ".join(str(column) for column in included_proxy_features),
    ]
    if included_proxy_features:
        result.loc[result["Metric"].isin([
            "TSTR Accuracy (%)", "TSTR Precision (%)", "TSTR Recall (%)", "TSTR F1-Score (%)",
        ]), "Details"] = (
            "GWA is included as a prediction input and directly maps to the target in training data. "
            "These scores include that relationship; they do not measure prediction without GWA."
        )
    result.attrs["confusion_matrices"] = {"available": False, "reason": unavailable_reason}
    return result


def evaluate_dataset(real_df, synthetic_df, target_column=None, categoricals=None, tstr_features=None, training_reference_df=None):
    return evaluate_tstr(
        real_df,
        synthetic_df,
        target_column=target_column,
        categoricals=categoricals,
        tstr_features=tstr_features,
        training_reference_df=training_reference_df,
    )
