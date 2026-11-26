"""Generate a confusion matrix for the project's TSTR Random Forest test."""

from __future__ import annotations

import os

import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder


def summarize_confusion_matrix(actual, predicted, class_names):
    """Return JSON-safe class counts using rows=actual, columns=predicted."""
    names = [str(name) for name in class_names]
    matrix = confusion_matrix(actual, predicted, labels=names)
    total = int(matrix.sum())
    per_class = {}
    for index, name in enumerate(names):
        tp = int(matrix[index, index])
        fp = int(matrix[:, index].sum() - tp)
        fn = int(matrix[index, :].sum() - tp)
        per_class[name] = {"tn": total - tp - fp - fn, "fp": fp, "fn": fn, "tp": tp}
    return {
        "available": total > 0,
        "class_names": names,
        "matrix": matrix.tolist(),
        "total": total,
        "correct": int(matrix.trace()),
        "accuracy": round(100.0 * matrix.trace() / total, 2) if total else None,
        "per_class": per_class,
    }


def _random_forest() -> RandomForestClassifier:
    """Build the same Random Forest used by the main evaluator."""
    return RandomForestClassifier(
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


def compute_tstr_confusion_matrix(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    target_column: str,
    tstr_features: list[str] | None = None,
    cross_validate: bool = True,
) -> dict[str, object]:
    """Train on synthetic data and return predictions and a confusion matrix.

    The returned matrix uses rows for actual real labels and columns for
    predicted labels. Cross-validation, when enabled, creates one prediction
    for every real row while keeping the model trained only on synthetic data.
    """
    real_df = real_df.copy()
    synthetic_df = synthetic_df.copy()
    real_df.columns = real_df.columns.astype(str).str.strip()
    synthetic_df.columns = synthetic_df.columns.astype(str).str.strip()
    target_column = str(target_column).strip()

    if target_column not in real_df or target_column not in synthetic_df:
        raise ValueError(f"Target column not found in both dataframes: {target_column}")

    feature_columns = [
        column
        for column in real_df.columns
        if column != target_column and column in synthetic_df.columns
    ]
    if tstr_features is not None:
        requested = list(
            dict.fromkeys(str(column).strip() for column in tstr_features)
        )
        feature_columns = [column for column in requested if column in feature_columns]
    if not feature_columns:
        raise ValueError("No shared TSTR feature columns are available.")

    real_target = real_df[target_column].fillna("Missing").astype(str)
    synthetic_target = synthetic_df[target_column].fillna("Missing").astype(str)
    label_encoder = LabelEncoder()
    label_encoder.fit(pd.concat([real_target, synthetic_target], ignore_index=True))
    real_y = label_encoder.transform(real_target)
    synthetic_y = label_encoder.transform(synthetic_target)

    real_x = pd.get_dummies(real_df[feature_columns].fillna("Missing"))
    synthetic_x = pd.get_dummies(synthetic_df[feature_columns].fillna("Missing"))
    real_x = real_x.reindex(columns=synthetic_x.columns, fill_value=0)

    classifier = _random_forest()
    classifier.fit(synthetic_x, synthetic_y)

    min_class_count = int(pd.Series(real_y).value_counts().min()) if len(real_y) else 0
    if cross_validate and len(real_y) >= 2 and len(set(real_y)) >= 2 and min_class_count >= 2:
        n_splits = min(5, max(2, int(len(real_y) ** 0.5)), min_class_count)
        try:
            splitter = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=42,
            )
            true_values: list[int] = []
            predicted_values: list[int] = []
            for _, validation_indices in splitter.split(real_x, real_y):
                predictions = classifier.predict(real_x.iloc[validation_indices])
                true_values.extend(real_y[validation_indices])
                predicted_values.extend(predictions)
            real_y_for_matrix = true_values
            predictions_for_matrix = predicted_values
        except ValueError:
            real_y_for_matrix = real_y
            predictions_for_matrix = classifier.predict(real_x)
    else:
        real_y_for_matrix = real_y
        predictions_for_matrix = classifier.predict(real_x)

    labels = list(range(len(label_encoder.classes_)))
    matrix = confusion_matrix(
        real_y_for_matrix,
        predictions_for_matrix,
        labels=labels,
    )

    result: dict[str, object] = {
        "class_names": list(label_encoder.classes_),
        "matrix": matrix,
        "feature_columns": feature_columns,
        "actual": real_y_for_matrix,
        "predicted": predictions_for_matrix,
    }

    per_class = {}
    total = int(matrix.sum())
    for class_index, class_name in enumerate(label_encoder.classes_):
        tp = int(matrix[class_index, class_index])
        fp = int(matrix[:, class_index].sum() - tp)
        fn = int(matrix[class_index, :].sum() - tp)
        tn = total - tp - fp - fn
        per_class[str(class_name)] = {"tn": tn, "fp": fp, "fn": fn, "tp": tp}
    result["per_class"] = per_class

    if len(labels) == 2:
        result.update(per_class[str(label_encoder.classes_[1])])

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute the TSTR confusion matrix.")
    parser.add_argument("--real", required=True, help="Path to the real CSV file")
    parser.add_argument("--synthetic", required=True, help="Path to the synthetic CSV file")
    parser.add_argument("--target", required=True, help="Target column to predict")
    parser.add_argument(
        "--features",
        nargs="+",
        help="Optional feature columns; defaults to all shared non-target columns",
    )
    parser.add_argument("--output", help="Optional path for a CSV confusion matrix")
    args = parser.parse_args()

    result = compute_tstr_confusion_matrix(
        pd.read_csv(args.real),
        pd.read_csv(args.synthetic),
        target_column=args.target,
        tstr_features=args.features,
    )
    class_names = result["class_names"]
    matrix = result["matrix"]
    matrix_frame = pd.DataFrame(
        matrix,
        index=[f"Actual: {name}" for name in class_names],
        columns=[f"Predicted: {name}" for name in class_names],
    )
    counts_frame = pd.DataFrame(
        [
            {
                "Class": class_name,
                "TN": counts["tn"],
                "FP": counts["fp"],
                "FN": counts["fn"],
                "TP": counts["tp"],
            }
            for class_name, counts in result["per_class"].items()
        ]
    )
    print(matrix_frame.to_string())
    print("\nOne-vs-rest counts:")
    for class_name, counts in result["per_class"].items():
        print(
            f"{class_name}: TN={counts['tn']} FP={counts['fp']} "
            f"FN={counts['fn']} TP={counts['tp']}"
        )
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        counts_frame.to_csv(output_path, index=False)
        matrix_frame.to_csv(output_path.parent / "confusion_matrix_raw.csv")
        print(f"Saved confusion matrix to {output_path}")


if __name__ == "__main__":
    main()
