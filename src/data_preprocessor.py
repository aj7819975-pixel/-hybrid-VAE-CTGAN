import numpy as np
import pandas as pd
import joblib
import re
from sklearn.preprocessing import StandardScaler, OneHotEncoder


MISSING_TEXT_VALUES = {
    "",
    "-",
    "--",
    "?",
    "missing",
    "n/a",
    "na",
    "nan",
    "none",
    "null",
    "unknown",
}


TARGET_BLACKLIST_WORDS = {
    "day", "month", "year", "date", "time", "hour", "minute", "second",
    "timestamp", "datetime", "random", "unnamed", "index", "id", "row",
    "serial", "sno", "sessionid", "customerid", "orderid", "transactionid",
    "reviewid", "userid", "latitude", "longitude", "lat", "lon", "country",
    "state", "city", "zip", "postal", "address", "phone", "email"
}

PREFERRED_TARGET_KEYWORDS = [
    "target", "label", "outcome", "decision", "result", "groundtruth",
    "isfraud", "fraudulent", "fraud",
    "churned", "churn",
    "stroke", "heartattack", "deathevent", "mortality", "diagnosis", "disease", "condition",
    "default", "loanstatus", "approved", "approval", "sanction", "eligibility",
    "survived", "survival", "passed", "placementstatus", "placement",
    "rating", "sentiment", "reviewscore", "stars", "satisfaction",
    "risklevel", "risk", "quality",
    "fertilizername", "fertilizer", "crop", "weathertype", "raintomorrow", "pump",
    "status", "performance", "class",
    "category", "type", "tier"
]


def is_blacklisted_target_column(col_name: str) -> bool:
    normalized = re.sub(r"[^a-z0-9]", "", str(col_name).lower())
    if not normalized or normalized in TARGET_BLACKLIST_WORDS:
        return True
    for word in ("unnamed", "random", "timestamp", "datetime"):
        if word in normalized:
            return True
    for ending in ("id", "date", "day", "month", "year"):
        if normalized.endswith(ending) and normalized != ending:
            return True
    return False


def infer_numeric_text_columns(df, threshold=0.9):
    """Return text columns whose non-missing values are reliably numeric."""
    inferred = []
    threshold = float(threshold)
    for column in df.select_dtypes(exclude=[np.number]).columns.tolist():
        text = df[column].astype("string").str.strip()
        missing_like = text.str.lower().isin(MISSING_TEXT_VALUES)
        usable = text.notna() & ~missing_like
        if not usable.any():
            continue
        numeric = pd.to_numeric(
            text.str.replace(",", "", regex=False),
            errors="coerce",
        )
        if float(numeric[usable].notna().mean()) >= threshold:
            inferred.append(column)
    return inferred


class DatasetCleaner:
    """Clean uploaded tabular data before model fitting and evaluation."""

    def __init__(self, config=None):
        self.config = config or {}
        self.settings = self.config.get("cleaning", {})

    @staticmethod
    def _clean_column_names(columns):
        cleaned = []
        counts = {}
        for index, column in enumerate(columns):
            name = re.sub(r"\s+", " ", str(column)).strip()
            if not name:
                name = f"column_{index + 1}"
            count = counts.get(name, 0)
            counts[name] = count + 1
            cleaned.append(name if count == 0 else f"{name}_{count + 1}")
        return cleaned

    def _infer_target(self, df):
        configured = (
            self.config.get("model", {}).get("target_column")
            or self.config.get("model", {}).get("tstr_target_column")
        )
        if configured:
            configured = re.sub(r"\s+", " ", str(configured)).strip()
            if configured in df.columns:
                return configured

        max_classes = int(self.config.get("model", {}).get("max_target_classes", 12))
        base_min_rows = int(self.config.get("model", {}).get("min_rows_per_class", 15))
        min_rows_per_class = max(2, min(base_min_rows, len(df) // 10))

        candidates = []
        for column in df.columns:
            if is_blacklisted_target_column(column):
                continue
            normalized = re.sub(r"[^a-z0-9]", "", str(column).lower())
            counts = df[column].dropna().astype(str).value_counts()
            n_classes = len(counts)
            if not (2 <= n_classes <= max_classes and counts.min() >= min_rows_per_class):
                continue

            matched_rank = None
            for rank, key in enumerate(PREFERRED_TARGET_KEYWORDS):
                if key in normalized:
                    matched_rank = rank
                    break

            if matched_rank is not None:
                candidates.append((matched_rank, n_classes, -df.columns.get_loc(column), column))
            elif df[column].dtype == object or str(df[column].dtype) == "category":
                candidates.append((100, n_classes, -df.columns.get_loc(column), column))

        if candidates:
            candidates.sort()
            return candidates[0][3]

        # Numeric fallback only if no categorical candidate exists and with strict checks
        max_auto_classes = min(max_classes, max(2, int(np.sqrt(max(len(df), 1)))))
        for column in reversed(df.columns):
            if is_blacklisted_target_column(column):
                continue
            counts = df[column].dropna().value_counts()
            n_classes = len(counts)
            if 2 <= n_classes <= max_auto_classes and counts.min() >= min_rows_per_class:
                return column
        return None

    @staticmethod
    def _looks_like_identifier(column, series, unique_ratio_threshold):
        normalized = re.sub(r"[^a-z0-9]", "", column.lower())
        identifier_names = {
            "id",
            "recordid",
            "rowid",
            "studentid",
            "userid",
            "uuid",
            "sessionid",
            "customerid",
            "orderid",
            "transactionid",
            "reviewid",
            "unnamed0",
            "unnamed",
            "index",
            "serialno",
            "serialnumber",
            "sno",
            "timestamp",
            "datetime",
            "email",
            "emailaddress",
            "phonenumber",
        }
        looks_named = (
            normalized in identifier_names
            or normalized.endswith("id")
            or normalized.startswith("timestamp")
            or normalized.startswith("unnamed")
        )
        if not looks_named or len(series) == 0:
            return False
        return series.nunique(dropna=True) / len(series) >= unique_ratio_threshold

    def clean(self, df):
        if df.empty or len(df.columns) == 0:
            raise ValueError("The dataset must contain at least one row and one column.")

        cleaned = df.copy()
        report = {
            "enabled": bool(self.settings.get("enabled", True)),
            "original_rows": int(len(cleaned)),
            "original_columns": int(len(cleaned.columns)),
            "missing_values_before": int(cleaned.isna().sum().sum()),
            "duplicate_rows_removed": 0,
            "trimmed_text_cells": 0,
            "numeric_columns_inferred": [],
            "numeric_values_imputed": 0,
            "categorical_values_imputed": 0,
            "outlier_values_detected": 0,
            "outlier_values_clipped": 0,
            "dropped_columns": [],
            "target_column": None,
        }
        if not report["enabled"]:
            report.update(
                {
                    "cleaned_rows": int(len(cleaned)),
                    "cleaned_columns": int(len(cleaned.columns)),
                    "missing_values_after": int(cleaned.isna().sum().sum()),
                }
            )
            return cleaned, report

        cleaned.columns = self._clean_column_names(cleaned.columns)

        for column in cleaned.select_dtypes(exclude=[np.number]).columns:
            series = cleaned[column].astype(object)
            non_missing = series.notna()
            stripped = series.loc[non_missing].astype(str).str.strip()
            report["trimmed_text_cells"] += int(
                (stripped != series.loc[non_missing].astype(str)).sum()
            )
            lowered = stripped.str.lower()
            stripped = stripped.mask(lowered.isin(MISSING_TEXT_VALUES), np.nan)
            cleaned.loc[non_missing, column] = stripped

        cleaned.replace([np.inf, -np.inf], np.nan, inplace=True)

        all_missing = [column for column in cleaned if cleaned[column].isna().all()]
        for column in all_missing:
            report["dropped_columns"].append(
                {"column": column, "reason": "all values missing"}
            )
        cleaned.drop(columns=all_missing, inplace=True)

        missing_ratio_threshold = float(
            self.settings.get("drop_columns_missing_ratio", 0.95)
        )
        mostly_missing = [
            column
            for column in cleaned
            if cleaned[column].isna().mean() >= missing_ratio_threshold
        ]
        for column in mostly_missing:
            report["dropped_columns"].append(
                {
                    "column": column,
                    "reason": (
                        f"at least {round(missing_ratio_threshold * 100)}% values missing"
                    ),
                }
            )
        cleaned.drop(columns=mostly_missing, inplace=True)

        inference_threshold = float(
            self.settings.get("numeric_inference_threshold", 0.9)
        )
        configured_roles = self.settings.get("column_roles", {}) or {}
        forced_non_numeric = {
            str(column)
            for column, role in configured_roles.items()
            if role in {"categorical", "ordinal"}
        }
        inferred_numeric = [
            column
            for column in infer_numeric_text_columns(cleaned, inference_threshold)
            if column not in forced_non_numeric
        ]
        for column in inferred_numeric:
            cleaned[column] = pd.to_numeric(
                cleaned[column].astype("string").str.replace(",", "", regex=False),
                errors="coerce",
            ).astype(float)
            report["numeric_columns_inferred"].append(column)

        target_column = self._infer_target(cleaned)
        report["target_column"] = target_column

        if self.settings.get("drop_identifier_columns", True):
            threshold = float(self.settings.get("identifier_unique_ratio", 0.9))
            identifier_columns = [
                column
                for column in cleaned.columns
                if column != target_column
                and self._looks_like_identifier(column, cleaned[column], threshold)
            ]
            for column in identifier_columns:
                report["dropped_columns"].append(
                    {"column": column, "reason": "identifier-like unique values"}
                )
            cleaned.drop(columns=identifier_columns, inplace=True)

        if self.settings.get("drop_constant_columns", True):
            constant_columns = [
                column
                for column in cleaned.columns
                if column != target_column and cleaned[column].nunique(dropna=False) <= 1
            ]
            for column in constant_columns:
                report["dropped_columns"].append(
                    {"column": column, "reason": "constant value"}
                )
            cleaned.drop(columns=constant_columns, inplace=True)

        if self.settings.get("drop_correlated_features", True):
            corr_threshold = float(self.settings.get("correlation_threshold", 0.95))
            numeric_df = cleaned.select_dtypes(include=[np.number])
            if target_column in numeric_df.columns:
                numeric_df = numeric_df.drop(columns=[target_column])
            if len(numeric_df.columns) > 1:
                corr_matrix = numeric_df.corr().abs()
                upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
                to_drop = [
                    column for column in upper_tri.columns
                    if any(upper_tri[column] >= corr_threshold)
                ]
                for column in to_drop:
                    report["dropped_columns"].append(
                        {"column": column, "reason": f"high correlation (redundant with >= {corr_threshold})"}
                    )
                cleaned.drop(columns=to_drop, inplace=True)

        if self.settings.get("drop_duplicates", True):
            before = len(cleaned)
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            report["duplicate_rows_removed"] = int(before - len(cleaned))

        numeric_columns = cleaned.select_dtypes(include=[np.number]).columns.tolist()
        categorical_columns = cleaned.select_dtypes(exclude=[np.number]).columns.tolist()

        for column in numeric_columns:
            missing_count = int(cleaned[column].isna().sum())
            if missing_count:
                fill_value = cleaned[column].median()
                if pd.isna(fill_value):
                    fill_value = 0.0
                cleaned[column] = cleaned[column].fillna(fill_value)
                report["numeric_values_imputed"] += missing_count

        for column in categorical_columns:
            missing_count = int(cleaned[column].isna().sum())
            if missing_count:
                modes = cleaned[column].mode(dropna=True)
                fill_value = modes.iloc[0] if not modes.empty else "Missing"
                cleaned[column] = cleaned[column].fillna(fill_value)
                report["categorical_values_imputed"] += missing_count

        iqr_multiplier = max(
            1.5,
            float(self.settings.get("outlier_iqr_multiplier", 3.0)),
        )
        for column in numeric_columns:
            if column == target_column:
                continue
            lower_quartile = cleaned[column].quantile(0.25)
            upper_quartile = cleaned[column].quantile(0.75)
            iqr = upper_quartile - lower_quartile
            if not np.isfinite(iqr) or iqr <= 0:
                continue
            lower = lower_quartile - iqr_multiplier * iqr
            upper = upper_quartile + iqr_multiplier * iqr
            outlier_mask = (cleaned[column] < lower) | (cleaned[column] > upper)
            report["outlier_values_detected"] += int(outlier_mask.sum())
            if self.settings.get("clip_numeric_outliers", False):
                clipped = cleaned[column].clip(lower, upper)
                report["outlier_values_clipped"] += int(outlier_mask.sum())
                cleaned[column] = clipped

        if cleaned.empty or len(cleaned.columns) == 0:
            raise ValueError("No usable data remained after cleaning.")

        report.update(
            {
                "cleaned_rows": int(len(cleaned)),
                "cleaned_columns": int(len(cleaned.columns)),
                "missing_values_after": int(cleaned.isna().sum().sum()),
            }
        )
        return cleaned, report


def clean_dataset(df, config=None):
    return DatasetCleaner(config).clean(df)

class DataPreprocessor:
    """Handles mixed data types, scales numericals to (-1, 1), and one-hot encodes categoricals."""
    def __init__(self):
        self.numerical_cols = []
        self.categorical_cols = []
        self.scaler = StandardScaler()
        self.ohe = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        processed_data = []
        
        # 1. Process Numericals
        if self.numerical_cols:
            # Formula use: fill missing numeric values with each column mean
            # before applying standard scaling.
            df[self.numerical_cols] = df[self.numerical_cols].fillna(df[self.numerical_cols].mean())
            # Formula use: StandardScaler applies (value - mean) / standard
            # deviation so numeric columns share a comparable scale.
            scaled_num = self.scaler.fit_transform(df[self.numerical_cols])
            
            # Widen the clip from 3.0 to 6.0 to allow natural outliers and variance
            scaled_num = np.clip(scaled_num, -6.0, 6.0) 
            
            processed_data.append(pd.DataFrame(scaled_num, columns=self.numerical_cols))
            
        # 2. Process Categoricals
        if self.categorical_cols:
            df[self.categorical_cols] = df[self.categorical_cols].fillna('Missing')
            encoded_cat = self.ohe.fit_transform(df[self.categorical_cols])
            cat_columns = self.ohe.get_feature_names_out(self.categorical_cols)
            processed_data.append(pd.DataFrame(encoded_cat, columns=cat_columns))
            
        self.is_fitted = True
        return pd.concat(processed_data, axis=1)

    def inverse_transform(self, synthetic_df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise ValueError("Preprocessor is not fitted.")
            
        inverse_data = pd.DataFrame()
        
        if self.numerical_cols:
            num_data = synthetic_df[self.numerical_cols].values
            # Formula use: inverse scaling applies value = scaled * std + mean,
            # returning generated numbers to their original units.
            inv_num = self.scaler.inverse_transform(num_data)
            inv_num_df = pd.DataFrame(inv_num, columns=self.numerical_cols)
            # Integer Overflow/Rounding Protection
            for col in self.numerical_cols:
                inv_num_df[col] = np.round(inv_num_df[col], 2)
            inverse_data = pd.concat([inverse_data, inv_num_df], axis=1)
            
        if self.categorical_cols:
            cat_columns = self.ohe.get_feature_names_out(self.categorical_cols)
            cat_data = synthetic_df[cat_columns].values
            inv_cat = self.ohe.inverse_transform(cat_data)
            inv_cat_df = pd.DataFrame(inv_cat, columns=self.categorical_cols)
            inverse_data = pd.concat([inverse_data, inv_cat_df], axis=1)
            
        return inverse_data

    def save(self, filepath):
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath):
        return joblib.load(filepath)
