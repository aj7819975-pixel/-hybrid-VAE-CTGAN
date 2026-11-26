import json
import os
import threading
import time
from copy import deepcopy
from decimal import Decimal, InvalidOperation

import joblib
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import yaml
from ctgan import CTGAN
from scipy.special import ndtri
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from tqdm.auto import tqdm

from src.data_preprocessor import is_blacklisted_target_column, PREFERRED_TARGET_KEYWORDS
from src.evaluator import evaluate_tstr
from src.information_diagnostics import build_information_reference, summarize_information
from src.reproducibility import get_config_seed, set_global_seed
from src.vae_model import VAE, vae_loss
from src.adaptive_training import resolve_training_profile
from src.semantic_ctgan import SemanticCTGAN


class HybridNeuralEngine:
    """Hybrid VAE-CTGAN with every source feature encoded in the VAE latent space."""

    def __init__(self, config=None, device="auto"):
        self.config = deepcopy(config or {})
        self._training_request = deepcopy(self.config)
        self.training_profile = {}
        self.split_profile = {}
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA training was requested, but this Python process cannot access the GPU. "
                "Stop the existing backend and run .\\start_gpu.ps1 -Restart from the project folder. "
                "The launcher uses the project environment and clears inherited CUDA masks. "
                "To deliberately use CPU, set model.hybrid_device to cpu."
            )
        # Bind an explicit visible GPU before querying its properties. An
        # unindexed `cuda` can resolve to None in PyTorch's property lookup.
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda:0")
        if self.device.type == "cuda":
            visible_count = torch.cuda.device_count()
            if self.device.index >= visible_count:
                raise RuntimeError(
                    f"Requested {self.device}, but this Python process sees {visible_count} CUDA GPUs "
                    f"(CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}). "
                    "Restart the backend with .\\start_gpu.ps1 -Restart. "
                    "An already running process can retain the previous CUDA mask."
                )
        self.device_name = (
            f"{torch.cuda.get_device_name(self.device.index)} (CUDA)"
            if self.device.type == "cuda"
            else "CPU"
        )

        self.vae = None
        self.ctgan = None
        self.condition_target_column = None
        self.condition_field = "__hybrid_target__"
        self.decoder_conditioning = {}
        self.decoder_conditioning_selection = {}
        self.num_scaler = StandardScaler()
        self.category_encoder = None

        self.original_columns = []
        self.numerical_cols = []
        self.categorical_cols = []
        self.latent_dim = 0
        self.vae_input_dim = 0
        self.category_sizes = []
        self.model_format_version = 2
        self.numeric_stats = {}
        self.calibration_profile = {}
        self.information_reference = {}
        self.information_diagnostics = {}
        self.target_reconstruction_profile = {}
        self.calibration_selection = {}
        self.history = []
        self.vae_fit_summary = {}
        self.progress_callback = None

    @property
    def model_config(self):
        return self.config.get("model", {})

    def _resolve_latent_dim(self, input_dim):
        explicit_dim = self.model_config.get("hybrid_latent_dim")
        if explicit_dim is not None:
            if int(explicit_dim) < 1:
                raise ValueError("hybrid_latent_dim must be positive.")
            return int(explicit_dim)
        configured_dim = int(self.model_config.get("latent_dim", 24))
        min_dim = int(self.model_config.get("hybrid_min_latent_dim", 2))
        multiplier = float(self.model_config.get("hybrid_latent_multiplier", 2.0))
        # Formula use: choose a data-sized latent dimension from
        # ceil(number of mixed encoded inputs * multiplier).
        data_driven_dim = max(1, int(np.ceil(input_dim * multiplier)))
        # Formula use: keep the latent dimension inside the configured minimum
        # and maximum, so CTGAN receives a compact numeric summary.
        return max(1, min(configured_dim, max(min_dim, data_driven_dim)))

    def _network_dims(self, setting_name, default):
        configured = self.model_config.get(setting_name, default)
        if isinstance(configured, (int, float)):
            configured = (int(configured), int(configured))

        try:
            dimensions = tuple(int(value) for value in configured)
        except (TypeError, ValueError):
            return tuple(default)

        if not dimensions or any(value <= 0 for value in dimensions):
            return tuple(default)
        return dimensions

    def _vae_hidden_dims(self):
        dimensions = self._network_dims("hybrid_vae_hidden_dims", (256, 128))
        return dimensions[:2] if len(dimensions) >= 2 else (dimensions[0], dimensions[0])

    @staticmethod
    def _new_category_encoder():
        options = {"handle_unknown": "ignore", "dtype": np.float32}
        try:
            return OneHotEncoder(sparse_output=False, **options)
        except TypeError:  # scikit-learn < 1.2
            return OneHotEncoder(sparse=False, **options)

    def _mixed_vae_input(self, df, fit=False):
        """Build one numerical tensor containing every original feature."""
        parts = []

        if self.numerical_cols:
            num_df = df[self.numerical_cols].copy()
            for col in self.numerical_cols:
                mean_value = self.numeric_stats.get(col, {}).get("mean", 0.0)
                num_df[col] = pd.to_numeric(num_df[col], errors="coerce").fillna(mean_value)
            scaled_num = (
                self.num_scaler.fit_transform(num_df)
                if fit
                else self.num_scaler.transform(num_df)
            )
            parts.append(np.asarray(scaled_num, dtype=np.float32))

        if self.categorical_cols:
            cat_df = df[self.categorical_cols].fillna("Missing").astype(str)
            if fit:
                self.category_encoder = self._new_category_encoder()
                encoded_cat = self.category_encoder.fit_transform(cat_df)
                self.category_sizes = [
                    len(categories) for categories in self.category_encoder.categories_
                ]
            else:
                if self.category_encoder is None:
                    raise ValueError("Categorical encoder is missing. Retrain or reload the model.")
                encoded_cat = self.category_encoder.transform(cat_df)
            parts.append(np.asarray(encoded_cat, dtype=np.float32))
        elif fit:
            self.category_encoder = None
            self.category_sizes = []

        if not parts:
            return np.empty((len(df), 0), dtype=np.float32)
        return np.concatenate(parts, axis=1).astype(np.float32, copy=False)

    @staticmethod
    def _resolve_pac(batch_size):
        for candidate in (10, 8, 5, 4, 2, 1):
            if batch_size % candidate == 0:
                return candidate
        return 1

    def _batch_size(self, row_count):
        # CTGAN asserts that batch_size is even. Use the largest even value
        # allowed by the configured limit and row count (minimum 2).
        configured = max(2, int(self.model_config.get("hybrid_batch_size") or self.model_config.get("batch_size", 128)))
        batch_size = min(configured, max(2, int(row_count)))
        if batch_size % 2:
            batch_size -= 1
        return max(2, batch_size)

    def _inference_batches(self, values):
        size = max(2, int(self.model_config.get("hybrid_inference_batch_size", 512)))
        for start in range(0, len(values), size):
            yield torch.as_tensor(values[start:start + size], dtype=torch.float32, device=self.device)

    def _configure_training(self, df):
        counts = [df[col].fillna("Missing").astype(str).nunique() for col in self.categorical_cols]
        target = self._choose_target_column(df)
        target_counts = df[target].fillna("Missing").astype(str).value_counts().tolist() if target else []
        memory = (int(torch.cuda.get_device_properties(self.device.index).total_memory / 1024**2)
                  if self.device.type == "cuda" else None)
        self.config, self.training_profile = resolve_training_profile(
            self._training_request, rows=len(df), numeric_columns=len(self.numerical_cols),
            category_sizes=counts, target_counts=target_counts,
            device=self.device.type, device_memory_mb=memory,
        )
        if self.training_profile.get("enabled"):
            actual_batch = self._batch_size(len(df))
            self.config["model"]["hybrid_batch_size"] = actual_batch
            self.training_profile["settings"]["hybrid_batch_size"] = actual_batch
            self.training_profile["target_column"] = target
            self.training_profile["target_class_counts"] = (
                {str(label): int(count) for label, count in
                 df[target].fillna("Missing").astype(str).value_counts().items()} if target else {}
            )
            self.training_profile["split"] = deepcopy(self.split_profile)
        if self.progress_callback:
            self.progress_callback({"stage": "training_profile", "report": self.training_profile})

    def _capture_numeric_stats(self, df):
        self.numeric_stats = {}
        for col in self.numerical_cols:
            series = pd.to_numeric(df[col], errors="coerce")
            mean_value = series.mean()
            if pd.isna(mean_value):
                mean_value = 0.0
            self.numeric_stats[col] = {
                "min": float(series.min()) if not pd.isna(series.min()) else float(mean_value),
                "max": float(series.max()) if not pd.isna(series.max()) else float(mean_value),
                "mean": float(mean_value),
                "is_integer": bool(np.all(np.mod(series.dropna(), 1) == 0)) if not series.dropna().empty else False,
                "decimal_places": self._infer_decimal_places(series),
            }

    @staticmethod
    def _infer_decimal_places(series):
        """Use the rounded mean precision of noninteger training values."""
        decimal_counts = []
        for value in pd.to_numeric(series, errors="coerce").dropna():
            if not np.isfinite(value):
                continue
            try:
                decimal_value = Decimal(str(value)).normalize()
            except InvalidOperation:
                continue
            places = max(0, -decimal_value.as_tuple().exponent)
            if places:
                decimal_counts.append(min(places, 10))
        if not decimal_counts:
            return 0
        return int(np.floor(float(np.mean(decimal_counts)) + 0.5))

    def reconcile_numeric_types(self, reference_df):
        """Correct stale integer flags in a loaded bundle using its training data."""
        for col in self.numerical_cols:
            if col not in reference_df.columns:
                continue
            values = pd.to_numeric(reference_df[col], errors="coerce").dropna().to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if len(values) < 3:
                continue
            self.numeric_stats.setdefault(col, {})["is_integer"] = bool(
                np.all(np.isclose(values, np.rint(values), rtol=0.0, atol=1e-9))
            )
            self.numeric_stats[col]["decimal_places"] = self._infer_decimal_places(reference_df[col])

    def _choose_target_column(self, df):
        """Select the best classification target, filtering out metadata/dates and enforcing class support."""
        max_target_classes = int(self.model_config.get("max_target_classes", 12))
        base_min_rows = int(self.model_config.get("min_rows_per_class", 15))
        # Scale minimum rows per class for small test/demo datasets
        min_rows_per_class = max(2, min(base_min_rows, len(df) // 10))

        # 1. Honour explicit user/pipeline configuration first.
        configured_target = (
            self.model_config.get("target_column")
            or self.model_config.get("tstr_target_column")
        )
        if configured_target is not None:
            # The class-count limit is an AUTO-DETECTION guard, not permission
            # to replace the user's prediction task with another column.
            configured_target = str(configured_target)
            if configured_target not in df.columns:
                configured_target = " ".join(configured_target.split())
            if configured_target not in df.columns:
                raise ValueError(f"Selected prediction target is missing: {configured_target}")
            return configured_target

        def _is_supported(series, n_classes):
            counts = series.fillna("Missing").astype(str).value_counts()
            return (
                2 <= n_classes <= max_target_classes
                and int(counts.min()) >= min_rows_per_class
            )

        candidates = []
        for column in df.columns:
            if is_blacklisted_target_column(column):
                continue
            normalized = str(column).lower().replace(" ", "").replace("_", "")
            counts = df[column].dropna().astype(str).value_counts()
            n_classes = len(counts)
            if not _is_supported(df[column], n_classes):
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

        # 3. Numeric low-cardinality fallback with row-support guard.
        max_auto_classes = min(max_target_classes, max(2, int(np.sqrt(max(len(df), 1)))))
        for col in reversed(df.columns):
            if is_blacklisted_target_column(col):
                continue
            counts = df[col].dropna().value_counts()
            n = len(counts)
            if 2 <= n <= max_auto_classes and counts.min() >= min_rows_per_class:
                return col
        return None

    def training_validation_test_split(self, df):
        """Create configured training, validation, and private test partitions."""
        target_col = self._choose_target_column(df)
        # These settings represent final proportions. Validation is sampled
        # from the post-test pool, so convert it to that pool's fraction.
        train_fraction = float(self.model_config.get("training_fraction", 0.70))
        validation_fraction = float(self.model_config.get("validation_fraction", 0.15))
        test_fraction = float(self.model_config.get("test_fraction", 0.15))
        if (
            len(df) < 7
            or train_fraction <= 0
            or validation_fraction < 0
            or test_fraction <= 0
            or not np.isclose(train_fraction + validation_fraction + test_fraction, 1.0)
        ):
            raise ValueError("Train/validation/test fractions must be valid and total 1.0.")

        stratify = df[target_col].fillna("Missing").astype(str) if target_col else None
        # Reserve the final test set first, then split the remaining pool into
        # the configured final training and validation proportions.
        test_stratify = stratify if stratify is not None and stratify.value_counts().min() >= 2 else None
        if test_stratify is not None:
            test_rows = int(np.ceil(len(df) * test_fraction))
            if min(test_rows, len(df) - test_rows) < test_stratify.nunique():
                test_stratify = None
        training_pool, test_df = train_test_split(
            df,
            test_size=test_fraction,
            random_state=get_config_seed(self.config),
            stratify=test_stratify,
        )
        if validation_fraction == 0:
            # Once hyperparameters have been selected, the final fit can use
            # the entire development pool while retaining exactly the same test set.
            self.split_profile = {"validation_mode": "explicit_no_validation",
                                  "training_rows": len(training_pool), "test_rows": len(test_df)}
            return training_pool.copy(), df.iloc[:0].copy(), test_df.copy(), target_col
        validation_stratify = (
            training_pool[target_col].fillna("Missing").astype(str)
            if target_col
            and validation_fraction > 0
            and training_pool[target_col].fillna("Missing").astype(str).value_counts().min() >= 2
            else None
        )
        validation_pool_fraction = validation_fraction / (train_fraction + validation_fraction)
        validation_size = validation_pool_fraction
        if self.model_config.get("adaptive_training", False) and self.model_config.get("adaptive_validation", True):
            # Enlarge an undersized development check without changing which
            # rows belong to the private test partition. Retain >=70% of the
            # development pool for fitting; rare classes can still limit tuning.
            minimum = max(10, int(self.model_config.get("adaptive_min_validation_rows", 50)))
            configured_rows = int(np.ceil(len(training_pool) * validation_pool_fraction))
            desired = max(configured_rows, minimum)
            validation_size = max(configured_rows, min(desired, max(1, int(len(training_pool) * 0.30))))
        validation_rows = (validation_size if isinstance(validation_size, int)
                           else int(np.ceil(len(training_pool) * validation_size)))
        if (target_col and self.model_config.get("small_data_use_training_pool", False)
                and len(training_pool) <= int(self.model_config.get("small_data_cv_max_rows", 500))):
            counts = training_pool[target_col].fillna("Missing").astype(str).value_counts()
            minimum_support = max(3, int(self.model_config.get("calibration_validation_min_class_rows", 5)))
            if (len(counts) >= 2 and int(counts.min()) >= minimum_support
                    and validation_rows * int(counts.min()) / len(training_pool) < minimum_support):
                # A separate tiny validation group cannot support class checks.
                # Retain every development row. Repeated OOF tuning is optional;
                # data use must not force extra generator fits in routine runs.
                cross_validation = (self.model_config.get("small_data_cross_validation", False)
                                    or self.model_config.get("decoder_conditioning_validation", False))
                self.split_profile = {
                    "validation_mode": "training_cross_validation" if cross_validation else "training_pool",
                    "training_rows": len(training_pool), "validation_rows": 0,
                    "test_rows": len(test_df), "test_fraction": test_fraction,
                    "class_support": {str(k): int(v) for k, v in counts.items()},
                }
                return training_pool.copy(), df.iloc[:0].copy(), test_df.copy(), target_col
        if validation_stratify is not None:
            classes = validation_stratify.nunique()
            if min(validation_rows, len(training_pool) - validation_rows) < classes:
                validation_stratify = None
        training_df, validation_df = train_test_split(
            training_pool,
            test_size=validation_size,
            random_state=get_config_seed(self.config),
            stratify=validation_stratify,
        )
        self.split_profile = {"validation_mode": "holdout", "training_rows": len(training_df),
                              "validation_rows": len(validation_df), "test_rows": len(test_df)}
        return training_df.copy(), validation_df.copy(), test_df.copy(), target_col

    def training_evaluation_split(self, df):
        """Backward-compatible helper returning training and final test rows."""
        training_df, _validation_df, test_df, target_col = self.training_validation_test_split(df)
        return training_df, test_df, target_col

    def _category_distribution(self, series):
        counts = series.fillna("Missing").astype(str).value_counts(dropna=False)
        if counts.empty:
            return {"values": ["Missing"], "probabilities": [1.0]}

        # Formula use: category probability = category count / total count.
        # This records the real frequency of each category for calibration.
        probabilities = (counts / counts.sum()).astype(float)
        return {
            "values": counts.index.astype(str).tolist(),
            "probabilities": probabilities.tolist(),
        }

    def _numeric_quantile_profile(self, series):
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if numeric.empty:
            numeric = pd.Series([0.0])

        quantile_count = int(self.model_config.get("calibration_quantiles", 201))
        quantile_count = max(11, quantile_count)
        # Formula use: q_grid is the 0% to 100% rank scale, and q_values are
        # the real column values at those ranks.
        q_grid = np.linspace(0.0, 1.0, quantile_count)
        q_values = np.quantile(numeric.to_numpy(dtype=float), q_grid)
        return {
            "q": q_grid.tolist(),
            "values": q_values.astype(float).tolist(),
            "spread": float(np.std(numeric.to_numpy(dtype=float))),
        }

    def _numeric_correlation_profile(self, df):
        if len(self.numerical_cols) < 2:
            return None

        num_df = df[self.numerical_cols].copy()
        for col in self.numerical_cols:
            mean_value = self.numeric_stats.get(col, {}).get("mean", 0.0)
            num_df[col] = pd.to_numeric(num_df[col], errors="coerce").fillna(mean_value)

        corr = num_df.corr().fillna(0.0).to_numpy(dtype=float)
        np.fill_diagonal(corr, 1.0)
        return corr.tolist()

    def _build_calibration_profile(self, df):
        target_col = self._choose_target_column(df)
        profile = {
            "target_column": target_col,
            "target_distribution": (
                self._category_distribution(df[target_col]) if target_col else None
            ),
            "numeric": {},
            "numeric_correlation": self._numeric_correlation_profile(df),
            "categorical": {},
            "conditional": {},
            "training_row_hashes": self._row_hashes(df),
        }

        for col in self.numerical_cols:
            profile["numeric"][col] = self._numeric_quantile_profile(df[col])

        for col in self.categorical_cols:
            profile["categorical"][col] = self._category_distribution(df[col])

        if target_col:
            target_series = df[target_col].fillna("Missing").astype(str)
            for target_value in profile["target_distribution"]["values"]:
                subset = df[target_series == target_value]
                if subset.empty:
                    continue

                profile["conditional"][target_value] = {
                    "numeric": {
                        col: self._numeric_quantile_profile(subset[col])
                        for col in self.numerical_cols
                    },
                    "numeric_correlation": self._numeric_correlation_profile(subset),
                    "categorical": {
                        col: self._category_distribution(subset[col])
                        for col in self.categorical_cols
                        if col != target_col
                    },
                    "dependency_templates": self._dependency_templates(
                        subset,
                        target_col,
                    ),
                }

        self.calibration_profile = profile

    def _row_hashes(self, df):
        normalized = (
            df.reindex(columns=self.original_columns)
            .fillna("Missing")
            .astype(str)
        )
        hashes = pd.util.hash_pandas_object(normalized, index=False).astype("uint64")
        return [int(value) for value in hashes]

    def _dependency_templates(self, subset, target_col):
        limit = int(self.model_config.get("dependency_max_templates_per_class", len(subset)))
        if limit < 1:
            raise ValueError("dependency_max_templates_per_class must be positive.")
        if len(subset) > limit:
            subset = subset.sample(n=limit, random_state=get_config_seed(self.config))
        subset = subset.reset_index(drop=True)
        numeric_cols = [col for col in self.numerical_cols if col != target_col]
        categorical_cols = [col for col in self.categorical_cols if col != target_col]
        templates = []

        numeric_ranks = {}
        for col in numeric_cols:
            numeric = pd.to_numeric(subset[col], errors="coerce")
            numeric_ranks[col] = numeric.rank(method="average", pct=True).fillna(0.5)

        for row_index in subset.index:
            templates.append(
                {
                    "numeric_ranks": {
                        col: float(numeric_ranks[col].loc[row_index])
                        for col in numeric_cols
                    },
                    "categorical": {
                        col: (
                            "Missing"
                            if pd.isna(subset.at[row_index, col])
                            else str(subset.at[row_index, col])
                        )
                        for col in categorical_cols
                    },
                }
            )
        return templates

    @staticmethod
    def _sample_exact_distribution(distribution, size, rng):
        values = np.asarray(distribution.get("values") or ["Missing"], dtype=object)
        probabilities = np.asarray(distribution.get("probabilities") or [1.0], dtype=float)
        if len(values) == 0 or size <= 0:
            return np.asarray([], dtype=object)

        probabilities = np.nan_to_num(probabilities, nan=0.0, posinf=0.0, neginf=0.0)
        if probabilities.sum() <= 0:
            probabilities = np.ones(len(values), dtype=float) / len(values)
        else:
            probabilities = probabilities / probabilities.sum()

        # Formula use: expected count = probability * requested output size.
        # The floor gives whole rows, then the leftover rows go to the largest
        # fractional parts so the final category total is exact.
        expected = probabilities * size
        counts = np.floor(expected).astype(int)
        remainder = int(size - counts.sum())
        if remainder > 0:
            order = np.argsort(-(expected - counts))
            counts[order[:remainder]] += 1

        sampled = np.repeat(values, counts)
        rng.shuffle(sampled)
        return sampled

    def _calibrate_categories(self, current, distribution, rng, probabilities=None):
        """Match training frequencies while changing the fewest decoded labels."""
        labels = pd.Series(current).fillna("Missing").astype(str).to_numpy(dtype=object)
        if distribution is None or len(labels) == 0:
            return labels
        desired = self._sample_exact_distribution(distribution, len(labels), rng)
        values, counts = np.unique(desired.astype(str), return_counts=True)
        if probabilities is not None:
            return self._confidence_calibrated_categories(current, labels, values, counts, probabilities)
        keep = np.zeros(len(labels), dtype=bool)
        missing = []
        for value, count in zip(values, counts):
            positions = np.flatnonzero(labels == value)
            rng.shuffle(positions)
            retained = min(len(positions), int(count))
            keep[positions[:retained]] = True
            missing.extend([value] * (int(count) - retained))
        replacements = np.asarray(missing, dtype=object)
        rng.shuffle(replacements)
        labels[~keep] = replacements
        return labels

    @staticmethod
    def _confidence_calibrated_categories(current, labels, values, counts, probabilities):
        """Keep exact counts while changing the least-supported decoded labels.

        This is a greedy constrained assignment, not a globally optimal solver.
        It always keeps the minimum possible number of label changes.
        """
        probabilities = probabilities.reindex(index=current.index).copy()
        probabilities.columns = probabilities.columns.astype(str)
        all_labels = list(dict.fromkeys([*values, *labels]))
        scores = probabilities.reindex(columns=all_labels, fill_value=0.0).fillna(0.0).to_numpy(dtype=float)
        scores = np.log(np.clip(scores, 1e-12, 1.0))
        lookup = {value: index for index, value in enumerate(all_labels)}
        deficits = {value: max(0, int(count) - int(np.sum(labels == value))) for value, count in zip(values, counts)}
        deficit_columns = [lookup[value] for value, count in deficits.items() if count]
        keep = np.zeros(len(labels), dtype=bool)
        for value, count in zip(values, counts):
            positions = np.flatnonzero(labels == value)
            if len(positions) <= count:
                keep[positions] = True
                continue
            # Keep rows where replacing the current label is most costly.
            alternative = scores[np.ix_(positions, deficit_columns)].max(axis=1) if deficit_columns else np.zeros(len(positions))
            margin = scores[positions, lookup[value]] - alternative
            retained = positions[np.argsort(-margin, kind="stable")[:int(count)]]
            keep[retained] = True
        available = np.flatnonzero(~keep)
        for value, count in sorted(deficits.items(), key=lambda item: item[1]):
            if not count:
                continue
            old_scores = np.asarray([scores[position, lookup[labels[position]]] for position in available])
            gain = scores[available, lookup[value]] - old_scores
            selected = np.argsort(-gain, kind="stable")[:count]
            labels[available[selected]] = value
            available = np.delete(available, selected)
        return labels

    def _synthetic_target_distribution(self, observed_distribution):
        """Choose target counts for generated rows without changing real data."""
        strategy = str(
            self.model_config.get("synthetic_target_distribution", "observed")
        ).strip().lower()
        if strategy == "observed":
            return observed_distribution
        if strategy != "balanced":
            raise ValueError(
                "synthetic_target_distribution must be 'observed' or 'balanced'."
            )
        values = (observed_distribution or {}).get("values") or []
        if not values:
            return observed_distribution
        return {
            "values": list(values),
            "probabilities": [1.0 / len(values)] * len(values),
        }

    def _quantile_calibrate_values(self, values, quantile_profile, col, rng):
        if quantile_profile is None or len(values) == 0:
            return values

        numeric = pd.to_numeric(pd.Series(values), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        if len(numeric) == 0:
            return numeric

        q_grid = np.asarray(quantile_profile.get("q", [0.0, 1.0]), dtype=float)
        q_values = np.asarray(quantile_profile.get("values", [0.0, 0.0]), dtype=float)
        if len(q_grid) != len(q_values) or len(q_grid) == 0:
            return numeric

        # Formula use: convert each generated value into a rank position, then
        # map that rank onto the real column's quantile curve.
        order = np.lexsort((rng.random(len(numeric)), numeric))
        positions = (np.arange(len(numeric), dtype=float) + 0.5) / len(numeric)
        mapped_sorted = np.interp(positions, q_grid, q_values)

        noise_scale = float(self.model_config.get("calibration_noise_scale", 0.0))
        if noise_scale > 0:
            spread = float(quantile_profile.get("spread", 0.0))
            # Formula use: optional noise is scaled by the real column spread,
            # adding controlled variation after quantile calibration.
            mapped_sorted = mapped_sorted + rng.normal(0.0, max(spread * noise_scale, 1e-8), len(mapped_sorted))

        mapped = np.empty_like(mapped_sorted)
        mapped[order] = mapped_sorted

        stats = self.numeric_stats.get(col, {})
        mean_value = stats.get("mean", 0.0)
        if self.model_config.get("clip_generated_numerics", True):
            mapped = np.clip(mapped, stats.get("min", mean_value), stats.get("max", mean_value))
        if stats.get("is_integer", False):
            mapped = np.rint(mapped).astype(int)
        return mapped

    @staticmethod
    def _nearest_correlation_matrix(correlation):
        matrix = np.asarray(correlation, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            return None

        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        matrix = (matrix + matrix.T) / 2.0
        np.fill_diagonal(matrix, 1.0)

        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        eigenvalues = np.clip(eigenvalues, 1e-6, None)
        # Formula use: rebuild the matrix from safe eigenvalues so the
        # correlation target can be used by Cholesky sampling.
        matrix = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        diagonal = np.sqrt(np.maximum(np.diag(matrix), 1e-6))
        # Formula use: normalize by the diagonal scale so every feature keeps
        # a self-correlation of 1.0.
        matrix = matrix / np.outer(diagonal, diagonal)
        np.fill_diagonal(matrix, 1.0)
        return matrix

    def _impose_numeric_correlation(self, calibrated, row_index, correlation_profile, rng):
        numeric_cols = [col for col in self.numerical_cols if col in calibrated.columns]
        if len(numeric_cols) < 2 or len(row_index) < 3 or correlation_profile is None:
            return

        correlation = self._nearest_correlation_matrix(correlation_profile)
        if correlation is None or correlation.shape != (len(numeric_cols), len(numeric_cols)):
            return

        mode = self.model_config.get("correlation_calibration_mode", "random")
        if mode == "preserve":
            self._preserve_numeric_correlation(calibrated, row_index, numeric_cols, correlation)
            return
        if mode != "random":
            raise ValueError("correlation_calibration_mode must be 'preserve' or 'random'.")

        try:
            chol = np.linalg.cholesky(correlation + np.eye(len(numeric_cols)) * 1e-6)
        except np.linalg.LinAlgError:
            return

        # Formula use: random_normal @ chol.T creates scores with the same
        # correlation pattern as the real numeric columns.
        correlated_scores = rng.standard_normal((len(row_index), len(numeric_cols))) @ chol.T
        for idx, col in enumerate(numeric_cols):
            values = pd.to_numeric(calibrated.loc[row_index, col], errors="coerce").fillna(
                self.numeric_stats.get(col, {}).get("mean", 0.0)
            ).to_numpy()
            sorted_values = np.sort(values)
            # Formula use: reorder each calibrated column by correlated scores.
            # This keeps each column's values while restoring relationships
            # between numeric columns.
            order = np.argsort(correlated_scores[:, idx], kind="mergesort")
            reordered = np.empty_like(sorted_values)
            reordered[order] = sorted_values
            calibrated.loc[row_index, col] = reordered

    def _preserve_numeric_correlation(self, calibrated, row_index, numeric_cols, correlation):
        """Adjust existing rank scores conservatively, retaining numeric marginals."""
        frame = calibrated.loc[row_index, numeric_cols].apply(pd.to_numeric, errors="coerce")
        frame = frame.fillna(frame.mean()).fillna(0.0)
        active = frame.std(ddof=0).to_numpy() > 1e-8
        if active.sum() < 2:
            return
        columns = np.asarray(numeric_cols)[active].tolist()
        values = frame[columns].to_numpy(dtype=float)
        target = correlation[np.ix_(active, active)]
        observed = np.corrcoef(values, rowvar=False)
        mask = np.triu(np.ones_like(target, dtype=bool), k=1)
        original_error = float(np.abs(observed[mask] - target[mask]).mean())
        tolerance = max(0.0, float(self.model_config.get("correlation_calibration_tolerance", 0.025)))
        strength = float(np.clip(self.model_config.get("correlation_calibration_strength", 0.35), 0, 1))
        if original_error <= tolerance or strength == 0:
            return
        ranks = frame[columns].rank(method="average").to_numpy(dtype=float)
        scores = ndtri(np.clip((ranks - 0.5) / len(frame), 1e-6, 1 - 1e-6))
        scores = (scores - scores.mean(axis=0)) / np.maximum(scores.std(axis=0), 1e-8)
        source = self._nearest_correlation_matrix(np.corrcoef(scores, rowvar=False))
        desired = self._nearest_correlation_matrix((1 - strength) * source + strength * target)
        try:
            whitened = np.linalg.solve(np.linalg.cholesky(source), scores.T).T
            adjusted = whitened @ np.linalg.cholesky(desired).T
        except np.linalg.LinAlgError:
            return
        candidate = np.empty_like(values)
        for index in range(len(columns)):
            order = np.argsort(adjusted[:, index], kind="stable")
            candidate[order, index] = np.sort(values[:, index])
        candidate_corr = np.corrcoef(candidate, rowvar=False)
        candidate_error = float(np.abs(candidate_corr[mask] - target[mask]).mean())
        # A proposed correction must actually improve the measured relationship.
        if np.isfinite(candidate_error) and candidate_error < original_error - 1e-6:
            calibrated.loc[row_index, columns] = candidate

    def _select_dependency_templates(self, calibrated, row_index, templates, target_col, rng):
        mode = self.model_config.get("dependency_donor_sampling", "random")
        if mode == "random":
            return rng.integers(0, len(templates), size=len(row_index))
        if mode != "nearest":
            raise ValueError("dependency_donor_sampling must be 'random' or 'nearest'.")
        limit = max(1, int(self.model_config.get("dependency_match_max_templates", 2000)))
        pool = np.arange(len(templates))
        if len(pool) > limit:
            pool = np.sort(rng.choice(pool, limit, replace=False))
        numeric_cols = [col for col in self.numerical_cols if col != target_col]
        categorical_cols = [col for col in self.categorical_cols if col != target_col]
        ranks = calibrated.loc[row_index, numeric_cols].rank(pct=True).fillna(0.5).to_numpy()
        labels = calibrated.loc[row_index, categorical_cols].fillna("Missing").astype(str).to_numpy()
        donor_ranks = np.asarray([[templates[i]["numeric_ranks"].get(col, 0.5) for col in numeric_cols] for i in pool])
        donor_labels = np.asarray([[templates[i]["categorical"].get(col, "Missing") for col in categorical_cols] for i in pool], dtype=object)
        feature_count = len(numeric_cols) + len(categorical_cols)
        if feature_count == 0:
            return rng.choice(pool, size=len(row_index))
        neighbors = min(len(pool), max(1, int(self.model_config.get("dependency_match_neighbors", 5))))
        temperature = max(1e-6, float(self.model_config.get("dependency_match_temperature", 0.05)))
        selected = np.empty(len(row_index), dtype=int)
        # Match within the existing target group and bound the distance matrix.
        for start in range(0, len(row_index), 128):
            stop = min(start + 128, len(row_index))
            distances = np.zeros((stop - start, len(pool)))
            for index in range(len(numeric_cols)):
                distances += np.abs(ranks[start:stop, index, None] - donor_ranks[None, :, index])
            for index in range(len(categorical_cols)):
                distances += labels[start:stop, index, None] != donor_labels[None, :, index]
            distances /= feature_count
            closest = np.argsort(distances, axis=1, kind="stable")[:, :neighbors]
            nearest_distances = np.take_along_axis(distances, closest, axis=1)
            weights = np.exp(-(nearest_distances - nearest_distances[:, :1]) / temperature)
            weights /= weights.sum(axis=1, keepdims=True)
            choices = (rng.random(stop - start)[:, None] > np.cumsum(weights, axis=1)).sum(axis=1)
            selected[start:stop] = pool[closest[np.arange(stop - start), np.minimum(choices, neighbors - 1)]]
        return selected

    def _apply_dependency_calibration(self, calibrated, target_col, rng):
        if not self.model_config.get("dependency_calibration", True):
            return
        if not target_col or target_col not in calibrated.columns:
            return

        strength = float(self.model_config.get("dependency_calibration_strength", 0.70))
        strength = float(np.clip(strength, 0.0, 1.0))
        if strength == 0:
            return
        noise_scale = max(
            0.0,
            float(self.model_config.get("dependency_calibration_noise_scale", 0.1)),
        )

        for target_value, row_index in calibrated.groupby(target_col, sort=False).groups.items():
            conditional = (
                self.calibration_profile
                .get("conditional", {})
                .get(str(target_value), {})
            )
            templates = conditional.get("dependency_templates") or []
            if not templates:
                continue

            selected = self._select_dependency_templates(calibrated, row_index, templates, target_col, rng)
            # Apply the categorical donor jointly across fields. Independent
            # masks create combinations that never occurred in training.
            categorical_donor_mask = rng.random(len(row_index)) < strength
            for col in self.numerical_cols:
                if col == target_col:
                    continue
                quantile_profile = conditional.get("numeric", {}).get(col)
                if not quantile_profile:
                    continue

                q_grid = np.asarray(quantile_profile.get("q", [0.0, 1.0]), dtype=float)
                q_values = np.asarray(quantile_profile.get("values", [0.0, 0.0]), dtype=float)
                donor_ranks = np.asarray(
                    [templates[index]["numeric_ranks"].get(col, 0.5) for index in selected],
                    dtype=float,
                )
                donor_values = np.interp(donor_ranks, q_grid, q_values)
                current = pd.to_numeric(
                    calibrated.loc[row_index, col], errors="coerce"
                ).fillna(self.numeric_stats.get(col, {}).get("mean", 0.0)).to_numpy(dtype=float)
                spread = float(quantile_profile.get("spread", 0.0))
                noise = rng.normal(0.0, spread * noise_scale * strength, len(row_index))
                blended = (1.0 - strength) * current + strength * donor_values + noise

                stats = self.numeric_stats.get(col, {})
                if self.model_config.get("clip_generated_numerics", True):
                    blended = np.clip(
                        blended,
                        stats.get("min", 0.0),
                        stats.get("max", 0.0),
                    )
                if stats.get("is_integer", False):
                    blended = np.rint(blended).astype(int)
                # Blending independent draws contracts variance. Transfer only
                # the blended ordering, retaining the calibrated marginal values.
                order = np.argsort(blended, kind="mergesort")
                restored = np.empty_like(current)
                restored[order] = np.sort(current)
                calibrated.loc[row_index, col] = restored

            for col in self.categorical_cols:
                if col == target_col:
                    continue
                donor_values = np.asarray(
                    [templates[index]["categorical"].get(col, "Missing") for index in selected],
                    dtype=object,
                )
                use_donor = categorical_donor_mask
                current = calibrated.loc[row_index, col].astype(object).to_numpy()
                current[use_donor] = donor_values[use_donor]
                calibrated.loc[row_index, col] = current

    def _prevent_exact_training_matches(self, calibrated, target_col):
        if not self.model_config.get("prevent_exact_training_matches", True):
            return calibrated

        training_hashes = set(self.calibration_profile.get("training_row_hashes") or [])
        if not training_hashes or calibrated.empty:
            return calibrated

        def row_hash(row_index):
            return self._row_hashes(calibrated.loc[[row_index]])[0]

        hashes = pd.Series(self._row_hashes(calibrated), index=calibrated.index)
        for row_index in hashes.index[hashes.isin(training_hashes)]:
            changed = False
            for col in self.numerical_cols:
                if col == target_col:
                    continue
                stats = self.numeric_stats.get(col, {})
                minimum = stats.get("min", 0.0)
                maximum = stats.get("max", 0.0)
                if maximum <= minimum:
                    continue

                original = calibrated.at[row_index, col]
                value = float(original)
                if stats.get("is_integer", False):
                    candidates = (value - 1.0, value + 1.0)
                else:
                    places = stats.get("decimal_places")
                    step = (10.0 ** -int(places)) if places is not None else max((maximum - minimum) * 1e-6, 1e-8)
                    candidates = (value - step, value + step)

                for candidate in candidates:
                    candidate = float(np.clip(candidate, minimum, maximum))
                    if candidate == value:
                        continue
                    if stats.get("is_integer", False):
                        candidate = int(round(candidate))
                    elif places is not None:
                        candidate = round(candidate, int(places))
                    calibrated.at[row_index, col] = candidate
                    if row_hash(row_index) not in training_hashes:
                        changed = True
                        break
                if changed:
                    break
                calibrated.at[row_index, col] = original

            if changed:
                continue

        return calibrated

    def _resample_conditioned_rows(self, frame, probabilities, target, distribution, rng):
        """Adjust class counts using whole synthetic rows, never new labels.

        CTGAN's condition describes the latent features of that row. Relabeling
        it to meet a quota breaks that relationship. Keep decoder probabilities
        aligned with the selected rows too. No real training rows are copied.
        """
        if distribution is None or frame.empty:
            return frame, probabilities
        desired = self._sample_exact_distribution(distribution, len(frame), rng)
        labels = frame[target].fillna("Missing").astype(str).to_numpy()
        values, counts = np.unique(desired.astype(str), return_counts=True)
        # A collapsed/missing generated class cannot be repaired by inventing
        # its label. Preserve this batch and let coverage diagnostics expose it.
        if any(not np.any(labels == value) for value in values):
            return frame, probabilities
        positions = []
        for value, count in zip(values, counts):
            pool = np.flatnonzero(labels == value)
            rng.shuffle(pool)
            positions.extend(pool[:count])
            if count > len(pool):
                positions.extend(rng.choice(pool, count - len(pool), replace=True))
        positions = np.asarray(positions, dtype=int)
        rng.shuffle(positions)
        sampled = frame.iloc[positions].reset_index(drop=True)
        aligned = {
            column: scores.iloc[positions].reset_index(drop=True)
            for column, scores in probabilities.items()
        }
        return sampled, aligned

    def _calibrate_synthetic(self, final_df, seed=None, category_probabilities=None):
        if not self.model_config.get("quality_calibration", True):
            return self._prevent_exact_training_matches(
                final_df.copy(), self.calibration_profile.get("target_column"),
            )
        if not self.calibration_profile:
            return final_df

        calibrated = final_df.copy()
        target_col = self.calibration_profile.get("target_column")
        category_mode = self.model_config.get("category_calibration_mode", "random")
        if category_mode not in {"random", "confidence"}:
            raise ValueError("category_calibration_mode must be 'confidence' or 'random'.")
        probabilities = (category_probabilities or {}) if category_mode == "confidence" else {}
        for col in self.numerical_cols:
            if col in calibrated.columns:
                calibrated[col] = pd.to_numeric(
                    calibrated[col], errors="coerce"
                )
                # Keep integer class labels as '0'/'1', not '0.0'/'1.0'.
                if col != target_col:
                    calibrated[col] = calibrated[col].astype(float)
        rng = np.random.default_rng(get_config_seed(self.config) if seed is None else seed)
        target_aware = bool(self.model_config.get("target_aware_calibration", True)) and target_col in calibrated.columns
        if target_aware:
            target_dist = self.calibration_profile.get("target_distribution")
            if target_dist is None and target_col in self.categorical_cols:
                target_dist = self.calibration_profile["categorical"].get(target_col)
            target_dist = self._synthetic_target_distribution(target_dist)
            if target_col == self.condition_target_column:
                calibrated, probabilities = self._resample_conditioned_rows(
                    calibrated, probabilities, target_col, target_dist, rng,
                )
            else:
                calibrated[target_col] = self._calibrate_categories(
                    calibrated[target_col], target_dist, rng, probabilities.get(target_col),
                )

        for col in self.categorical_cols:
            if col == target_col and target_aware:
                continue

            if target_aware:
                for target_value, group_index in calibrated.groupby(target_col, sort=False).groups.items():
                    distribution = (
                        self.calibration_profile
                        .get("conditional", {})
                        .get(str(target_value), {})
                        .get("categorical", {})
                        .get(col)
                    )
                    if distribution is None:
                        distribution = self.calibration_profile["categorical"].get(col)
                    calibrated.loc[group_index, col] = self._calibrate_categories(
                        calibrated.loc[group_index, col], distribution, rng, probabilities.get(col),
                    )
            else:
                distribution = self.calibration_profile["categorical"].get(col)
                calibrated[col] = self._calibrate_categories(calibrated[col], distribution, rng, probabilities.get(col))

        for col in self.numerical_cols:
            if col == target_col and target_aware:
                continue
            if target_aware:
                for target_value, group_index in calibrated.groupby(target_col, sort=False).groups.items():
                    quantile_profile = (
                        self.calibration_profile
                        .get("conditional", {})
                        .get(str(target_value), {})
                        .get("numeric", {})
                        .get(col)
                    )
                    if quantile_profile is None:
                        quantile_profile = self.calibration_profile["numeric"].get(col)
                    calibrated.loc[group_index, col] = self._quantile_calibrate_values(
                        calibrated.loc[group_index, col].values,
                        quantile_profile,
                        col,
                        rng,
                    )
            else:
                quantile_profile = self.calibration_profile["numeric"].get(col)
                calibrated[col] = self._quantile_calibrate_values(calibrated[col].values, quantile_profile, col, rng)

        if self.model_config.get("correlation_calibration", True):
            if target_aware:
                for target_value, group_index in calibrated.groupby(target_col, sort=False).groups.items():
                    correlation_profile = (
                        self.calibration_profile
                        .get("conditional", {})
                        .get(str(target_value), {})
                        .get("numeric_correlation")
                    )
                    if correlation_profile is None:
                        correlation_profile = self.calibration_profile.get("numeric_correlation")
                    self._impose_numeric_correlation(calibrated, group_index, correlation_profile, rng)
            else:
                self._impose_numeric_correlation(
                    calibrated,
                    calibrated.index,
                    self.calibration_profile.get("numeric_correlation"),
                    rng,
                )

        if target_aware:
            self._apply_dependency_calibration(calibrated, target_col, rng)

        if self.numerical_cols:
            calibrated[self.numerical_cols] = self._postprocess_numerics(calibrated[self.numerical_cols].copy())

        calibrated = self._prevent_exact_training_matches(calibrated, target_col)
        return calibrated.reindex(columns=self.original_columns)

    def _vae_training_sampler(self, mixed_input, target_indices):
        """Give rare classes more complete-record updates without longer epochs."""
        power = float(self.model_config.get("hybrid_vae_sampling_power", 0.0))
        if not np.isfinite(power) or not 0 <= power <= 1:
            raise ValueError("hybrid_vae_sampling_power must be between 0 and 1.")
        self.training_profile["minority_sampling"] = {
            "enabled": False, "power": power, "reference": "training",
            "samples_per_epoch": len(mixed_input),
        }
        if power == 0 or not target_indices:
            return None
        target_values = mixed_input[:, target_indices]
        labels = target_values.argmax(axis=1) if len(target_indices) > 1 else target_values[:, 0]
        _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
        if len(counts) < 2:
            return None
        # Limit repeated exposure to tiny classes. This affects complete rows,
        # whereas target cross-entropy weights alone affect only their labels.
        class_weights = np.minimum((counts.max() / counts) ** power, 5.0)
        weights = class_weights[inverse]
        probabilities = counts * class_weights / weights.sum()
        self.training_profile["minority_sampling"].update({
            "enabled": True, "training_class_counts": counts.tolist(),
            "expected_class_probabilities": probabilities.tolist(),
            "maximum_relative_row_weight": 5.0,
        })
        generator = torch.Generator().manual_seed(get_config_seed(self.config))
        return WeightedRandomSampler(
            torch.as_tensor(weights, dtype=torch.double), len(mixed_input),
            replacement=True, generator=generator,
        )

    def _fit_vae(self, mixed_input, validation_input=None):
        input_dim = int(mixed_input.shape[1])
        self.vae_input_dim = input_dim
        self.latent_dim = self._resolve_latent_dim(input_dim)
        field_weights = [1.0] * len(self.category_sizes)
        class_weights = [None] * len(self.category_sizes)
        target = self.calibration_profile.get("target_column")
        target_indices = []
        numeric_weights = [1.0] * len(self.numerical_cols)
        if target in self.numerical_cols:
            index = self.numerical_cols.index(target)
            numeric_weights[index] = float(self.model_config.get("hybrid_target_loss_weight", 1.0))
            if not np.isfinite(numeric_weights[index]) or numeric_weights[index] <= 0:
                raise ValueError("hybrid_target_loss_weight must be positive and finite.")
            target_indices = [index]
        self.target_reconstruction_profile = {}
        if target in self.categorical_cols:
            target_index = self.categorical_cols.index(target)
            weight = float(self.model_config.get("hybrid_target_loss_weight", 1.0))
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError("hybrid_target_loss_weight must be positive and finite.")
            field_weights[target_index] = weight
            offset = len(self.numerical_cols) + sum(self.category_sizes[:target_index])
            target_indices = list(range(offset, offset + self.category_sizes[target_index]))
            counts = mixed_input[:, offset:offset + self.category_sizes[target_index]].sum(axis=0)
            weights = np.ones_like(counts, dtype=float)
            if self.model_config.get("hybrid_target_class_balance", False):
                weights = np.sqrt(len(mixed_input) / np.maximum(counts, 1.0))
                weights /= max(float(np.average(weights, weights=counts)), 1e-8)
                class_weights[target_index] = torch.as_tensor(weights, dtype=torch.float32, device=self.device)
            self.target_reconstruction_profile = {
                "target": target, "field_weight": weight,
                "classes": self.category_encoder.categories_[target_index].astype(str).tolist(),
                "training_class_counts": counts.astype(int).tolist(), "class_weights": weights.tolist(),
            }

        self.decoder_conditioning = {}
        if self.model_config.get("hybrid_decoder_conditioning", False):
            if not self.model_config.get("hybrid_target_conditioning", False):
                raise ValueError("hybrid_decoder_conditioning requires hybrid_target_conditioning.")
            if target not in self.categorical_cols or len(self.target_reconstruction_profile.get("classes", [])) < 2:
                raise ValueError("hybrid_decoder_conditioning requires a categorical target with at least two training classes.")
            self.decoder_conditioning = {
                "target_column": target, "target_offset": target_indices[0],
                "classes": list(self.target_reconstruction_profile["classes"]),
                "reference": "training", "training_class_counts": counts.astype(int).tolist(),
            }
        self.training_profile["decoder_conditioning"] = deepcopy(self.decoder_conditioning)
        self.vae = VAE(
            input_dim=input_dim,
            latent_dim=self.latent_dim,
            hidden_dims=self._vae_hidden_dims(),
            dropout_rate=float(self.model_config.get("vae_dropout_rate", 0.10)),
            condition_dim=len(self.decoder_conditioning.get("classes", [])),
        ).to(self.device)
        optimizer = optim.Adam(
            self.vae.parameters(),
            lr=float(self.model_config.get("vae_lr", 0.0005)),
            weight_decay=float(self.model_config.get("vae_weight_decay", 1e-6)),
        )

        tensor_data = torch.FloatTensor(mixed_input)
        sampler = self._vae_training_sampler(mixed_input, target_indices)
        loader = DataLoader(
            TensorDataset(tensor_data),
            batch_size=self._batch_size(len(tensor_data)),
            shuffle=sampler is None,
            sampler=sampler,
        )

        epochs = int(
            self.model_config.get("hybrid_vae_epochs")
            or self.model_config.get("epochs", 50)
        )
        beta = float(self.model_config.get("hybrid_vae_beta", 0.0001))
        patience = int(self.model_config.get("patience", max(5, epochs // 5)))
        min_delta = float(self.model_config.get("early_stop_min_delta", 1e-4))
        early_stopping_enabled = bool(
            self.model_config.get("hybrid_vae_early_stopping", True)
        )
        min_epochs = min(
            epochs,
            max(
                1,
                int(self.model_config.get("hybrid_vae_min_epochs", patience)),
            ),
        )
        best_loss = float("inf")
        best_state = None
        best_epoch = 0
        stale_epochs = 0
        stopped_early = False
        self.history = []
        log_interval = max(
            1,
            int(
                self.model_config.get(
                    "hybrid_vae_log_interval",
                    max(1, epochs // 20),
                )
            ),
        )

        self.vae.train()
        epoch_iterator = tqdm(
            range(epochs),
            desc="VAE",
            unit="epoch",
            dynamic_ncols=True,
            disable=self.progress_callback is not None,
        )
        for epoch in epoch_iterator:
            epoch_loss = 0.0
            for batch in loader:
                x = batch[0].to(self.device)
                optimizer.zero_grad()
                recon_x, mu, logvar = self.vae(x, condition=self._decoder_condition_from_input(x))
                loss = vae_loss(
                    recon_x,
                    x,
                    mu,
                    logvar,
                    beta=beta,
                    numeric_dim=len(self.numerical_cols),
                    category_sizes=self.category_sizes,
                    categorical_weight=float(
                        self.model_config.get("hybrid_categorical_loss_weight", 1.0)
                    ),
                    relationship_weight=float(self.model_config.get("hybrid_relationship_loss_weight", 0.0)),
                    category_field_weights=field_weights,
                    category_class_weights=class_weights,
                    numeric_field_weights=numeric_weights,
                    relationship_max_features=int(self.model_config.get("hybrid_relationship_max_features", 256)),
                    relationship_target_indices=target_indices,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.vae.parameters(), max_norm=5.0)
                optimizer.step()
                epoch_loss += loss.item()

            # Formula use: average loss = total epoch loss / number of rows.
            # This makes losses comparable across datasets and batch sizes.
            avg_loss = epoch_loss / max(1, len(loader.dataset))
            if not np.isfinite(avg_loss):
                raise FloatingPointError(
                    f"VAE loss became non-finite at epoch {epoch + 1}."
                )

            validation_loss = None
            if validation_input is not None and len(validation_input):
                self.vae.eval()
                with torch.no_grad():
                    # Generation decodes encoder means. Evaluate that same path
                    # so random posterior noise cannot choose the best epoch.
                    validation_total = 0.0
                    for validation_tensor in self._inference_batches(validation_input):
                        mu, logvar = self.vae.encode(validation_tensor)
                        recon_x = self.vae.decode(mu, condition=self._decoder_condition_from_input(validation_tensor))
                        validation_total += vae_loss(
                            recon_x, validation_tensor, mu, logvar, beta=beta,
                            numeric_dim=len(self.numerical_cols), category_sizes=self.category_sizes,
                            categorical_weight=float(self.model_config.get("hybrid_categorical_loss_weight", 1.0)),
                            relationship_weight=float(self.model_config.get("hybrid_relationship_loss_weight", 0.0)),
                            category_field_weights=field_weights, category_class_weights=class_weights,
                            numeric_field_weights=numeric_weights,
                            relationship_max_features=int(self.model_config.get("hybrid_relationship_max_features", 256)),
                            relationship_target_indices=target_indices,
                        ).item()
                    validation_loss = float(validation_total / len(validation_input))
                self.vae.train()
            selection_loss = validation_loss if validation_loss is not None else avg_loss
            history_item = {"epoch": epoch + 1, "vae_loss": avg_loss}
            if validation_loss is not None:
                history_item["vae_validation_loss"] = validation_loss
            self.history.append(history_item)
            epoch_iterator.set_postfix(loss=f"{avg_loss:.6f}", val_loss=validation_loss)
            if (
                self.progress_callback is None
                and (
                    epoch == 0
                    or (epoch + 1) % log_interval == 0
                    or epoch + 1 == epochs
                )
            ):
                print(
                    f"VAE Epoch {epoch + 1}/{epochs} | "
                    f"Loss: {avg_loss:.6f}",
                    flush=True,
                )

            # Formula use: a new best model must improve by min_delta.
            # Otherwise stale_epochs counts toward early stopping.
            if selection_loss < best_loss - min_delta:
                best_loss = selection_loss
                best_state = {key: value.detach().cpu().clone() for key, value in self.vae.state_dict().items()}
                best_epoch = epoch + 1
                stale_epochs = 0
            else:
                stale_epochs += 1

            if self.progress_callback:
                self.progress_callback({
                    "stage": "vae_epoch",
                    "epoch": epoch + 1,
                    "total_epochs": epochs,
                    "vae_loss": float(avg_loss),
                    "vae_validation_loss": validation_loss,
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "early_stopping_wait": stale_epochs,
                    "early_stopping_enabled": early_stopping_enabled,
                    "minimum_epochs": min_epochs,
                    "patience": patience,
                    "device": self.device_name,
                })

            if (
                early_stopping_enabled
                and epoch + 1 >= min_epochs
                and stale_epochs >= patience
            ):
                stopped_early = True
                if self.progress_callback:
                    self.progress_callback({
                        "stage": "vae_early_stop",
                        "epoch": epoch + 1,
                        "total_epochs": epochs,
                        "early_stopping_wait": stale_epochs,
                        "patience": patience,
                    })
                break

        if best_state is not None and self.model_config.get("hybrid_vae_restore_best", True):
            self.vae.load_state_dict(best_state)
        self.vae_fit_summary = {
            "epochs_completed": len(self.history), "best_epoch": best_epoch,
            "best_loss": float(best_loss), "stopped_early": stopped_early,
            "selection_reference": "validation" if validation_input is not None else "training",
            "restored_best": bool(self.model_config.get("hybrid_vae_restore_best", True)),
        }
        if self.progress_callback:
            self.progress_callback({
                "stage": "vae_complete",
                "epochs_completed": len(self.history),
                "best_loss": float(best_loss),
                "best_epoch": best_epoch,
                "stopped_early": stopped_early,
                "early_stopping_enabled": early_stopping_enabled,
                "device": self.device_name,
            })

    def _latent_frame(self, mixed_input):
        if self.vae is None:
            return pd.DataFrame()

        self.vae.eval()
        with torch.no_grad():
            # Formula use: use the encoder mean mu as the stable latent value
            # for each real row. Both numeric values and one-hot categorical
            # groups have already contributed to this representation.
            vectors = [self.vae.encode(batch)[0].cpu().numpy()
                       for batch in self._inference_batches(mixed_input)]
        latent_vectors = np.concatenate(vectors) if vectors else np.empty((0, self.latent_dim))
        latent_cols = [f"z_{i}" for i in range(self.latent_dim)]
        return pd.DataFrame(latent_vectors, columns=latent_cols)

    def _postprocess_numerics(self, synth_num_df):
        for col in self.numerical_cols:
            stats = self.numeric_stats.get(col, {})
            mean_value = stats.get("mean", 0.0)
            synth_num_df[col] = pd.to_numeric(synth_num_df[col], errors="coerce").fillna(mean_value)

            if self.model_config.get("clip_generated_numerics", True):
                synth_num_df[col] = synth_num_df[col].clip(stats.get("min", mean_value), stats.get("max", mean_value))

            if stats.get("is_integer", False):
                synth_num_df[col] = np.rint(synth_num_df[col]).astype(int)
            elif stats.get("decimal_places") is not None:
                synth_num_df[col] = synth_num_df[col].round(int(stats["decimal_places"]))
        return synth_num_df

    def _decode_mixed(self, decoded, seed=None, sampling=None):
        """Decode a complete row and retain its categorical confidence scores."""
        final_parts, probabilities = [], {}
        if self.numerical_cols:
            numeric = self.num_scaler.inverse_transform(decoded[:, :len(self.numerical_cols)])
            final_parts.append(self._postprocess_numerics(pd.DataFrame(numeric, columns=self.numerical_cols)))
        if self.categorical_cols:
            if self.category_encoder is None:
                raise ValueError("Categorical decoder is missing. Retrain or reload the model.")
            sampling = sampling or self.model_config.get("hybrid_categorical_sampling", "argmax")
            if sampling not in {"argmax", "sample"}:
                raise ValueError("hybrid_categorical_sampling must be 'argmax' or 'sample'.")
            rng = np.random.default_rng(get_config_seed(self.config) if seed is None else seed)
            offset = len(self.numerical_cols)
            categories_out = {}
            for col, categories, size in zip(self.categorical_cols, self.category_encoder.categories_, self.category_sizes):
                logits = decoded[:, offset:offset + size].astype(float)
                logits = logits - logits.max(axis=1, keepdims=True)
                weights = np.exp(logits)
                weights = weights / weights.sum(axis=1, keepdims=True)
                probabilities[col] = pd.DataFrame(weights, columns=np.asarray(categories).astype(str))
                if sampling == "sample":
                    indices = (rng.random(len(weights))[:, None] > np.cumsum(weights, axis=1)).sum(axis=1)
                    indices = np.minimum(indices, size - 1)
                else:
                    indices = weights.argmax(axis=1)
                categories_out[col] = np.asarray(categories, dtype=object)[indices]
                offset += size
            final_parts.append(pd.DataFrame(categories_out).fillna("Missing").astype(str))
        return pd.concat(final_parts, axis=1).reindex(columns=self.original_columns), probabilities

    def _decoder_condition_from_input(self, mixed_input):
        if not self.decoder_conditioning:
            return None
        offset = self.decoder_conditioning["target_offset"]
        return mixed_input[:, offset:offset + len(self.decoder_conditioning["classes"])]

    def _decoder_condition_from_labels(self, labels):
        classes = self.decoder_conditioning["classes"]
        codes = pd.Categorical(pd.Series(labels).fillna("Missing").astype(str), categories=classes).codes
        if np.any(codes < 0):
            raise ValueError("Conditional CTGAN generated a class absent from the VAE's training classes.")
        return np.eye(len(classes), dtype=np.float32)[codes]

    def reconstruct(self, frame):
        """Reconstruct rows through the VAE mean, without CTGAN or calibration."""
        if self.vae is None:
            raise ValueError("VAE is missing. Call fit() or load() first.")
        self.vae.eval()
        with torch.no_grad():
            decoded_batches = [self.vae.decode(self.vae.encode(batch)[0],
                                               condition=self._decoder_condition_from_input(batch)).cpu().numpy()
                               for batch in self._inference_batches(self._mixed_vae_input(frame))]
            decoded = (np.concatenate(decoded_batches) if decoded_batches
                       else np.empty((0, self.vae_input_dim)))
        reconstructed, _ = self._decode_mixed(decoded, sampling="argmax")
        reconstructed.index = frame.index
        return reconstructed

    def _record_generation_diagnostics(self, raw, calibrated, seed):
        if not self.information_reference:
            return
        limit = max(1, int(self.model_config.get("information_diagnostic_rows", 1000)))
        raw_report = summarize_information(self.information_reference, raw.iloc[:limit])
        final_report = summarize_information(self.information_reference, calibrated.iloc[:limit])
        before, after = raw_report["mixed_relationship_mae"], final_report["mixed_relationship_mae"]
        self.information_diagnostics["generation"] = {
            "scope": "most_recent_generation_batch", "generated_rows": len(raw), "seed": int(seed),
            "raw_decoded": raw_report, "calibrated": final_report,
            "calibration_relationship_mae_change": after - before if before is not None and after is not None else None,
        }

    def fit(self, df: pd.DataFrame, validation_df: pd.DataFrame | None = None, progress_callback=None,
            tstr_features=None):
        self.progress_callback = progress_callback
        set_global_seed(get_config_seed(self.config))
        print(f"--- Starting Hybrid VAE-CTGAN Pipeline on {self.device} ---")

        if df.empty or len(df.columns) == 0:
            raise ValueError("Training data must contain at least one column and one row.")
        if validation_df is not None and list(validation_df.columns) != list(df.columns):
            raise ValueError("Validation data must have the same columns as the training data.")

        self.original_columns = df.columns.tolist()
        self.numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        self.categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        self._configure_training(df)
        self._capture_numeric_stats(df)
        self._build_calibration_profile(df)
        self.model_format_version = 2
        self.information_reference = {}
        self.information_diagnostics = {}
        self.calibration_selection = {}
        self.decoder_conditioning_selection = {}
        if self.model_config.get("decoder_conditioning_validation", False):
            from src.decoder_conditioning_selection import select_decoder_conditioning
            self.decoder_conditioning_selection = select_decoder_conditioning(self, df, tstr_features=tstr_features)
            if self.progress_callback:
                self.progress_callback({"stage": "decoder_conditioning_complete",
                                        "report": self.decoder_conditioning_selection})

        # Standardize numerics and one-hot encode categoricals, then train one
        # VAE over the complete mixed record. Every source feature therefore
        # contributes to each row's latent representation.
        print("1. Training VAE on numerical + categorical data...")
        mixed_input = self._mixed_vae_input(df, fit=True)
        if mixed_input.shape[1] == 0:
            raise ValueError("No usable numeric or categorical columns were found for training.")
        validation_input = (
            self._mixed_vae_input(validation_df, fit=False)
            if validation_df is not None and not validation_df.empty
            else None
        )
        # Trial fits and their generation seeds must not change the final
        # model's initialization or batch order when they retain the incumbent.
        set_global_seed(get_config_seed(self.config))
        self._fit_vae(mixed_input, validation_input=validation_input)
        if self.model_config.get("information_diagnostics", True):
            reference = validation_df if validation_df is not None and not validation_df.empty else df
            scope = "validation" if reference is validation_df else "training"
            limit = max(1, int(self.model_config.get("information_diagnostic_rows", 1000)))
            reference = reference.iloc[:limit]
            self.information_reference = build_information_reference(
                reference, self.numerical_cols, self.categorical_cols, scope,
            )
            self.information_diagnostics = {
                "reference": {"scope": scope, "rows": len(reference)},
                "latent_dimensions": self.latent_dim, "encoded_dimensions": self.vae_input_dim,
                "target_reconstruction": self.target_reconstruction_profile,
                "decoder_conditioning": deepcopy(self.decoder_conditioning),
                "vae_reconstruction": summarize_information(
                    self.information_reference, self.reconstruct(reference), paired_reference=reference,
                ),
            }
        hybrid_train_df = self._latent_frame(mixed_input)
        if hybrid_train_df.empty:
            raise ValueError("No usable numeric or categorical columns were found for training.")

        # All original fields remain encoded in z. An optional class condition
        # gives CTGAN an explicit training signal for minority-class latents.
        self.condition_target_column = (
            self._choose_target_column(df)
            if self.model_config.get("hybrid_target_conditioning", False) else None
        )
        discrete_columns = []
        if self.condition_target_column is not None:
            hybrid_train_df[self.condition_field] = (
                df[self.condition_target_column].fillna("Missing").astype(str).to_numpy()
            )
            discrete_columns = [self.condition_field]
            self.model_format_version = 4 if self.decoder_conditioning else 3
        print("2. Training CTGAN on the complete latent space...")
        batch_size = self._batch_size(len(hybrid_train_df))
        pac_size = self._resolve_pac(batch_size)
        ctgan_epochs = int(self.model_config.get("hybrid_ctgan_epochs") or self.model_config.get("epochs", 50))
        if self.progress_callback:
            self.progress_callback({
                "stage": "ctgan_start",
                "epochs": ctgan_epochs,
                "batch_size": batch_size,
                "discriminator_steps": int(
                    self.model_config.get(
                        "hybrid_discriminator_steps",
                        self.model_config.get("discriminator_steps", 1),
                    )
                ),
                "device": self.device_name,
            })

        semantic_weight = float(self.model_config.get("hybrid_semantic_loss_weight", 0.0))
        if not np.isfinite(semantic_weight) or semantic_weight < 0:
            raise ValueError("hybrid_semantic_loss_weight must be finite and nonnegative.")
        target = self.condition_target_column
        semantic_options = {}
        ctgan_class = CTGAN
        if semantic_weight > 0 and target in self.categorical_cols:
            target_index = self.categorical_cols.index(target)
            ctgan_class = SemanticCTGAN
            semantic_options = {
                "vae": self.vae,
                "target_offset": len(self.numerical_cols) + sum(self.category_sizes[:target_index]),
                "target_classes": self.category_encoder.categories_[target_index],
                "condition_field": self.condition_field,
                "semantic_weight": semantic_weight,
            }
        self.ctgan = ctgan_class(
            **semantic_options,
            epochs=ctgan_epochs,
            batch_size=batch_size,
            discriminator_steps=int(
                self.model_config.get(
                    "hybrid_discriminator_steps",
                    self.model_config.get("discriminator_steps", 1),
                )
            ),
            embedding_dim=int(self.model_config.get("hybrid_embedding_dim", 128)),
            generator_dim=self._network_dims("hybrid_generator_dim", (256, 256)),
            discriminator_dim=self._network_dims("hybrid_discriminator_dim", (256, 256)),
            generator_lr=float(self.model_config.get("gan_lr", 0.0002)),
            discriminator_lr=float(self.model_config.get("gan_lr", 0.0002)),
            log_frequency=bool(self.model_config.get("hybrid_log_frequency", True)),
            pac=pac_size,
            verbose=bool(self.model_config.get("hybrid_verbose", True)),
            enable_gpu=self.device.type == "cuda",
        )
        # CTGAN otherwise selects an unindexed GPU independently of the VAE.
        self.ctgan.set_device(self.device)

        ctgan_started_at = time.time()
        progress_callback = self.progress_callback

        # Run CTGAN fitting in a worker thread so the main thread can poll the
        # per-epoch loss history and stream live progress events to the UI.
        fit_error = {}

        def run_ctgan_fit():
            try:
                self.ctgan.fit(hybrid_train_df, discrete_columns=discrete_columns)
            except Exception as exc:  # pragma: no cover - surfaced after join
                fit_error["exception"] = exc

        fit_thread = threading.Thread(target=run_ctgan_fit, daemon=True)
        fit_thread.start()

        last_emitted_epoch = 0
        last_heartbeat = 0.0
        while fit_thread.is_alive():
            fit_thread.join(timeout=1.0)
            latest_epoch = None
            generator_loss = None
            discriminator_loss = None
            loss_values = getattr(self.ctgan, "loss_values", None)
            try:
                if (
                    loss_values is not None
                    and hasattr(loss_values, "empty")
                    and not loss_values.empty
                ):
                    latest_row = loss_values.iloc[-1]
                    latest_epoch = int(latest_row["Epoch"]) + 1
                    generator_loss = float(latest_row["Generator Loss"])
                    discriminator_loss = float(latest_row["Discriminator Loss"])
            except Exception:
                pass

            now = time.time()
            if latest_epoch is not None and latest_epoch != last_emitted_epoch:
                last_emitted_epoch = latest_epoch
                if progress_callback:
                    progress_callback({
                        "stage": "ctgan_progress",
                        "epoch": latest_epoch,
                        "total_epochs": ctgan_epochs,
                        "epochs": ctgan_epochs,
                        "percent": int(round(100.0 * latest_epoch / max(1, ctgan_epochs))),
                        "generator_loss": generator_loss,
                        "discriminator_loss": discriminator_loss,
                        "time_info": f"elapsed {now - ctgan_started_at:.1f}s",
                        "elapsed_seconds": round(now - ctgan_started_at, 1),
                    })
            elif progress_callback and now - last_heartbeat >= 2.0:
                last_heartbeat = now
                progress_callback({
                    "stage": "ctgan_progress",
                    "epochs": ctgan_epochs,
                    "elapsed_seconds": round(now - ctgan_started_at, 1),
                })

        if fit_error.get("exception"):
            raise fit_error["exception"]

        # The worker may have finished before the last poll; capture the final
        # epoch so the progress bar always reaches 100%.
        loss_values = getattr(self.ctgan, "loss_values", None)
        if progress_callback and loss_values is not None:
            try:
                if hasattr(loss_values, "empty") and not loss_values.empty:
                    latest_row = loss_values.iloc[-1]
                    final_epoch = int(latest_row["Epoch"]) + 1
                    if final_epoch != last_emitted_epoch:
                        last_emitted_epoch = final_epoch
                        progress_callback({
                            "stage": "ctgan_progress",
                            "epoch": final_epoch,
                            "total_epochs": ctgan_epochs,
                            "epochs": ctgan_epochs,
                            "percent": int(round(100.0 * final_epoch / max(1, ctgan_epochs))),
                            "generator_loss": float(latest_row["Generator Loss"]),
                            "discriminator_loss": float(latest_row["Discriminator Loss"]),
                            "time_info": f"elapsed {time.time() - ctgan_started_at:.1f}s",
                            "elapsed_seconds": round(time.time() - ctgan_started_at, 1),
                        })
            except Exception:
                pass

        if progress_callback and loss_values is not None:
            try:
                if hasattr(loss_values, "empty") and not loss_values.empty:
                    final_losses = loss_values.tail(1).to_dict("records")[0]
                elif isinstance(loss_values, (list, tuple)) and loss_values:
                    final_losses = loss_values[-1]
                else:
                    final_losses = {}

                if final_losses:
                    safe_losses = {}
                    for key, value in dict(final_losses).items():
                        try:
                            numeric_value = float(value)
                        except (TypeError, ValueError):
                            continue
                        if np.isfinite(numeric_value):
                            safe_losses[str(key)] = round(numeric_value, 4)
                    if safe_losses:
                        progress_callback({
                            "stage": "ctgan_loss_summary",
                            "losses": safe_losses,
                        })
            except Exception:
                pass

        if self.progress_callback:
            self.progress_callback({
                "stage": "ctgan_complete",
                "epochs_completed": ctgan_epochs,
            })

        if self.model_config.get("calibration_validation", False):
            self.select_calibration(df, validation_df, tstr_features=tstr_features)

        print("--- Hybrid Training Complete! ---")
        self.progress_callback = None

    def select_calibration(self, training_df, validation_df, *, tstr_features=None):
        from src.calibration_selection import has_unconfirmed_gain, select_calibration

        self.calibration_selection = select_calibration(
            self, training_df, validation_df, tstr_features=tstr_features,
        )
        skipped = (self.calibration_selection.get("status") == "skipped"
                   and ((validation_df is not None and not validation_df.empty)
                        or self.split_profile.get("validation_mode") == "training_cross_validation"))
        confirm_gain = (self.model_config.get("small_data_cv_confirm_gain", False)
                        and has_unconfirmed_gain(self.calibration_selection,
                                                 self.model_config.get("small_data_cv_min_practical_gain", 5.0)))
        if (self.model_config.get("small_data_cross_validation", False)
                and (skipped or confirm_gain)):
            from src.small_data_validation import select_small_data_calibration
            original = deepcopy(self.calibration_selection)
            alternative = select_small_data_calibration(self, training_df, tstr_features=tstr_features)
            alternative["external_validation_rows"] = 0 if validation_df is None else len(validation_df)
            alternative["external_validation_class_support"] = original.get("class_support", {})
            alternative["trigger"] = "unconfirmed_validation_gain" if confirm_gain else "insufficient_validation_support"
            if confirm_gain:
                alternative["validation_screen"] = original
            if alternative.get("status") == "completed":
                self.calibration_selection = alternative
            else:
                self.calibration_selection["cross_validation_fallback"] = alternative
        if self.progress_callback:
            self.progress_callback({
                "stage": "calibration_complete", "report": self.calibration_selection,
            })
        return self.calibration_selection

    def _generate_uncalibrated(self, num_samples: int, seed: int | None = None):
        if self.ctgan is None:
            raise ValueError("Engine is missing. Call fit() or load() first.")

        generation_seed = get_config_seed(self.config) if seed is None else int(seed)
        set_global_seed(generation_seed)
        restore_ctgan_state = seed is not None and hasattr(self.ctgan, "set_random_state")
        previous_ctgan_state = getattr(self.ctgan, "random_states", None)
        if restore_ctgan_state:
            self.ctgan.set_random_state(generation_seed)
        try:
            synth_hybrid_df = self.ctgan.sample(num_samples)
        finally:
            if restore_ctgan_state:
                self.ctgan.set_random_state(previous_ctgan_state)
        if self.vae is None:
            raise ValueError("VAE decoder is missing. Retrain or reload the model.")
        latent_cols = [f"z_{i}" for i in range(self.latent_dim)]
        synth_latent = synth_hybrid_df.reindex(columns=latent_cols, fill_value=0.0)
        decoder_input = synth_latent.to_numpy()
        if self.decoder_conditioning:
            if self.condition_field not in synth_hybrid_df:
                raise ValueError("Conditional CTGAN output is missing its target class.")
            decoder_input = np.column_stack([
                decoder_input, self._decoder_condition_from_labels(synth_hybrid_df[self.condition_field]),
            ])
        self.vae.eval()
        with torch.no_grad():
            decoded_batches = [self.vae.decode(
                batch[:, :self.latent_dim],
                condition=batch[:, self.latent_dim:] if self.decoder_conditioning else None,
            ).cpu().numpy() for batch in self._inference_batches(decoder_input)]
            decoded = (np.concatenate(decoded_batches) if decoded_batches
                       else np.empty((0, self.vae_input_dim)))
        final_df, category_probabilities = self._decode_mixed(decoded, seed=generation_seed)
        if self.condition_target_column is not None:
            if self.condition_field not in synth_hybrid_df:
                raise ValueError("Conditional CTGAN output is missing its target class.")
            generated_target = synth_hybrid_df[self.condition_field].reset_index(drop=True)
            if self.condition_target_column in self.numerical_cols:
                generated_target = pd.to_numeric(generated_target, errors="raise")
            else:
                generated_target = generated_target.fillna("Missing").astype(str)
            if (self.condition_target_column in self.categorical_cols
                    and self.model_config.get("information_diagnostics", True)):
                decoded_target = final_df[self.condition_target_column].fillna("Missing").astype(str)
                self.information_diagnostics["target_consistency"] = {
                    "scope": "most_recent_uncalibrated_generation_batch",
                    "rows": len(final_df), "target_column": self.condition_target_column,
                    "ctgan_decoder_agreement_pct": float(100.0 * decoded_target.eq(generated_target.astype(str)).mean())
                    if len(final_df) else None,
                    "semantic_loss_weight": float(self.model_config.get("hybrid_semantic_loss_weight", 0.0)),
                    "decoder_conditioning_enabled": bool(self.decoder_conditioning),
                }
            final_df[self.condition_target_column] = generated_target
            # The explicit class condition is more authoritative than decoder logits.
            if self.condition_target_column in category_probabilities:
                scores = category_probabilities[self.condition_target_column]
                for label in scores.columns:
                    scores[label] = generated_target.astype(str).eq(label).astype(float)
        return final_df, category_probabilities

    def generate(self, num_samples: int, seed: int | None = None) -> pd.DataFrame:
        generation_seed = get_config_seed(self.config) if seed is None else int(seed)
        final_df, category_probabilities = self._generate_uncalibrated(num_samples, seed=seed)
        calibrated = self._calibrate_synthetic(
            final_df, seed=generation_seed, category_probabilities=category_probabilities,
        )
        self._record_generation_diagnostics(final_df, calibrated, generation_seed)
        return calibrated

    def evaluate(self, real_df: pd.DataFrame, synthetic_df: pd.DataFrame, target_column: str = None) -> pd.DataFrame:
        return evaluate_tstr(real_df, synthetic_df, target_column=target_column)

    def save(self, model_dir="models/"):
        os.makedirs(model_dir, exist_ok=True)
        if self.vae is not None:
            torch.save(self.vae.state_dict(), os.path.join(model_dir, "vae_weights.pth"))
        self.ctgan.save(os.path.join(model_dir, "ctgan_model.pkl"))
        joblib.dump(self.num_scaler, os.path.join(model_dir, "num_scaler.pkl"))
        if self.category_encoder is not None:
            joblib.dump(self.category_encoder, os.path.join(model_dir, "category_encoder.pkl"))
        joblib.dump(
            {
                "model_format_version": self.model_format_version,
                "condition_target_column": self.condition_target_column,
                "condition_field": self.condition_field,
                "decoder_conditioning": self.decoder_conditioning,
                "decoder_conditioning_selection": self.decoder_conditioning_selection,
                "original_columns": self.original_columns,
                "numerical_cols": self.numerical_cols,
                "categorical_cols": self.categorical_cols,
                "latent_dim": self.latent_dim,
                "vae_input_dim": self.vae_input_dim,
                "vae_batch_norm": self.vae is not None and isinstance(self.vae.bn1, torch.nn.BatchNorm1d),
                "category_sizes": self.category_sizes,
                "numeric_stats": self.numeric_stats,
                "calibration_profile": self.calibration_profile,
                "information_reference": self.information_reference,
                "information_diagnostics": self.information_diagnostics,
                "target_reconstruction_profile": self.target_reconstruction_profile,
                "calibration_selection": self.calibration_selection,
                "training_profile": self.training_profile,
                "vae_fit_summary": self.vae_fit_summary,
                "training_request": self._training_request,
                "split_profile": self.split_profile,
            },
            os.path.join(model_dir, "columns.pkl"),
        )
        with open(os.path.join(model_dir, "config_state.yaml"), "w") as f:
            yaml.dump(self.config, f)
        with open(os.path.join(model_dir, "information_diagnostics.json"), "w", encoding="utf-8") as f:
            json.dump(self.information_diagnostics, f, indent=2, allow_nan=False)
        with open(os.path.join(model_dir, "calibration_selection.json"), "w", encoding="utf-8") as f:
            json.dump(self.calibration_selection, f, indent=2, allow_nan=False)
        with open(os.path.join(model_dir, "decoder_conditioning_selection.json"), "w", encoding="utf-8") as f:
            json.dump(self.decoder_conditioning_selection, f, indent=2, allow_nan=False)
        with open(os.path.join(model_dir, "training_profile.json"), "w", encoding="utf-8") as f:
            json.dump(self.training_profile, f, indent=2, allow_nan=False)

    def load(self, model_dir="models/"):
        with open(os.path.join(model_dir, "config_state.yaml"), "r") as f:
            self.config = yaml.safe_load(f)
        self._training_request = deepcopy(self.config)

        cols = joblib.load(os.path.join(model_dir, "columns.pkl"))
        self._training_request = deepcopy(cols.get("training_request", self.config))
        self.original_columns = cols["original_columns"]
        self.numerical_cols = cols["numerical_cols"]
        self.categorical_cols = cols["categorical_cols"]
        self.latent_dim = cols.get("latent_dim", self._resolve_latent_dim(len(self.numerical_cols)) if self.numerical_cols else 0)
        self.model_format_version = int(cols.get("model_format_version", 1))
        self.condition_target_column = cols.get("condition_target_column")
        self.condition_field = cols.get("condition_field", "__hybrid_target__")
        self.decoder_conditioning = cols.get("decoder_conditioning", {})
        self.decoder_conditioning_selection = cols.get("decoder_conditioning_selection", {})
        if self.model_format_version >= 4 and not self.decoder_conditioning:
            raise ValueError("Conditional VAE checkpoint is missing its decoder-conditioning metadata.")
        if self.model_format_version < 2:
            raise ValueError(
                "This saved model uses the former numeric-only VAE format. "
                "Retrain it so numerical and categorical features both enter latent space."
            )
        self.category_sizes = list(cols.get("category_sizes", []))
        self.vae_input_dim = int(cols.get("vae_input_dim", len(self.numerical_cols)))
        self.numeric_stats = cols.get("numeric_stats", {})
        self.calibration_profile = cols.get("calibration_profile", {})
        self.information_reference = cols.get("information_reference", {})
        self.information_diagnostics = cols.get("information_diagnostics", {})
        self.target_reconstruction_profile = cols.get(
            "target_reconstruction_profile", self.information_diagnostics.get("target_reconstruction", {}),
        )
        self.calibration_selection = cols.get("calibration_selection", {})
        self.training_profile = cols.get("training_profile", {})
        self.vae_fit_summary = cols.get("vae_fit_summary", {})
        self.split_profile = cols.get("split_profile", {})
        self.num_scaler = joblib.load(os.path.join(model_dir, "num_scaler.pkl"))

        category_encoder_path = os.path.join(model_dir, "category_encoder.pkl")
        if self.categorical_cols:
            self.category_encoder = joblib.load(category_encoder_path)
            if not self.category_sizes:
                self.category_sizes = [
                    len(categories) for categories in self.category_encoder.categories_
                ]
        else:
            self.category_encoder = None

        if self.decoder_conditioning:
            target = self.decoder_conditioning.get("target_column")
            if target != self.condition_target_column or target not in self.categorical_cols:
                raise ValueError("Decoder-conditioning target does not match this checkpoint's CTGAN target.")
            target_index = self.categorical_cols.index(target)
            expected_offset = len(self.numerical_cols) + sum(self.category_sizes[:target_index])
            expected_classes = self.category_encoder.categories_[target_index].astype(str).tolist()
            if (self.decoder_conditioning.get("target_offset") != expected_offset
                    or self.decoder_conditioning.get("classes") != expected_classes):
                raise ValueError("Decoder-conditioning classes do not match this checkpoint's categorical encoder.")

        if self.vae_input_dim > 0:
            vae_weights = torch.load(
                os.path.join(model_dir, "vae_weights.pth"),
                map_location=self.device,
                weights_only=True,
            )
            # Older mixed-feature bundles predate BatchNorm. Restore their
            # original computation instead of adding untrained normalization
            # layers or ignoring missing weights. Partial checkpoints still
            # fail the strict load below.
            use_batch_norm = cols.get("vae_batch_norm", any(
                key.startswith(("bn1.", "bn2.", "bn3.", "bn4."))
                for key in vae_weights
            ))
            self.vae = VAE(
                input_dim=self.vae_input_dim,
                latent_dim=self.latent_dim,
                hidden_dims=self._vae_hidden_dims(),
                dropout_rate=float(self.model_config.get("vae_dropout_rate", 0.10)),
                use_batch_norm=use_batch_norm,
                condition_dim=len(self.decoder_conditioning.get("classes", [])),
            ).to(self.device)
            self.vae.load_state_dict(vae_weights)
            self.vae.eval()
        else:
            self.vae = None

        self.ctgan = CTGAN.load(os.path.join(model_dir, "ctgan_model.pkl"))
        # CTGAN.load auto-selects CUDA independently of this engine's device.
        # Honor the requested device so seeded CPU runs survive save/reload.
        self.ctgan.set_device(self.device)
