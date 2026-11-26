"""Combine separately trained bundles with explicit per-source relationship status."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.neighbors import NearestNeighbors


def field_key(name: str) -> str:
    """Match spelling variants such as ``Credit Score`` and ``credit_score``."""
    return re.sub(r"[^a-z0-9]", "", str(name).casefold())


STUDENT_FIELD_ALIASES = {
    "sex": "gender",
    "internet": "internetaccess",
    "attendancerate": "attendancepercentage",
    "attendancepercent": "attendancepercentage",
    "attendance": "attendancepercentage",
    "extracurricular": "extracurricularactivities",
    "parenteducation": "parentaleducation",
}


def bridge_field_key(name: str, *, student_performance: bool = False) -> str:
    """Use reviewed student field synonyms only within student performance datasets."""
    key = field_key(name)
    return STUDENT_FIELD_ALIASES.get(key, key) if student_performance else key


def category_key(value) -> str:
    if pd.isna(value):
        return ""
    return " ".join(str(value).strip().casefold().split())


def bridge_category_key(value, field: str) -> str:
    """Normalize equivalent labels before comparing a reviewed shared field."""
    key = category_key(value)
    if field_key(field) in {"gender", "sex"}:
        return {"f": "female", "m": "male"}.get(key, key)
    if field_key(field) in {"parenteducation", "parentaleducation"}:
        return {"bachelors": "bachelor", "masters": "master"}.get(key, key)
    return key


def target_semantic(name: str, domain: str) -> str:
    key = field_key(name)
    if domain == "finance" and key in {
        "approvalstatus", "loanapproved", "loanapproval", "loanstatus"
    }:
        return "loanapproval"
    return key


def target_value(value, semantic: str) -> str:
    key = category_key(value)
    if semantic == "loanapproval":
        if key in {"approved", "approve", "yes", "true", "1", "1.0"}:
            return "approved"
        if key in {"rejected", "reject", "no", "false", "0", "0.0"}:
            return "rejected"
    return key


def numeric_overlap(base: pd.Series, donor: pd.Series, label: str) -> float:
    b = pd.to_numeric(base, errors="coerce").dropna().to_numpy(dtype=float)
    d = pd.to_numeric(donor, errors="coerce").dropna().to_numpy(dtype=float)
    b, d = b[np.isfinite(b)], d[np.isfinite(d)]
    if len(b) < 3 or len(d) < 3:
        raise ValueError(f"Shared field {label!r} has too few valid numerical values.")
    b_low, b_high = np.quantile(b, [0.05, 0.95])
    d_low, d_high = np.quantile(d, [0.05, 0.95])
    span = max(b_high, d_high) - min(b_low, d_low)
    overlap = (1.0 if b_low == d_low else 0.0) if span == 0 else (
        max(0.0, min(b_high, d_high) - max(b_low, d_low)) / span
    )
    if overlap < 0.10:
        raise ValueError(
            f"Shared field {label!r} has incompatible value ranges across datasets. "
            "Check its meaning and units before combining these sources."
        )
    return round(float(overlap), 3)


def categorical_overlap(
    base: pd.Series, donor: pd.Series, label: str, *, enforce: bool = True
) -> dict:
    b = base.map(lambda value: bridge_category_key(value, label))
    d = donor.map(lambda value: bridge_category_key(value, label))
    b, d = b[b != ""], d[d != ""]
    if b.empty or d.empty:
        raise ValueError(f"Shared category {label!r} has no usable values.")
    b_support, d_support = set(b), set(d)
    base_coverage = float(b.isin(d_support).mean())
    donor_coverage = float(d.isin(b_support).mean())
    if enforce and (base_coverage < 0.90 or donor_coverage < 0.50):
        raise ValueError(
            f"Shared category {label!r} has incompatible values across datasets. "
            "Map equivalent categories before combining these sources."
        )
    return {"base_coverage": round(base_coverage, 3), "donor_coverage": round(donor_coverage, 3)}


def plan_composition(options: list[dict], base_id: str, fields: list[dict]) -> dict:
    """Validate selected fields and find available bridges to the target dataset."""
    by_id = {option["id"]: option for option in options}
    if base_id not in by_id:
        raise ValueError("Choose an available dataset for the target.")
    base = by_id[base_id]
    if not isinstance(fields, list) or not fields:
        raise ValueError("Choose at least one X feature.")
    target = base.get("target_column")
    if not target:
        raise ValueError("The target dataset has no available target.")
    if len(fields) > 100:
        raise ValueError("Choose at most 100 fields for one combined dataset.")

    selected = []
    seen_source_fields = set()
    donors: dict[str, list[str]] = defaultdict(list)
    for item in fields:
        if not isinstance(item, dict):
            raise ValueError("Each selected feature needs a dataset and field name.")
        source_id = str(item.get("template_id") or "")
        column = str(item.get("field") or "")
        source = by_id.get(source_id)
        if source is None:
            raise ValueError("A selected field comes from an unavailable dataset.")
        available = (source.get("numerical_fields") or []) + (source.get("categorical_fields") or [])
        if column not in available:
            raise ValueError(f"{column or 'A selected field'} is not an X feature in its source dataset.")
        if (source_id, column) in seen_source_fields:
            raise ValueError(f"The feature {column!r} was selected twice from one dataset.")
        seen_source_fields.add((source_id, column))
        key = field_key(column)
        if not key:
            raise ValueError("Choose a feature with a valid name.")
        selected.append({"template_id": source_id, "field": column})
        if source_id != base_id:
            donors[source_id].append(column)

    if not donors:
        raise ValueError("Choose features from at least two datasets for a combined run.")
    field_counts = Counter(field_key(item["field"]) for item in selected)
    output_keys = {field_key(target)}
    for item in selected:
        column = item["field"]
        key = field_key(column)
        output_name = (
            f"{column} ({by_id[item['template_id']]['name']})"
            if field_counts[key] > 1 or key in output_keys else column
        )
        if field_key(output_name) in output_keys:
            output_name = f"{output_name} [{item['template_id']}]"
        suffix = 2
        while field_key(output_name) in output_keys:
            output_name = f"{column} [{item['template_id']}-{suffix}]"
            suffix += 1
        item["output_field"] = output_name
        output_keys.add(field_key(output_name))
    bridges, categorical_bridges, target_bridges = {}, {}, {}
    for source_id in donors:
        source = by_id[source_id]
        same_domain = source.get("category") == base.get("category")
        student_performance = (
            same_domain and base.get("category") == "education"
            and base.get("topic") == source.get("topic") == "Student performance"
        )
        bridge_key = lambda name: bridge_field_key(
            name, student_performance=student_performance
        )
        base_numeric = {bridge_key(name): name for name in base.get("numerical_fields") or []}
        base_categorical = {bridge_key(name): name for name in base.get("categorical_fields") or []}
        donor_numeric = {
            bridge_key(name): name for name in source.get("numerical_fields") or []
        }
        donor_categorical = {
            bridge_key(name): name for name in source.get("categorical_fields") or []
        }
        bridges[source_id] = [
            (base_numeric[key], donor_numeric[key])
            for key in sorted(base_numeric.keys() & donor_numeric.keys())
        ] if same_domain else []
        categorical_bridges[source_id] = [
            (base_categorical[key], donor_categorical[key])
            for key in sorted(base_categorical.keys() & donor_categorical.keys())
        ] if same_domain else []
        source_target = source.get("target_column")
        if same_domain and source_target and target_semantic(target, base["category"]) == target_semantic(
            source_target, base["category"]
        ):
            target_bridges[source_id] = source_target

    return {
        "category": base["category"],
        "topic": base.get("topic"),
        "base_template_id": base_id,
        "target_column": target,
        "fields": selected,
        "bridges": bridges,
        "categorical_bridges": categorical_bridges,
        "target_bridges": target_bridges,
        "source_names": {source_id: by_id[source_id]["name"] for source_id in [base_id, *donors]},
        "source_topics": {source_id: by_id[source_id].get("topic") for source_id in [base_id, *donors]},
        "source_categories": {source_id: by_id[source_id].get("category") for source_id in [base_id, *donors]},
    }


def validate_composition_sources(plan: dict, training: dict[str, pd.DataFrame]) -> dict:
    """Check real training ranges and categories before synthetic generation."""
    base = training[plan["base_template_id"]]
    details = {}
    for source_id, anchors in plan["bridges"].items():
        donor = training[source_id]
        categorical_pairs = plan["categorical_bridges"][source_id]
        if len(anchors) + len(categorical_pairs) < 2:
            details[source_id] = {
                "relationship_status": "independent_sampling",
                "reason": (
                    "Different domains cannot be matched by field names alone."
                    if plan["source_categories"][source_id] != plan["category"]
                    else "Fewer than two shared fields with the outcome dataset."
                ),
                "target_matching_available": False,
            }
            continue
        numeric, categorical, valid_numeric, valid_categorical, rejected = {}, {}, [], [], {}
        for base_name, donor_name in anchors:
            try:
                numeric[base_name] = numeric_overlap(base[base_name], donor[donor_name], base_name)
                valid_numeric.append((base_name, donor_name))
            except ValueError as error:
                rejected[base_name] = str(error)
        for base_name, donor_name in categorical_pairs:
            try:
                categorical[base_name] = categorical_overlap(
                    base[base_name], donor[donor_name], base_name
                )
                valid_categorical.append((base_name, donor_name))
            except ValueError as error:
                rejected[base_name] = str(error)

        def joint_coverage(pairs):
            if not pairs:
                return None
            base_groups = pd.Series(list(zip(*[
                base[base_name].map(lambda value: bridge_category_key(value, base_name))
                for base_name, _ in pairs
            ])))
            donor_groups = set(zip(*[
                donor[donor_name].map(lambda value: bridge_category_key(value, base_name))
                for base_name, donor_name in pairs
            ]))
            return float(base_groups.isin(donor_groups).mean())

        group_coverage = joint_coverage(valid_categorical)
        while len(valid_categorical) > 1 and group_coverage < 0.90:
            alternatives = [
                (joint_coverage(valid_categorical[:index] + valid_categorical[index + 1:]), index)
                for index in range(len(valid_categorical))
            ]
            _, remove_index = max(alternatives)
            removed, _ = valid_categorical.pop(remove_index)
            rejected[removed] = "Shared category combinations do not cover the outcome dataset."
            categorical.pop(removed)
            group_coverage = joint_coverage(valid_categorical)
        if group_coverage is not None and group_coverage < 0.90:
            removed, _ = valid_categorical.pop()
            rejected[removed] = "Shared category combinations do not cover the outcome dataset."
            categorical.pop(removed)
            group_coverage = None

        if len(valid_numeric) + len(valid_categorical) < 2:
            details[source_id] = {
                "relationship_status": "independent_sampling",
                "reason": "; ".join(rejected.values()) or "Fewer than two compatible shared fields.",
                "rejected_anchors": rejected,
                "target_matching_available": False,
            }
            continue
        target_used = False
        source_target = plan["target_bridges"].get(source_id)
        if source_target:
            semantic = target_semantic(plan["target_column"], plan["category"])
            base_classes = {
                target_value(value, semantic) for value in base[plan["target_column"]].dropna()
            } - {""}
            donor_classes = {
                target_value(value, semantic) for value in donor[source_target].dropna()
            } - {""}
            target_used = bool(base_classes and base_classes <= donor_classes)
        details[source_id] = {
            "relationship_status": "estimated_from_shared_fields",
            "numeric_overlap": numeric,
            "categorical_overlap": categorical,
            "numeric_anchors": valid_numeric,
            "categorical_anchors": valid_categorical,
            "rejected_anchors": rejected,
            "categorical_group_coverage": (
                round(group_coverage, 3) if group_coverage is not None else None
            ),
            "target_matching_available": target_used,
        }
    return details


def sample_independent_rows(
    donor_rows: pd.DataFrame,
    selected_fields: list[str],
    row_count: int,
    *,
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Keep a donor's selected fields together without inventing cross-source links."""
    if donor_rows.empty:
        raise ValueError("The source dataset has no generated rows.")
    rng = rng if rng is not None else np.random.default_rng()
    chosen = rng.choice(len(donor_rows), size=row_count, replace=len(donor_rows) < row_count)
    attached = donor_rows.iloc[chosen][selected_fields].reset_index(drop=True)
    return attached, {
        "relationship_status": "independent_sampling",
        "unique_donor_row_fraction": round(len(set(chosen)) / row_count, 4) if row_count else None,
    }


def match_synthetic_rows(
    base_rows: pd.DataFrame,
    donor_rows: pd.DataFrame,
    anchors: list[tuple[str, str]],
    selected_fields: list[str],
    *,
    categorical_anchors: list[tuple[str, str]] | None = None,
    target_pair: tuple[str, str] | None = None,
    target_semantic_name: str = "",
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Sample whole donor rows from nearby, compatible synthetic records."""
    categorical_anchors = categorical_anchors or []
    if len(anchors) + len(categorical_anchors) < 2:
        raise ValueError("At least two shared fields are needed for matching.")
    if not len(base_rows) or not len(donor_rows):
        raise ValueError("Both datasets must contain generated rows.")
    rng = rng if rng is not None else np.random.default_rng()
    overlap = {}
    base_values, donor_values = [], []
    for base_name, donor_name in anchors:
        overlap[base_name] = (
            numeric_overlap(base_rows[base_name], donor_rows[donor_name], base_name)
            if len(base_rows) >= 3 and len(donor_rows) >= 3 else None
        )
        b = pd.to_numeric(base_rows[base_name], errors="coerce").to_numpy(dtype=float)
        d = pd.to_numeric(donor_rows[donor_name], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(b).all() or not np.isfinite(d).all():
            raise ValueError(f"Shared field {base_name!r} contains invalid numbers.")
        scale = max(float(np.std(np.concatenate([b, d]))), 1e-9)
        base_values.append(b / scale)
        donor_values.append(d / scale)

    base_matrix = np.column_stack(base_values) if base_values else np.empty((len(base_rows), 0))
    donor_matrix = np.column_stack(donor_values) if donor_values else np.empty((len(donor_rows), 0))
    categorical = {
        base_name: categorical_overlap(
            base_rows[base_name], donor_rows[donor_name], base_name, enforce=False
        )
        for base_name, donor_name in categorical_anchors
    }
    active_categorical = list(categorical_anchors)
    base_labels = {
        pair: base_rows[pair[0]].map(
            lambda value: bridge_category_key(value, pair[0])
        ).tolist()
        for pair in categorical_anchors
    }
    donor_labels = {
        pair: donor_rows[pair[1]].map(
            lambda value: bridge_category_key(value, pair[0])
        ).tolist()
        for pair in categorical_anchors
    }
    exact_numeric_anchors = []
    for pair in anchors:
        base_name, donor_name = pair
        if (donor_name not in selected_fields
                or field_key(base_name) != "age" or field_key(donor_name) != "age"):
            continue
        base_numeric = pd.to_numeric(base_rows[base_name], errors="coerce").to_numpy(dtype=float)
        donor_numeric = pd.to_numeric(donor_rows[donor_name], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(base_numeric).all() or not np.isfinite(donor_numeric).all():
            continue
        if (not np.allclose(base_numeric, np.rint(base_numeric))
                or not np.allclose(donor_numeric, np.rint(donor_numeric))):
            continue
        base_integers = np.rint(base_numeric).astype(np.int64)
        donor_integers = np.rint(donor_numeric).astype(np.int64)
        if len(set(base_integers)) > 30 or not set(base_integers) <= set(donor_integers):
            continue
        exact_numeric_anchors.append(pair)
        base_labels[pair] = base_integers.tolist()
        donor_labels[pair] = donor_integers.tolist()

    def category_groups(pairs, labels, length):
        return list(zip(*(labels[pair] for pair in pairs))) if pairs else [()] * length

    def category_coverage(pairs):
        group_pairs = [*exact_numeric_anchors, *pairs]
        donor_support = set(category_groups(group_pairs, donor_labels, len(donor_rows)))
        return sum(group in donor_support for group in category_groups(
            group_pairs, base_labels, len(base_rows)
        )) / len(base_rows)

    dropped_categorical = []
    while category_coverage(active_categorical) < 1.0:
        removable = [
            pair for pair in active_categorical
            if pair[1] not in selected_fields
            and len(anchors) + len(active_categorical) > 2
        ]
        if not removable:
            raise ValueError(
                "A generated shared category has no compatible donor rows. "
                "Try a larger row count or another source."
            )
        removed = max(removable, key=lambda pair: category_coverage(
            [candidate for candidate in active_categorical if candidate != pair]
        ))
        active_categorical.remove(removed)
        dropped_categorical.append(removed)
    categorical = {
        base_name: categorical[base_name] for base_name, _ in active_categorical
    }
    group_pairs = [*exact_numeric_anchors, *active_categorical]
    base_groups = category_groups(group_pairs, base_labels, len(base_rows))
    donor_groups: dict[tuple, list[int]] = defaultdict(list)
    for i, group in enumerate(category_groups(
        group_pairs, donor_labels, len(donor_rows)
    )):
        donor_groups[group].append(i)
    if target_pair:
        base_targets = [target_value(value, target_semantic_name) for value in base_rows[target_pair[0]]]
        donor_targets = [target_value(value, target_semantic_name) for value in donor_rows[target_pair[1]]]
    else:
        base_targets, donor_targets = [], []

    chosen, match_distances, target_matches = [], [], 0
    neighbor_cache = {}
    for row_number, category_group in enumerate(base_groups):
        candidates = donor_groups.get(category_group, [])
        if not candidates:
            raise ValueError(
                "A generated shared category has no compatible donor rows. "
                "Try a larger row count or another source."
            )
        matched_target = False
        if target_pair:
            same_target = [i for i in candidates if donor_targets[i] == base_targets[row_number]]
            if not same_target:
                raise ValueError(
                    "A generated outcome class has no compatible donor rows. "
                    "Try a larger row count or another source."
                )
            candidates = same_target
            matched_target = True
        target_matches += int(matched_target)
        cache_key = (category_group, base_targets[row_number] if matched_target else None)
        if cache_key not in neighbor_cache:
            candidate_array = np.asarray(candidates, dtype=int)
            if anchors:
                model = NearestNeighbors(n_neighbors=min(12, len(candidate_array)))
                model.fit(donor_matrix[candidate_array])
            else:
                model = None
            neighbor_cache[cache_key] = candidate_array, model
        candidate_array, model = neighbor_cache[cache_key]
        if model is None:
            local_indices = np.arange(len(candidate_array))
            distances = np.zeros(len(local_indices))
        else:
            row_distances, row_indices = model.kneighbors(base_matrix[row_number:row_number + 1])
            distances, local_indices = row_distances[0], row_indices[0]
        positive = distances[distances > 1e-9]
        temperature = max(float(np.median(positive)) * 0.3 if len(positive) else 0.0, 0.05)
        weights = np.exp(-(distances - distances.min()) / temperature)
        weights /= weights.sum()
        pick = int(rng.choice(len(local_indices), p=weights))
        chosen.append(int(candidate_array[local_indices[pick]]))
        match_distances.append(float(distances[pick]))
    attached = donor_rows.iloc[chosen][selected_fields].reset_index(drop=True)
    return attached, {
        "anchor_overlap": overlap,
        "categorical_overlap": categorical,
        "used_numeric_anchors": anchors,
        "exact_numeric_anchors": exact_numeric_anchors,
        "used_categorical_anchors": active_categorical,
        "dropped_synthetic_anchors": dropped_categorical,
        "mean_standardized_match_distance": round(float(np.mean(match_distances)), 4),
        "p95_standardized_match_distance": round(float(np.quantile(match_distances, 0.95)), 4),
        "unique_donor_row_fraction": round(len(set(chosen)) / len(base_rows), 4),
        "target_match_fraction": round(target_matches / len(base_rows), 4) if target_pair else None,
        "relationship_status": "estimated_from_shared_fields",
    }


def column_fidelity_metrics(output: pd.DataFrame, plan: dict, training: dict[str, pd.DataFrame]) -> list[dict]:
    """Compare each output margin with its own source; lower distance is better."""
    fields = [*plan["fields"], {
        "template_id": plan["base_template_id"], "field": plan["target_column"]
    }]
    metrics = []
    for item in fields:
        field, source_id = item["field"], item["template_id"]
        output_field = item.get("output_field", field)
        generated = output[output_field].dropna()
        reference = training[source_id][field].dropna()
        generated_num = pd.to_numeric(generated, errors="coerce")
        reference_num = pd.to_numeric(reference, errors="coerce")
        if generated.empty or reference.empty:
            measure, distance = "unavailable", None
        elif (generated_num.notna().all()
                and reference_num.notna().all()):
            measure = "KS distance"
            distance = float(ks_2samp(generated_num, reference_num).statistic)
        else:
            measure = "category TVD"
            a = generated.map(category_key).value_counts(normalize=True)
            b = reference.map(category_key).value_counts(normalize=True)
            values = a.index.union(b.index)
            distance = float((a.reindex(values, fill_value=0) - b.reindex(values, fill_value=0)).abs().sum() / 2)
        metrics.append({
            "field": output_field,
            "source_field": field,
            "source_id": source_id,
            "measure": measure,
            "distance": round(distance, 4) if distance is not None else None,
            "generated_rows": len(generated),
            "reference_rows": len(reference),
        })
    return metrics
