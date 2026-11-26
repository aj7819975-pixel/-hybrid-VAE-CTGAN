"""Bounded, reproducible training defaults derived from training rows only.

These are starting settings, not a promise of optimal TSTR. Explicit hybrid
settings override the recommendations; validation still selects calibration.
"""

import math
from copy import deepcopy


def resolve_training_profile(config, *, rows, numeric_columns, category_sizes,
                             target_counts=None, device="cpu", device_memory_mb=None):
    resolved = deepcopy(config)
    model = resolved.setdefault("model", {})
    if not model.get("adaptive_training", False):
        for key in list(model):
            if isinstance(model[key], str) and model[key] == "auto":
                del model[key]
        return resolved, {"enabled": False}
    rows = int(rows)
    width = int(numeric_columns + sum(category_sizes))
    if rows < 1 or width < 1:
        raise ValueError("Adaptive training requires nonempty training features.")
    # Category count affects information capacity without making a field with
    # thousands of one-hot levels dictate thousands of latent dimensions.
    effective_width = numeric_columns + sum(1 + math.log2(max(1, n)) for n in category_sizes)
    tier = "small" if rows < 1000 else "medium" if rows < 20000 else "large"
    sparse_support = rows / max(1, effective_width) < 10
    limited_gpu = device == "cuda" and device_memory_mb is not None and device_memory_mb <= 4096
    hidden = [128, 64] if tier == "small" or sparse_support else [256, 128]
    if tier == "large" and not sparse_support and not limited_gpu:
        hidden = [512, 256]
    latent = min(width, 64, max(2, math.ceil(effective_width * 0.75)),
                 max(2, int(math.sqrt(rows))))
    batch = {"small": 32, "medium": 128, "large": 256}[tier]
    if device == "cpu" or limited_gpu:
        batch = min(batch, 128)
    # Bound activation tensors for wide tables. This is a working tensor
    # budget; the whole encoded table still needs CPU memory for CTGAN fitting.
    tensor_budget_mb = float(model.get("adaptive_tensor_budget_mb", 32))
    if not math.isfinite(tensor_budget_mb) or tensor_budget_mb <= 0:
        raise ValueError("adaptive_tensor_budget_mb must be positive and finite.")
    batch_cap = max(2, int(tensor_budget_mb * 1024**2 / (4 * (width + sum(hidden)) * 16)))
    batch = max(2, min(batch, batch_cap, rows))
    batch -= batch % 2
    counts = [int(count) for count in (target_counts or []) if count > 0]
    imbalance = max(counts) / min(counts) if counts else 1.0
    defaults = {
        "hybrid_batch_size": batch,
        "hybrid_inference_batch_size": min(1024, max(2, batch * 4)),
        "hybrid_latent_dim": latent,
        "hybrid_vae_hidden_dims": hidden,
        "hybrid_generator_dim": [hidden[0], hidden[0]],
        "hybrid_discriminator_dim": [hidden[0], hidden[0]],
        "hybrid_embedding_dim": min(128, max(32, latent * 2)),
        "vae_dropout_rate": 0.15 if tier == "small" or sparse_support else 0.05,
        "vae_weight_decay": 1e-5 if tier == "small" or sparse_support else 1e-6,
        "hybrid_vae_epochs": {"small": 120, "medium": 150, "large": 80}[tier],
        "hybrid_ctgan_epochs": {"small": 150, "medium": 200, "large": 100}[tier],
        "hybrid_vae_min_epochs": 15 if tier == "small" else 10,
        "hybrid_relationship_loss_weight": 0.1,
        "hybrid_relationship_max_features": 256,
        "hybrid_target_loss_weight": 2.0 if counts else 1.0,
        "hybrid_target_class_balance": imbalance >= 1.5,
        "hybrid_target_conditioning": True,
        "dependency_max_templates_per_class": 1024,
    }
    overrides = []
    for key, value in defaults.items():
        if model.get(key) is None or model.get(key) == "auto":
            model[key] = value
        else:
            overrides.append(key)
    return resolved, {
        "enabled": True, "version": 1, "tier": tier,
        "reference": "training", "training_rows": rows,
        "encoded_dimensions": width, "effective_dimensions": round(effective_width, 3),
        "estimated_encoded_memory_mb": round(rows * width * 4 / 1024**2, 3),
        "sparse_feature_support": sparse_support,
        "class_counts": counts, "class_imbalance_ratio": round(imbalance, 3),
        "device": device, "device_memory_mb": device_memory_mb,
        "settings": {key: model[key] for key in defaults},
        "explicit_overrides": overrides,
        "test_used_for_selection": False,
    }
