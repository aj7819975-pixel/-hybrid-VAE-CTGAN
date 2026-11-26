"""Use development rows after selection while keeping the final test separate."""

from copy import deepcopy
import time

import pandas as pd


def refit_development_pool(engine, training_df, validation_df, *, progress_callback=None,
                           tstr_features=None):
    """Freeze the selected recipe, then fit once on train + validation.

    No test frame is accepted. Validation scores belong to the selection model,
    not to this refitted model. The returned empty validation frame prevents
    callers from accidentally treating consumed development rows as holdout data.
    """
    model = engine.model_config
    if (not model.get("refit_development_pool", False)
            or validation_df is None or validation_df.empty
            or len(training_df) + len(validation_df) > int(model.get("refit_development_max_rows", 1000))):
        return engine, training_df, validation_df
    if list(training_df.columns) != list(validation_df.columns):
        raise ValueError("Development partitions must have matching columns.")
    if not training_df.index.intersection(validation_df.index).empty:
        raise ValueError("Training and validation partitions must have disjoint row indices.")
    summary = getattr(engine, "vae_fit_summary", {})
    if summary and summary.get("selection_reference") != "validation":
        return engine, training_df, validation_df
    best_epoch = summary.get("best_epoch")
    if not best_epoch:
        # Backward compatibility for checkpoints predating the epoch summary.
        history = [row for row in engine.history if "vae_validation_loss" in row]
        if not history:
            return engine, training_df, validation_df
        best_epoch = min(history, key=lambda row: row["vae_validation_loss"])["epoch"]
    best_epoch = max(1, int(best_epoch))
    config = deepcopy(engine.config)
    config.setdefault("model", {}).update({
        "refit_development_pool": False,
        "hybrid_vae_epochs": best_epoch,
        "hybrid_vae_min_epochs": best_epoch,
        "hybrid_vae_early_stopping": False,
        "hybrid_vae_restore_best": False,
        "calibration_validation": False,
        "decoder_conditioning_validation": False,
        "small_data_cross_validation": False,
        "automatic_baseline_comparison": False,
    })
    # Resolved sizes remain fixed; adapting again would change the chosen recipe.
    development = pd.concat([training_df, validation_df]).sort_index()
    final = type(engine)(config, device=engine.device)
    final.split_profile = {
        **deepcopy(engine.split_profile),
        "validation_mode": "refit_after_selection",
        "selection_training_rows": len(training_df),
        "selection_validation_rows": len(validation_df),
        "training_rows": len(development), "validation_rows": 0,
    }
    report = {
        "status": "running", "test_used_for_selection": False,
        "test_used_for_training": False, "training_rows_before": len(training_df),
        "training_rows_after": len(development), "validation_rows_consumed": len(validation_df),
        "vae_epochs": best_epoch, "generator_fits": 1,
        "selection_scores_apply_to": "pre_refit_model_only",
    }
    if progress_callback:
        progress_callback({"stage": "development_refit_start", "report": report.copy()})
    started = time.perf_counter()
    final.fit(development, validation_df=None, progress_callback=progress_callback,
              tstr_features=tstr_features)
    report.update(status="completed", elapsed_seconds=round(time.perf_counter() - started, 4))
    final.calibration_selection = deepcopy(engine.calibration_selection)
    final.decoder_conditioning_selection = deepcopy(engine.decoder_conditioning_selection)
    final.training_profile["development_refit"] = report
    if progress_callback:
        progress_callback({"stage": "development_refit_complete", "report": report.copy()})
    return final, development, validation_df.iloc[:0].copy()
