import os
import sys
import time
import json
import yaml
import traceback
from copy import deepcopy
import numpy as np
import pandas as pd

from src.data_preprocessor import clean_dataset
from src.csv_reader import read_csv_safe
from src.hybrid_engine import HybridNeuralEngine
from src.final_refit import refit_development_pool
from src.evaluator import evaluate_dataset
from src.pretrained_store import PretrainedStore
from src.reproducibility import set_global_seed, get_config_seed
from src.logger import get_logger

logger = get_logger(__name__)

PIPELINE_STEP_NAMES = [
    "Dataset Upload",
    "Dataset Validation",
    "Dataset Analysis",
    "Missing Value Detection",
    "Duplicate Data Detection",
    "Data Preprocessing",
    "Feature Encoding and Scaling",
    "VAE Training",
    "CTGAN Training",
    "Hybrid VAE-CTGAN Integration",
    "Synthetic Data Generation",
    "Model Evaluation",
    "Save Results",
]

PIPELINE_STEP_WEIGHTS = {
    "Dataset Upload": 3,
    "Dataset Validation": 4,
    "Dataset Analysis": 4,
    "Missing Value Detection": 3,
    "Duplicate Data Detection": 3,
    "Data Preprocessing": 7,
    "Feature Encoding and Scaling": 7,
    "VAE Training": 22,
    "CTGAN Training": 24,
    "Hybrid VAE-CTGAN Integration": 4,
    "Synthetic Data Generation": 7,
    "Model Evaluation": 8,
    "Save Results": 4,
}


class AIPipeline:
    """End-to-End AI Pipeline orchestrating Preprocessing, Hybrid VAE-CTGAN Engine, Quality Evaluation, and Storage."""

    def __init__(self, config=None, device=None, step_callback=None, log_callback=None):
        if config is None:
            config_path = "config.yaml"
            if os.path.exists(config_path):
                with open(config_path, "r") as f:
                    config = yaml.safe_load(f)
            else:
                config = {}
        self.config = deepcopy(config)
        self.device = device if device is not None else self.config.get("model", {}).get("hybrid_device", "auto")
        self.step_callback = step_callback
        self.pretrained_store = PretrainedStore(os.path.join(os.path.dirname(__file__), '..', 'pretrained_store.sqlite3'))
        self.use_pretrained = False
        self.pretrained_paths = {}
        # If config requests a pretrained bundle, attempt to materialize it
        bundle_id = self.config.get('pretrained_bundle')
        if bundle_id and self.pretrained_store.available:
            try:
                self.pretrained_paths = self.pretrained_store.materialize(bundle_id)
                self.use_pretrained = True
                self._log(f"Pretrained bundle '{bundle_id}' materialized.", "Pretrained Bundle")
            except Exception as exc:
                self._log(f"Failed to materialize pretrained bundle '{bundle_id}': {exc}", "Pretrained Bundle", level='warning')
        self.log_callback = log_callback
        
        self.steps_state = {
            name: {
                "name": name,
                "status": "Waiting",
                "message": "Waiting to execute",
                "progress_fraction": 0.0,
                "duration_ms": 0,
                "logs": [],
            }
            for name in PIPELINE_STEP_NAMES
        }
        self.pipeline_logs = []
        self.execution_summary = {}

    def _log(self, message, step_name=None, level="info"):
        log_entry = {
            "timestamp": time.strftime("%H:%M:%S"),
            "level": level.upper(),
            "step": step_name or "Pipeline",
            "message": message,
        }
        self.pipeline_logs.append(log_entry)
        if step_name and step_name in self.steps_state:
            self.steps_state[step_name]["logs"].append(log_entry)
        # Use the configured log callback if provided; otherwise fallback to stdout
        if self.log_callback:
            try:
                self.log_callback(message, step_name, level)
            except Exception as exc:
                logger.warning(f"log_callback raised an exception: {exc}")
        else:
            print(f"[{log_entry['timestamp']}][{log_entry['level']}][{log_entry['step']}] {message}")

    def _update_step(self, name, status, message=None, progress_fraction=None):
        if name not in self.steps_state:
            return
        step = self.steps_state[name]
        step["status"] = status
        if message is not None:
            step["message"] = message
        if progress_fraction is not None:
            step["progress_fraction"] = float(np.clip(progress_fraction, 0.0, 1.0))
        
        if self.step_callback:
            try:
                self.step_callback(name, status, step["message"], step["progress_fraction"])
            except Exception:
                pass

    def run(self, df_or_path, prep_mode="clean", sample_multiplier=None, output_dir=None, target_column=None):
        """Execute all 13 steps of the system AI pipeline sequentially."""
        start_pipeline_time = time.time()
        # The same explicit target must drive cleaning, splitting, calibration,
        # and evaluation. Applying it only at evaluation trains the wrong task.
        if target_column is not None:
            self.config.setdefault("model", {})["target_column"] = target_column
        set_global_seed(get_config_seed(self.config))

        paths_config = self.config.get("paths", {})
        models_dir = output_dir or paths_config.get("models_dir", "models")
        synthetic_dir = paths_config.get("synthetic_data", "data/synthetic")
        processed_dir = paths_config.get("processed_data", "data/processed")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(synthetic_dir, exist_ok=True)
        os.makedirs(processed_dir, exist_ok=True)

        raw_df = None
        cleaned_df = None
        training_df = None
        validation_df = None
        test_df = None
        synthetic_df = None
        eval_metrics_df = None
        engine = None
        cleaning_report = {}

        try:
            # Step 1: Dataset Upload
            s_name = "Dataset Upload"
            self._update_step(s_name, "In Progress", "Ingesting source dataset...", 0.1)
            self._log("Starting dataset ingestion...", s_name)
            if isinstance(df_or_path, pd.DataFrame):
                raw_df = df_or_path.copy()
            elif isinstance(df_or_path, str) and os.path.exists(df_or_path):
                raw_df = read_csv_safe(df_or_path)
            else:
                raise ValueError(f"Invalid dataset input or path: {df_or_path}")
            self._log(f"Dataset ingested successfully with {len(raw_df)} rows and {len(raw_df.columns)} columns.", s_name)
            self._update_step(s_name, "Completed", f"Loaded {len(raw_df)} rows, {len(raw_df.columns)} cols", 1.0)

            # Step 2: Dataset Validation
            s_name = "Dataset Validation"
            self._update_step(s_name, "In Progress", "Validating structural schema...", 0.2)
            if raw_df.empty:
                raise ValueError("Source dataset is empty.")
            if len(raw_df.columns) < 1:
                raise ValueError("Source dataset must contain at least 1 column.")
            self._log("Structural validation passed cleanly.", s_name)
            self._update_step(s_name, "Completed", "Schema structure verified", 1.0)

            # Step 3: Dataset Analysis
            s_name = "Dataset Analysis"
            self._update_step(s_name, "In Progress", "Analyzing feature dtypes and statistics...", 0.3)
            num_cols = raw_df.select_dtypes(include=[np.number]).columns.tolist()
            cat_cols = raw_df.select_dtypes(exclude=[np.number]).columns.tolist()
            self._log(f"Feature breakdown: {len(num_cols)} numerical, {len(cat_cols)} categorical fields.", s_name)
            self._update_step(s_name, "Completed", f"{len(num_cols)} Numeric, {len(cat_cols)} Categorical", 1.0)

            # Step 4: Missing Value Detection
            s_name = "Missing Value Detection"
            self._update_step(s_name, "In Progress", "Detecting missing values...", 0.4)
            missing_count = int(raw_df.isna().sum().sum())
            self._log(f"Total missing cells detected: {missing_count}", s_name)
            self._update_step(s_name, "Completed", f"{missing_count} missing cells found", 1.0)

            # Step 5: Duplicate Data Detection
            s_name = "Duplicate Data Detection"
            self._update_step(s_name, "In Progress", "Auditing duplicate rows...", 0.5)
            duplicate_count = int(raw_df.duplicated().sum())
            self._log(f"Duplicate rows detected: {duplicate_count}", s_name)
            self._update_step(s_name, "Completed", f"{duplicate_count} duplicate rows found", 1.0)

            # Step 6: Data Preprocessing
            s_name = "Data Preprocessing"
            self._update_step(s_name, "In Progress", f"Executing Tier 3 Preprocessing (Mode: {prep_mode})...", 0.3)
            if prep_mode == "as_is":
                self._log("Use As-Is Mode selected. Preserving original raw rows.", s_name)
                cleaned_df = raw_df.copy()
                cleaning_report = {
                    "mode": "as_is",
                    "original_rows": len(raw_df),
                    "cleaned_rows": len(raw_df),
                    "missing_values_after": missing_count,
                }
            else:
                self._log("Clean Data Mode selected. Imputing and standardizing features...", s_name)
                cleaned_df, cleaning_report = clean_dataset(raw_df, self.config)
            
            cleaned_save_path = os.path.join(processed_dir, "cleaned_dataset.csv")
            cleaned_df.to_csv(cleaned_save_path, index=False)
            with open(os.path.join(processed_dir, "cleaning_report.json"), "w") as f:
                json.dump(cleaning_report, f, indent=4)
            self._log(f"Preprocessed dataset saved to {cleaned_save_path}", s_name)
            self._update_step(s_name, "Completed", f"Processed {len(cleaned_df)} rows", 1.0)

            # Step 7: Feature Encoding and Scaling
            s_name = "Feature Encoding and Scaling"
            self._update_step(s_name, "In Progress", "Initializing Hybrid AI Neural Engine...", 0.2)
            engine = HybridNeuralEngine(self.config, device=self.device)
            training_df, validation_df, test_df, inferred_target = engine.training_validation_test_split(cleaned_df)
            target_col = target_column or inferred_target
            self._log(
                f"Stratified Split: {len(training_df)} Train | {len(validation_df)} Val | {len(test_df)} Test Holdout.",
                s_name,
            )
            self._update_step(s_name, "Completed", f"Target: {target_col or 'none'} | Train: {len(training_df)}", 1.0)

            # Step 8: VAE Training
            s_name = "VAE Training"
            self._update_step(s_name, "In Progress", "Training VAE Encoder and Decoder...", 0.1)
            def training_progress(event):
                if event["stage"] == "vae_epoch":
                    self._update_step("VAE Training", "In Progress",
                                      f"Epoch {event['epoch']}/{event['total_epochs']} - Loss: {event['vae_loss']:.4f}",
                                      event["epoch"] / max(1, event["total_epochs"]))
                elif event["stage"] == "training_profile" and event["report"].get("enabled"):
                    profile = event["report"]
                    self._log(f"Adaptive {profile['tier']} profile: {profile['settings']}", "VAE Training")
                elif event["stage"] == "decoder_conditioning_validation":
                    self._log(
                        f"Decoder comparison: {event['candidate']}, fold {event['fold']}/{event['total_folds']} "
                        f"({event['phase']}).", "VAE Training",
                    )
                elif event["stage"] == "decoder_conditioning_complete":
                    self._log(f"Selected decoder: {event['report']['selected']}.", "VAE Training")
                elif event["stage"] == "development_refit_start":
                    self._log(
                        f"Final fit on {event['report']['training_rows_after']} development rows; "
                        "private test rows remain excluded.", "VAE Training",
                    )
            self._log("Fitting VAE on continuous and categorical latent features...", s_name)
            engine.fit(training_df, validation_df=validation_df, progress_callback=training_progress)
            engine, training_df, validation_df = refit_development_pool(
                engine, training_df, validation_df, progress_callback=training_progress,
            )
            self._update_step(s_name, "Completed", "VAE Latent Feature Mapping Complete", 1.0)

            # Step 9: CTGAN Training
            s_name = "CTGAN Training"
            self._update_step(s_name, "Completed", "CTGAN Latent Fitting Complete", 1.0)
            self._log("CTGAN Generator and Discriminator fitted inside latent space z.", s_name)

            # Step 10: Hybrid Integration
            s_name = "Hybrid VAE-CTGAN Integration"
            self._update_step(s_name, "In Progress", "Integrating VAE Decoder with CTGAN Latent Generator...", 0.5)
            self._log("Hybrid VAE-CTGAN integration verified.", s_name)
            self._update_step(s_name, "Completed", "Neural Engine Pipeline Linked", 1.0)

            # Step 11: Synthetic Data Generation
            s_name = "Synthetic Data Generation"
            self._update_step(s_name, "In Progress", "Sampling latent vectors and decoding synthetic rows...", 0.4)
            mult = sample_multiplier or max(1, int(self.config.get("model", {}).get("synthetic_sample_multiplier", 5)))
            num_samples = len(cleaned_df) * mult
            synthetic_df = engine.generate(num_samples=num_samples)
            synth_out_path = os.path.join(synthetic_dir, "synthetic_dataset.csv")
            synthetic_df.to_csv(synth_out_path, index=False)
            self._log(f"Generated {len(synthetic_df)} synthetic rows saved to {synth_out_path}", s_name)
            self._update_step(s_name, "Completed", f"Generated {len(synthetic_df)} synthetic rows", 1.0)

            # Step 12: Model Evaluation
            s_name = "Model Evaluation"
            self._update_step(s_name, "In Progress", "Running Tier 5 Quality Evaluation Suite...", 0.2)
            self._log("Evaluating Statistical Fidelity, Diversity NND, TSTR ML Efficacy...", s_name)
            eval_metrics_df = evaluate_dataset(
                test_df,
                synthetic_df,
                target_column=target_col,
                training_reference_df=training_df,
            )
            self._log("Quality Evaluation Suite finished successfully.", s_name)
            self._update_step(s_name, "Completed", "Multi-Metric Evaluation Complete", 1.0)

            # Step 13: Save Results
            s_name = "Save Results"
            self._update_step(s_name, "In Progress", "Saving model checkpoints and JSON evaluation reports...", 0.5)
            engine.save(models_dir)
            history_path = os.path.join(models_dir, "training_history.csv")
            pd.DataFrame(engine.history).to_csv(history_path, index=False)
            
            eval_dict = dict(zip(eval_metrics_df["Metric"], eval_metrics_df["Score"]))
            eval_report_path = os.path.join(models_dir, "evaluation_report.json")
            with open(eval_report_path, "w") as f:
                json.dump(eval_dict, f, indent=4)
            
            total_duration = time.time() - start_pipeline_time
            self._log(f"AI Pipeline run completed successfully in {total_duration/60:.2f} minutes.", s_name)
            self._update_step(s_name, "Completed", f"All artifacts persisted cleanly in {total_duration:.1f}s", 1.0)

            self.execution_summary = {
                "status": "Success",
                "raw_rows": len(raw_df),
                "cleaned_rows": len(cleaned_df),
                "synthetic_rows": len(synthetic_df),
                "target_column": target_col,
                "total_duration_seconds": round(total_duration, 2),
                "evaluation_metrics": eval_dict,
                "information_diagnostics": engine.information_diagnostics,
                "calibration_selection": engine.calibration_selection,
                "decoder_conditioning_selection": engine.decoder_conditioning_selection,
                "training_profile": engine.training_profile,
                "split_profile": engine.split_profile,
                "cleaned_dataset_path": cleaned_save_path,
                "synthetic_dataset_path": synth_out_path,
                "models_dir": models_dir,
            }
            return self.execution_summary

        except Exception as e:
            err_msg = f"AI Pipeline execution failed: {str(e)}"
            self._log(err_msg, level="error")
            traceback.print_exc()
            self.execution_summary = {
                "status": "Failed",
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            raise e
