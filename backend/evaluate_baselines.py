import os
import yaml
import json
import pandas as pd

try:
    from backend._project import PROJECT_ROOT
except ModuleNotFoundError:
    from _project import PROJECT_ROOT

from src.evaluator import evaluate_tstr, use_full_data_fidelity_metrics
from src.data_preprocessor import clean_dataset
from src.csv_reader import read_csv_safe
from src.runtime_store import merge_latest_hybrid_metrics
from src.hybrid_engine import HybridNeuralEngine


def utility_payload(eval_df):
    scores = dict(zip(eval_df['Metric'], eval_df['Score']))
    status = eval_df.loc[eval_df['Metric'] == 'TSTR Available']
    payload = {
        name: (float(scores[key]) / 100 if pd.notna(scores.get(key)) else None)
        for name, key in {
            'Accuracy': 'TSTR Accuracy (%)', 'Precision': 'TSTR Precision (%)',
            'Recall': 'TSTR Recall (%)', 'F1-score': 'TSTR F1-Score (%)',
        }.items()
    }
    payload['Available'] = bool(scores.get('TSTR Available', 0))
    payload['Reason'] = str(status.iloc[0]['Details']) if not status.empty else ''
    return payload

def get_latest_synthetic_path(synth_dir):
    manifest_path = os.path.join(synth_dir, "synthetic_manifest.json")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
            latest_filename = manifest.get("latest_filename")
            latest_path = os.path.join(synth_dir, latest_filename) if latest_filename else None
            if latest_path and os.path.exists(latest_path):
                return latest_path
        except Exception as e:
            print(f"[WARNING] Could not read synthetic manifest: {e}")
    return os.path.join(synth_dir, "synthetic_dataset.csv")


def load_hybrid_evaluation_metrics(results_dir):
    """Load the hybrid's holdout-based evaluation written by the app run."""
    report_path = os.path.join(results_dir, "evaluation_report.csv")
    if not os.path.exists(report_path):
        return None
    try:
        eval_df = pd.read_csv(report_path)
        return dict(zip(eval_df["Metric"], eval_df["Score"]))
    except Exception as e:
        print(f"[WARNING] Could not read hybrid evaluation report: {e}")
        return None

def main(config_data=None, *, training_df=None, evaluation_df=None, target_column=None,
         tstr_features=None, include_gan=True, full_real_df=None):
    print("=== Evaluation Pipeline: Cross-Sectional Baseline Comparisons (Objective 3) ===")

    # 1. Load configuration mappings
    if config_data is None:
        with open("config.yaml", "r") as f:
            config_data = yaml.safe_load(f)
    scoped_run = training_df is not None

    real_path = os.path.join(config_data["paths"]["raw_data"], config_data["paths"].get("dataset_file", "dataset.csv"))
    synth_dir = config_data["paths"]["synthetic_data"]
    results_dir = config_data["paths"]["results_dir"]

    if not scoped_run:
        # 2. Check for original source baseline criteria
        if not os.path.exists(real_path):
            print(f"[ERROR] Reference baseline data missing from path: {real_path}")
            return
    
        raw_real_df = read_csv_safe(real_path)
        real_df, _ = clean_dataset(raw_real_df, config_data)
        full_real_df = real_df
        split_engine = HybridNeuralEngine(config_data, device="cpu")
        training_df, _, evaluation_df, target_column = split_engine.training_validation_test_split(real_df)
    elif evaluation_df is None:
        raise ValueError("Scoped comparison requires the original test partition.")
    if full_real_df is None:
        full_real_df = pd.concat([training_df, evaluation_df], ignore_index=True)

    # Architectural mapping for comparative targets
    model_files = {
        "Standard VAE": "baseline_vae.csv",
        "Standard GAN": "baseline_gan.csv",
        "Standard CTGAN": "baseline_ctgan.csv",
        "Hybrid VAE-CTGAN": "synthetic_dataset.csv"  # Links with app.py target output filename
    }

    if not include_gan:
        model_files.pop("Standard GAN")

    # 3. Read runtime profiling metrics
    runtime_json_path = os.path.join(results_dir, "runtime_metrics.json")
    if os.path.exists(runtime_json_path):
        with open(runtime_json_path, "r") as f:
            computational_metrics = json.load(f)
    else:
        print("[WARNING] Compiled runtime logs missing. Resetting metric benchmarks to 0.")
        computational_metrics = {m: {"Execution Time (ms)": 0, "Latency (ms)": 0, "Memory Usage (MB)": 0} for m in model_files}

    # Keep missing runtime telemetry explicit instead of fabricating benchmark values.
    if "Hybrid VAE-CTGAN" not in computational_metrics:
        computational_metrics["Hybrid VAE-CTGAN"] = {
            "Execution Time (ms)": 0,
            "Latency (ms)": 0,
            "Memory Usage (MB)": 0
        }

    if not scoped_run:
        computational_metrics = merge_latest_hybrid_metrics(
            computational_metrics,
            config_data,
        )
    with open(runtime_json_path, "w") as f:
        json.dump(computational_metrics, f, indent=4)

    # 4. Initialize structural nested dashboard JSON template matching your script logic properties
    dashboard_data = {
        "Statistical fidelity": {"metrics": ["Mean", "Population Variance", "Correlation", "Category Distribution", "Categorical Association"], "data": []},
        "Diversity": {"metrics": ["Nearest Neighbor Distance"], "data": []},
        "Usability": {"metrics": ["Accuracy", "F1-score", "Precision", "Recall"], "data": []},
        "Computational performance": {"metrics": ["Execution Time (ms)", "Latency (ms)", "Memory Usage (MB)"], "data": []}
    }
    # Same classifier, features, proxy exclusions and untouched test rows.
    # This reference measures how predictable the task is using real training
    # records, independently of any synthetic generator.
    reference_report = evaluate_tstr(
        evaluation_df, training_df, target_column=target_column,
        training_reference_df=training_df, tstr_features=tstr_features,
    )
    dashboard_data['Real-data reference'] = utility_payload(reference_report)
    reference_report.to_csv(os.path.join(results_dir, 'real_data_reference_report.csv'), index=False)

    # 5. Pipeline Comparative Loop Execution
    for model_name, filename in model_files.items():
        filepath = get_latest_synthetic_path(synth_dir) if model_name == "Hybrid VAE-CTGAN" else os.path.join(synth_dir, filename)
        
        if not os.path.exists(filepath):
            print(f"[SKIP] Assessment bypassed for {model_name}. System could not allocate: {filepath}")
            continue
            
        print(f"Running metrics assessment for: {model_name}...")
        synth_df = pd.read_csv(filepath)
        
        # Recompute every model on the same current holdout. Reusing a cached
        # Hybrid report can silently compare different datasets or runs.
        eval_df = evaluate_tstr(
            evaluation_df, synth_df, target_column=target_column,
            training_reference_df=training_df, tstr_features=tstr_features,
        )
        eval_df = use_full_data_fidelity_metrics(eval_df, full_real_df, synth_df)
        eval_dict = dict(zip(eval_df['Metric'], eval_df['Score']))
        report_name = os.path.splitext(filename)[0] + '_comparison_report.csv'
        eval_df.to_csv(os.path.join(results_dir, report_name), index=False)
        
        # Note: Divide by 100 to map percentages cleanly back to the frontend decimal layout matrix
        dashboard_data["Statistical fidelity"]["data"].append({
            "model": model_name,
            "Correlation": round(eval_dict.get("Correlation Similarity (%)", 0) / 100, 5),
            "Mean": round(eval_dict.get("Mean Similarity (%)", 0) / 100, 3),
            "Population Variance": round(eval_dict.get("Population-Variance Similarity (%)", 0) / 100, 3),
            "Category Distribution": round(eval_dict.get("Category-Distribution Similarity (%)", 0) / 100, 3),
            "Categorical Association": round(eval_dict.get("Categorical-Association Similarity (%)", 0) / 100, 3)
        })
        
        dashboard_data["Diversity"]["data"].append({
            "model": model_name,
            "Nearest Neighbor Distance": round(eval_dict.get("NND (Overfit Check)", 0), 4)
        })
        
        dashboard_data["Usability"]["data"].append({
            "model": model_name,
            **utility_payload(eval_df),
        })
        
        dashboard_data["Computational performance"]["data"].append({
            "model": model_name,
            **computational_metrics.get(model_name, {"Execution Time (ms)": 0, "Latency (ms)": 0, "Memory Usage (MB)": 0})
        })

    # 6. Save JSON dataset payload directly to results folder configuration
    out_path = os.path.join(results_dir, "dashboard_data.json")
    with open(out_path, "w") as f:
        json.dump(dashboard_data, f, indent=4, allow_nan=False)
        
    print(f"\n[SUCCESS] Baseline evaluations compiled successfully and written out to: {out_path}")
    return dashboard_data

if __name__ == "__main__":
    main()
