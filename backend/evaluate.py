import json
import os
import yaml
import warnings
import pandas as pd

try:
    from backend._project import PROJECT_ROOT
except ModuleNotFoundError:
    from _project import PROJECT_ROOT

from src.data_preprocessor import clean_dataset
from src.csv_reader import read_csv_safe
from src.evaluator import evaluate_dataset
from src.hybrid_engine import HybridNeuralEngine

warnings.filterwarnings("ignore")

def main():
    print("=== Dataset Quality Evaluation ===")

    # 1. Load configurations
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # 2. Define exact file paths (Matching app.py perfectly)
    real_path = os.path.join(
        config["paths"]["raw_data"],
        config["paths"].get("dataset_file", "dataset.csv")
    )
    synth_dir = config["paths"]["synthetic_data"]
    manifest_path = os.path.join(synth_dir, "synthetic_manifest.json")
    synth_path = os.path.join(synth_dir, "synthetic_dataset.csv")
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r") as mf:
                latest_fn = json.load(mf).get("latest_filename")
            if latest_fn and os.path.exists(os.path.join(synth_dir, latest_fn)):
                synth_path = os.path.join(synth_dir, latest_fn)
        except Exception:
            pass

    # 3. Read the data
    raw_real_df = read_csv_safe(real_path)
    real_df, _ = clean_dataset(raw_real_df, config)
    synth_df = pd.read_csv(synth_path)
    split_engine = HybridNeuralEngine(config, device="cpu")
    training_df, _, evaluation_df, target_column = split_engine.training_validation_test_split(real_df)

    # 4. Run the evaluation logic (imported from src.evaluator)
    results_df = evaluate_dataset(
        evaluation_df,
        synth_df,
        target_column=target_column,
        training_reference_df=training_df,
    )

    # 5. Save the output
    out_path = os.path.join(
        config["paths"]["results_dir"],
        "evaluation_report.csv"  # <-- Make sure this matches what app.py expects!
    )
    
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results_df.to_csv(out_path, index=False)

    print("\n--- Final Metrics ---")
    print(results_df.to_string(index=False))
    print(f"\nReport saved to {out_path}")

if __name__ == "__main__":
    main()
