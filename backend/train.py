import os
import sys
import yaml
import time
import traceback
import warnings
import pandas as pd

try:
    from backend._project import PROJECT_ROOT
except ModuleNotFoundError:
    from _project import PROJECT_ROOT

from src.ai_pipeline import AIPipeline

warnings.filterwarnings('ignore')

def main():
    print("=== Hybrid VAE-CTGAN Execution Engine (AIPipeline) ===")
    start_time = time.time()
    try:
        with open("config.yaml", "r") as f:
            config = yaml.safe_load(f)

        raw_data_path = os.path.join(
            config['paths']['raw_data'],
            config['paths'].get('dataset_file', 'dataset.csv')
        )

        pipeline = AIPipeline(config=config)
        summary = pipeline.run(raw_data_path)

        print("\n=== AI Pipeline Execution Summary ===")
        print(f"Status: {summary.get('status')}")
        print(f"Raw Input Rows: {summary.get('raw_rows')}")
        print(f"Cleaned Dataset Rows: {summary.get('cleaned_rows')}")
        print(f"Synthetic Dataset Rows: {summary.get('synthetic_rows')}")
        print(f"Target Column: {summary.get('target_column') or 'None'}")
        print("\nQuality Evaluation Metrics:")
        metrics = summary.get("evaluation_metrics", {})
        for metric, score in metrics.items():
            print(f"  - {metric}: {score}")
            
        print(f"\nTotal Pipeline Execution Time: {summary.get('total_duration_seconds'):.2f} seconds ({(summary.get('total_duration_seconds')/60):.2f} mins)")
    except Exception as e:
        print(f"PIPELINE FAILED: {str(e)}")
        traceback.print_exc()

if __name__ == "__main__":
    main()
