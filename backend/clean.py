import json
import os

try:
    from backend._project import PROJECT_ROOT
except ModuleNotFoundError:
    from _project import PROJECT_ROOT

import pandas as pd
import yaml

from src.data_preprocessor import clean_dataset
from src.csv_reader import read_csv_safe


def main():
    with open("config.yaml", "r") as config_file:
        config = yaml.safe_load(config_file)

    raw_path = os.path.join(
        config["paths"]["raw_data"],
        config["paths"].get("dataset_file", "dataset.csv"),
    )
    processed_dir = config["paths"].get("processed_data", "data/processed")
    os.makedirs(processed_dir, exist_ok=True)

    raw = read_csv_safe(raw_path)
    cleaned, report = clean_dataset(raw, config)
    cleaned_path = os.path.join(processed_dir, "cleaned_dataset.csv")
    report_path = os.path.join(processed_dir, "cleaning_report.json")
    cleaned.to_csv(cleaned_path, index=False)
    with open(report_path, "w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=4)

    print(
        f"Cleaned {report['original_rows']} -> {report['cleaned_rows']} rows and "
        f"{report['original_columns']} -> {report['cleaned_columns']} columns."
    )
    print(f"Missing values after cleaning: {report['missing_values_after']}")
    for item in report["dropped_columns"]:
        print(f"Dropped {item['column']}: {item['reason']}")
    print(f"Cleaned dataset: {cleaned_path}")
    print(f"Cleaning report: {report_path}")


if __name__ == "__main__":
    main()
