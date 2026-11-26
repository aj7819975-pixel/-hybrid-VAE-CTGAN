"""Read source CSV files with the encodings supported by the upload flow."""

import pandas as pd


def read_csv_safe(file_path):
    encodings = ["utf-8-sig", "cp1252", "latin1"]

    for encoding in encodings:
        try:
            if hasattr(file_path, "seek"):
                file_path.seek(0)
            df = pd.read_csv(file_path, encoding=encoding)
            print(f"CSV loaded using {encoding}")
            return df
        except UnicodeDecodeError:
            continue

    raise ValueError("Unable to decode CSV file")
