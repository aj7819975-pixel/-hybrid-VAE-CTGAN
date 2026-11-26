"""Append full row-by-row Pearson computations to the survey report."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REAL_PATH = Path(r"C:\Users\ardel\Downloads\Survey_with_target_class2.csv")
SYNTHETIC_PATH = (
    PROJECT_ROOT
    / "data"
    / "job_store"
    / "jobs"
    / "b6057c674f3a45048aa94d8430c455c6"
    / "synthetic"
    / "synthetic_dataset.csv"
)
REPORT_PATH = (
    PROJECT_ROOT
    / "results"
    / "matrix"
    / "Survey_with_target_class2_complete_computation.md"
)
MARKER = "## Full Row-by-Row Pearson Correlation Computation"


def _number(value: float) -> str:
    return f"{value:.6f}"


def _pair_table(frame: pd.DataFrame, x_name: str, y_name: str) -> tuple[list[str], dict[str, float]]:
    x = pd.to_numeric(frame[x_name], errors="raise").astype(float)
    y = pd.to_numeric(frame[y_name], errors="raise").astype(float)
    mean_x = float(x.mean())
    mean_y = float(y.mean())
    dx = x - mean_x
    dy = y - mean_y
    products = dx * dy
    dx_squared = dx**2
    dy_squared = dy**2

    lines = [
        "| Row | X | Y | X - mean X | Y - mean Y | Product | X deviation squared | Y deviation squared |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row_number, values in enumerate(
        zip(x, y, dx, dy, products, dx_squared, dy_squared), start=1
    ):
        lines.append(
            "| "
            + " | ".join([str(row_number), *(_number(float(value)) for value in values)])
            + " |"
        )

    sum_products = float(products.sum())
    sum_x_squared = float(dx_squared.sum())
    sum_y_squared = float(dy_squared.sum())
    denominator = math.sqrt(sum_x_squared * sum_y_squared)
    correlation = sum_products / denominator if denominator else 0.0
    return lines, {
        "mean_x": mean_x,
        "mean_y": mean_y,
        "sum_products": sum_products,
        "sum_x_squared": sum_x_squared,
        "sum_y_squared": sum_y_squared,
        "denominator": denominator,
        "correlation": correlation,
    }


def _dataset_section(
    label: str,
    frame: pd.DataFrame,
    x_name: str,
    y_name: str,
) -> tuple[list[str], float]:
    table, totals = _pair_table(frame, x_name, y_name)
    lines = [
        f"### {label} data: {x_name} and {y_name}",
        "",
        f"Rows used: `{len(frame)}`",
        "",
        "```text",
        f"mean X = {_number(totals['mean_x'])}",
        f"mean Y = {_number(totals['mean_y'])}",
        "```",
        "",
        *table,
        "",
        "Totals from all rows:",
        "",
        "```text",
        f"sum products = {_number(totals['sum_products'])}",
        f"sum X deviation squared = {_number(totals['sum_x_squared'])}",
        f"sum Y deviation squared = {_number(totals['sum_y_squared'])}",
        "",
        f"denominator = sqrt({_number(totals['sum_x_squared'])} x {_number(totals['sum_y_squared'])})",
        f"            = {_number(totals['denominator'])}",
        "",
        f"Pearson r = {_number(totals['sum_products'])} / {_number(totals['denominator'])}",
        f"          = {_number(totals['correlation'])}",
        "```",
        "",
    ]
    return lines, totals["correlation"]


def main() -> None:
    real = pd.read_csv(REAL_PATH)
    synthetic = pd.read_csv(SYNTHETIC_PATH)
    real.columns = real.columns.str.strip()
    synthetic.columns = synthetic.columns.str.strip()

    columns = [
        "Year Level",
        "How often do you log in to your Learning Management System (LMS) in a week?",
        "What is your current General Weighted Average (GWA)",
    ]
    short_names = {
        columns[0]: "Year Level",
        columns[1]: "LMS frequency",
        columns[2]: "GWA",
    }

    output = [
        MARKER,
        "",
        "This section shows every row used to obtain the Pearson totals. X and Y are the original values. The deviation columns show the value minus its dataset mean.",
        "",
    ]
    pair_gaps: list[float] = []
    for left_index, x_name in enumerate(columns):
        for y_name in columns[left_index + 1 :]:
            pair_title = f"{short_names[x_name]} and {short_names[y_name]}"
            output.extend([f"## Pair: {pair_title}", ""])
            real_lines, real_r = _dataset_section("Real", real, x_name, y_name)
            synthetic_lines, synthetic_r = _dataset_section(
                "Synthetic", synthetic, x_name, y_name
            )
            output.extend(real_lines)
            output.extend(synthetic_lines)
            gap = abs(real_r - synthetic_r)
            similarity = 100.0 * (1.0 - gap / 2.0)
            pair_gaps.append(gap)
            output.extend(
                [
                    f"### Similarity for {pair_title}",
                    "",
                    "```text",
                    f"gap = abs({_number(real_r)} - {_number(synthetic_r)})",
                    f"    = {_number(gap)}",
                    "",
                    f"similarity = 100 x (1 - {_number(gap)} / 2)",
                    f"           = {similarity:.6f}%",
                    "```",
                    "",
                ]
            )

    average_gap = sum(pair_gaps) / len(pair_gaps)
    overall_similarity = 100.0 * (1.0 - average_gap / 2.0)
    output.extend(
        [
            "## Final Correlation Similarity",
            "",
            "```text",
            "average gap = (" + " + ".join(_number(gap) for gap in pair_gaps) + ") / 3",
            f"            = {_number(average_gap)}",
            "",
            f"Correlation Similarity = 100 x (1 - {_number(average_gap)} / 2)",
            f"                       = {overall_similarity:.6f}%",
            "```",
            "",
        ]
    )

    existing = REPORT_PATH.read_text(encoding="utf-8")
    if MARKER in existing:
        existing = existing.split(MARKER, maxsplit=1)[0].rstrip()
    REPORT_PATH.write_text(existing + "\n\n" + "\n".join(output), encoding="utf-8")
    print(REPORT_PATH)


if __name__ == "__main__":
    main()
