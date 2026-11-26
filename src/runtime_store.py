import json
import os


HYBRID_MODEL_NAME = "Hybrid VAE-CTGAN"
RUNTIME_FIELDS = (
    "Execution Time (ms)",
    "Latency (ms)",
    "Memory Usage (MB)",
)


def _read_metrics(path):
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r") as file:
            payload = json.load(file)
        return payload if isinstance(payload, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _valid_hybrid_metrics(metrics):
    if not isinstance(metrics, dict):
        return False
    try:
        execution = float(metrics["Execution Time (ms)"])
        latency = float(metrics["Latency (ms)"])
        memory = float(metrics["Memory Usage (MB)"])
        sample_count = int(metrics["Sample Count"])
    except (KeyError, TypeError, ValueError):
        return False
    return (
        execution > 0
        and latency >= 0
        and memory >= 0
        and sample_count > 0
        and metrics.get("Benchmark Scope") == "fit_generate_write"
    )


def load_latest_hybrid_metrics(config):
    """Return the newest valid Hybrid runtime entry across admin and user scopes."""
    paths = config.get("paths", {}) if isinstance(config, dict) else {}
    result_folders = [
        paths.get("results_dir", "results"),
        paths.get("user_results_dir", "results/user"),
    ]

    candidates = []
    for folder in result_folders:
        runtime_path = os.path.join(folder, "runtime_metrics.json")
        metrics = _read_metrics(runtime_path).get(HYBRID_MODEL_NAME)
        if _valid_hybrid_metrics(metrics):
            candidates.append((os.path.getmtime(runtime_path), dict(metrics)))

    if not candidates:
        return None
    return max(candidates, key=lambda candidate: candidate[0])[1]


def merge_latest_hybrid_metrics(metrics, config):
    """Preserve the latest valid Hybrid telemetry while baseline metrics refresh."""
    merged = dict(metrics) if isinstance(metrics, dict) else {}
    current_hybrid = merged.pop(HYBRID_MODEL_NAME, None)
    latest_hybrid = load_latest_hybrid_metrics(config)
    if latest_hybrid is not None:
        merged[HYBRID_MODEL_NAME] = latest_hybrid
    elif _valid_hybrid_metrics(current_hybrid):
        merged[HYBRID_MODEL_NAME] = current_hybrid
    return merged
