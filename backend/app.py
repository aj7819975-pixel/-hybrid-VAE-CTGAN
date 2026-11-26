import copy
import hashlib
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

# Keep CUDA initialization lazy and let hybrid_device: auto select an available
# GPU. Only an explicit opt-out should hide CUDA from the server process.
os.environ.setdefault("CUDA_MODULE_LOADING", "LAZY")
# Check the CUDA runtime used for training, rather than NVML discovery alone.
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "0")
if os.environ.get("HYBRID_ENABLE_CUDA", "auto").strip().lower() in {"0", "false", "no", "off"}:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Always use this project's virtual environment when the dashboard is launched
# with a different Python installation (for example, `python backend/app.py`).
_PROJECT_PYTHON = PROJECT_ROOT / ".venv" / (
    "Scripts/python.exe" if os.name == "nt" else "bin/python"
)
if (
    __name__ == "__main__"
    and _PROJECT_PYTHON.exists()
    and Path(sys.executable).resolve() != _PROJECT_PYTHON.resolve()
):
    try:
        raise SystemExit(
            subprocess.call(
                [str(_PROJECT_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]]
            )
        )
    except KeyboardInterrupt:
        raise SystemExit(130)

import pandas as pd
import numpy as np
import yaml
import json
import logging
from typing import cast
from flask import Flask, abort, jsonify, redirect, request, send_file, send_from_directory, session
from werkzeug.utils import secure_filename
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm

# Core Model & Evaluator Imports
from src.evaluator import (
    categorical_fidelity_details,
    excluded_prediction_target_proxies,
    evaluate_tstr,
    use_full_data_fidelity_metrics,
)
from src.tstr_confusion_matrix import compute_tstr_confusion_matrix
from src.data_preprocessor import MISSING_TEXT_VALUES, clean_dataset, infer_numeric_text_columns
from src.csv_reader import read_csv_safe
from src.hybrid_engine import HybridNeuralEngine
from src.job_store import JobStore, QueueLimitError
from src.pretrained_store import PretrainedStore
from src.pretrained_dataset_metadata import load_pretrained_dataset_metadata
from src.cross_dataset_fusion import (
    column_fidelity_metrics,
    match_synthetic_rows,
    plan_composition,
    sample_independent_rows,
    target_semantic,
    validate_composition_sources,
)
from src.dataset_topics import dataset_topic
from src.resource_monitor import PeakMemoryMonitor
from src.reproducibility import get_config_seed, set_global_seed

# Objective 3 Integration: Direct script imports
from backend import evaluate_baselines, train_baselines
from backend.pretrained_config import load_project_config

# Load global snapshot configuration
config = load_project_config(PROJECT_ROOT)
pretrained_store = PretrainedStore(PROJECT_ROOT / "pretrained_store.sqlite3")
pretrained_dataset_metadata = load_pretrained_dataset_metadata(
    PROJECT_ROOT / "frontend" / "shared" / "pretrained_dataset_metadata.json"
)

STATIC_FOLDER = str(PROJECT_ROOT / 'frontend')
ADMIN_FRONTEND_FOLDER = os.path.join(STATIC_FOLDER, 'admin')
USER_FRONTEND_FOLDER = os.path.join(STATIC_FOLDER, 'user')
app = Flask(__name__, static_folder=None)
# Keep saved artifacts, but start each backend process with an empty display.
app.config['RESULTS_STARTED_AT'] = time.time()
app.config['SERVER_INSTANCE_ID'] = secrets.token_hex(16)
from backend.results_app import viewer as study_results_viewer
app.register_blueprint(study_results_viewer)
app.config['UPLOAD_FOLDER'] = config['paths']['raw_data']
app.config['USER_UPLOAD_FOLDER'] = config['paths'].get('user_raw_data', 'data/user_raw')
app.config['SYNTHETIC_FOLDER'] = config['paths']['synthetic_data']
app.config['USER_SYNTHETIC_FOLDER'] = config['paths'].get('user_synthetic_data', 'data/user_synthetic')
app.config['RESULTS_FOLDER'] = config['paths']['results_dir']
app.config['USER_RESULTS_FOLDER'] = config['paths'].get('user_results_dir', 'results/user')
app.config['USER_MODELS_FOLDER'] = config['paths'].get('user_models_dir', 'models/user')
app.config['MAX_CONTENT_LENGTH'] = 128 * 1024 * 1024

job_config = config.get("job_queue", {})
job_storage_root = os.environ.get(
    "JOB_STORAGE_ROOT",
    job_config.get("storage_root", "data/job_store"),
)
if not os.path.isabs(job_storage_root):
    job_storage_root = str((PROJECT_ROOT / job_storage_root).resolve())
job_store = JobStore(
    job_storage_root,
    lease_seconds=int(job_config.get("worker_lease_seconds", 120)),
)


def load_or_create_session_secret() -> str:
    configured_secret = os.environ.get("FLASK_SECRET_KEY")
    if configured_secret:
        return configured_secret

    secret_path = Path(job_storage_root) / ".session_secret"
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        # Another server process may be completing the exclusive create.
        for _ in range(20):
            value = secret_path.read_text(encoding="utf-8").strip()
            if value:
                return value
            time.sleep(0.05)
        raise RuntimeError("The session secret could not be loaded")
    else:
        value = secrets.token_hex(32)
        with os.fdopen(descriptor, "w", encoding="utf-8") as secret_file:
            secret_file.write(value)
        return value


app.config.update(
    SECRET_KEY=load_or_create_session_secret(),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("SESSION_COOKIE_SECURE", "false").lower()
    in {"1", "true", "yes"},
    SESSION_COOKIE_NAME="hybrid_generation_session",
)

PUBLIC_DEPLOYMENT = os.environ.get("PUBLIC_DEPLOYMENT", "false").lower() in {
    "1",
    "true",
    "yes",
}


def admin_credentials_are_valid():
    username = os.environ.get("CS_USERNAME") or os.environ.get("ADMIN_USERNAME")
    password = os.environ.get("CS_PASSWORD") or os.environ.get("ADMIN_PASSWORD")
    authorization = request.authorization
    return bool(
        username
        and password
        and authorization
        and secrets.compare_digest(authorization.username or "", username)
        and secrets.compare_digest(authorization.password or "", password)
    )


@app.before_request
def protect_admin_surface_in_public_deployment():
    if not PUBLIC_DEPLOYMENT:
        return None
    path = request.path
    is_admin_surface = (
        path == "/index.html"
        or path == "/study-results"
        or path.startswith("/study-results/")
        or path == "/download-synthetic"
        or path == "/hybrid-vae-ctgan"
        or path.startswith("/hybrid-vae-ctgan/")
        or path == "/cs"
        or path.startswith("/cs/")
        or path == "/admin"
        or path.startswith("/admin/")
        or (
            path.startswith("/api/")
            and not path.startswith("/api/user/")
            and path not in {"/api/health", "/api/server-info"}
        )
    )
    if not is_admin_surface or admin_credentials_are_valid():
        return None
    response = jsonify({"error": "CS authentication is required."})
    response.status_code = 401
    response.headers["WWW-Authenticate"] = 'Basic realm="Hybrid VAE-CTGAN CS"'
    return response

# Ensure deployment structural directories exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['USER_UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['SYNTHETIC_FOLDER'], exist_ok=True)
os.makedirs(app.config['USER_SYNTHETIC_FOLDER'], exist_ok=True)
os.makedirs(app.config['RESULTS_FOLDER'], exist_ok=True)
os.makedirs(app.config['USER_RESULTS_FOLDER'], exist_ok=True)
os.makedirs(app.config['USER_MODELS_FOLDER'], exist_ok=True)

# Shared Pipeline State Variable across threads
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

def create_pipeline_steps():
    return [
        {
            "name": name,
            "status": "Waiting",
            "message": "Waiting to start.",
            "started_at": None,
            "ended_at": None,
            "duration_ms": 0,
            "progress_fraction": 0,
            "logs": [],
        }
        for name in PIPELINE_STEP_NAMES
    ]

def create_model_activity():
    """Return the lightweight, live status shown in the model activity view."""
    return {
        "vae": {
            "status": "Waiting",
            "current_epoch": 0,
            "total_epochs": 0,
            "current_loss": None,
            "best_loss": None,
            "device": None,
            "message": "The VAE will encode numerical and categorical features into one latent space.",
        },
        "ctgan": {
            "status": "Waiting",
            "current_epoch": 0,
            "total_epochs": 0,
            "generator_loss": None,
            "discriminator_loss": None,
            "device": None,
            "message": "CTGAN begins after the VAE produces its latent representation.",
        },
    }

def create_pipeline_state(status="Waiting for dataset..."):
    return {
        "progress": 0,
        "status": status,
        "operation": None,
        "results_ready": False,
        "steps": create_pipeline_steps(),
        "logs": [],
        "reports": {},
        "dataset_validation": {},
        "model_activity": create_model_activity(),
    }


pipeline_state = create_pipeline_state()
pipeline_lock = threading.RLock() # Thread lock safety mechanism
is_training = False # Training execution protection state flag
_pipeline_context = threading.local()


def active_pipeline_state():
    return getattr(_pipeline_context, "state", pipeline_state)


@contextmanager
def pipeline_state_scope(state, persist_callback=None):
    previous_state = getattr(_pipeline_context, "state", None)
    previous_persist = getattr(_pipeline_context, "persist_callback", None)
    _pipeline_context.state = state
    _pipeline_context.persist_callback = persist_callback
    try:
        yield
    finally:
        if previous_state is None:
            _pipeline_context.__dict__.pop("state", None)
        else:
            _pipeline_context.state = previous_state
        if previous_persist is None:
            _pipeline_context.__dict__.pop("persist_callback", None)
        else:
            _pipeline_context.persist_callback = previous_persist


def persist_active_pipeline_state():
    persist_callback = getattr(_pipeline_context, "persist_callback", None)
    if persist_callback is None:
        return
    with pipeline_lock:
        snapshot = make_json_safe(copy.deepcopy(active_pipeline_state()))
        # Keep snapshots ordered when model progress arrives from another thread.
        persist_callback(snapshot)

def reset_pipeline_state(status="Waiting for dataset..."):
    with pipeline_lock:
        state = active_pipeline_state()
        state.clear()
        state.update(create_pipeline_state(status))
    persist_active_pipeline_state()

def _step_by_name(name, state=None):
    state = state or active_pipeline_state()
    for step in state.get("steps", []):
        if step["name"] == name:
            return step
    return None

def calculate_pipeline_progress(steps):
    total_weight = sum(PIPELINE_STEP_WEIGHTS.values()) or 1
    progress_score = 0.0
    for step in steps:
        weight = PIPELINE_STEP_WEIGHTS.get(step.get("name"), 1)
        status = step.get("status")
        if status == "Completed":
            fraction = 1.0
        elif status == "Running":
            fraction = float(step.get("progress_fraction") or 0.05)
        else:
            fraction = 0.0
        progress_score += weight * max(0.0, min(1.0, fraction))
    return int(round((progress_score / total_weight) * 100))

def refresh_pipeline_progress_locked(state=None):
    state = state or active_pipeline_state()
    state["progress"] = calculate_pipeline_progress(state.get("steps", []))

def pipeline_state_snapshot(state=None):
    now_ms = int(time.time() * 1000)
    with pipeline_lock:
        snapshot = copy.deepcopy(state or active_pipeline_state())
        for step in snapshot.get("steps", []):
            if step.get("status") == "Running" and step.get("started_at"):
                step["duration_ms"] = max(1, now_ms - step["started_at"])
        if snapshot.get("operation") != "baseline":
            snapshot["progress"] = calculate_pipeline_progress(snapshot.get("steps", []))
        return snapshot

def add_pipeline_log(message, step_name=None, level="info"):
    entry = {
        "time": time.strftime("%H:%M:%S"),
        "level": level,
        "message": message,
        "step": step_name,
    }
    with pipeline_lock:
        state = active_pipeline_state()
        state.setdefault("logs", []).append(entry)
        state["logs"] = state["logs"][-250:]
        if step_name:
            step = _step_by_name(step_name, state)
            if step is not None:
                step.setdefault("logs", []).append(entry)
                step["logs"] = step["logs"][-50:]
    persist_active_pipeline_state()

def update_model_activity(model_name, **values):
    """Update the VAE or CTGAN card without exposing implementation internals."""
    with pipeline_lock:
        state = active_pipeline_state()
        activity = state.setdefault("model_activity", create_model_activity())
        model_state = activity.setdefault(model_name, {})
        model_state.update(make_json_safe(values))
    persist_active_pipeline_state()

def set_pipeline_step(name, status, message=None, progress_fraction=None):
    now_ms = int(time.time() * 1000)
    with pipeline_lock:
        state = active_pipeline_state()
        step = _step_by_name(name, state)
        if step is None:
            return
        step["status"] = status
        if message:
            step["message"] = message
        if status == "Running":
            if step.get("started_at") is None:
                step["started_at"] = now_ms
            if progress_fraction is not None:
                step["progress_fraction"] = max(0.0, min(0.99, float(progress_fraction)))
            elif not step.get("progress_fraction"):
                step["progress_fraction"] = 0.05
        if status in ("Completed", "Failed"):
            if step.get("started_at") is None:
                step["started_at"] = now_ms
            step["ended_at"] = now_ms
            step["duration_ms"] = max(1, now_ms - step["started_at"])
            step["progress_fraction"] = 1.0 if status == "Completed" else step.get("progress_fraction", 0)
        refresh_pipeline_progress_locked(state)
    persist_active_pipeline_state()
    if message:
        add_pipeline_log(message, step_name=name, level="error" if status == "Failed" else "info")


def set_pipeline_status(status, progress=None):
    with pipeline_lock:
        state = active_pipeline_state()
        state["status"] = status
        if progress is not None:
            state["progress"] = int(progress)
    persist_active_pipeline_state()

def make_json_safe(value):
    if isinstance(value, dict):
        return {str(key): make_json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [make_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if not isinstance(value, (str, bytes, list, tuple, dict)):
        try:
            if pd.isna(value):
                return None
        except Exception:
            pass
    return value

def set_pipeline_report(report_id, title, description, interpretation="", details=None, guide=None, objective="General Reports"):
    with pipeline_lock:
        state = active_pipeline_state()
        state.setdefault("reports", {})[report_id] = {
            "title": title,
            "objective": objective,
            "description": description,
            "interpretation": interpretation,
            "details": make_json_safe(details or {}),
            "guide": make_json_safe(guide or []),
        }
    persist_active_pipeline_state()

def metric_interpretation(metric_name, value):
    if value is None:
        return "No score was available for this metric."
    if value >= 90:
        level = "Excellent"
    elif value >= 80:
        level = "Very good"
    elif value >= 70:
        level = "Good"
    elif value >= 60:
        level = "Acceptable but needs improvement"
    else:
        level = "Poor performance"
    return f"{metric_name}: {value}%. Interpretation: {level}."

VALID_COLUMN_ROLES = {"auto", "numerical", "categorical", "ordinal", "ignore"}


def maximum_synthetic_rows(source_rows):
    """Number of rows to generate in one batch for a source dataset."""
    return max(1, int(source_rows) * 5)


def parse_requested_sample_count(value, *, required=False):
    """Validate the user's total output size without imposing a batch ceiling."""
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError("Enter a positive whole number of synthetic rows.")
    try:
        count = int(value)
    except (TypeError, ValueError):
        raise ValueError("Enter a positive whole number of synthetic rows.") from None
    if str(value).strip() != str(count) or count < 1:
        raise ValueError("Enter a positive whole number of synthetic rows.")
    return count


def generate_synthetic_in_batches(engine, total_rows, batch_size, on_batch=None):
    """Sample exactly the requested total using repeatable, distinct batches."""
    total_rows = parse_requested_sample_count(total_rows, required=True)
    batch_size = max(1, int(batch_size))
    chunks = []
    generated = 0
    batch_index = 0
    base_seed = int(get_config_seed(engine.config) or 42)
    while generated < total_rows:
        count = min(batch_size, total_rows - generated)
        # A different seed prevents each call from replaying the same CTGAN
        # and calibration random sequence. The same request remains reproducible.
        chunk = engine.generate(num_samples=count, seed=base_seed + batch_index)
        if len(chunk) != count:
            raise ValueError(f"The generator returned {len(chunk)} rows instead of {count}.")
        chunks.append(chunk)
        generated += count
        batch_index += 1
        if on_batch is not None:
            on_batch(generated, total_rows, batch_index)
    return pd.concat(chunks, ignore_index=True)


def resolve_tstr_feature_columns(selected_features, available_columns):
    """Match UI-selected headers after the cleaner normalizes whitespace."""
    available = [str(column) for column in available_columns]
    normalized = {" ".join(column.split()): column for column in available}
    resolved = []
    if selected_features is None:
        selected_features = []
    for feature in list(selected_features):
        candidate = str(feature)
        actual = candidate if candidate in available else normalized.get(" ".join(candidate.split()))
        if actual and actual not in resolved:
            resolved.append(actual)
    return resolved


def validate_column_roles(df, column_roles=None):
    if not column_roles:
        return {}
    if not isinstance(column_roles, dict):
        raise ValueError("Field types must be provided as a column-to-type mapping.")
    unknown_columns = sorted(set(column_roles) - {str(column) for column in df.columns})
    if unknown_columns:
        raise ValueError(f"Unknown fields in the type configuration: {', '.join(unknown_columns)}")
    normalized = {
        str(column): str(column_roles.get(str(column), "auto")).strip().lower()
        for column in df.columns
    }
    invalid_roles = sorted({role for role in normalized.values() if role not in VALID_COLUMN_ROLES})
    if invalid_roles:
        raise ValueError(f"Unsupported field types: {', '.join(invalid_roles)}")
    if all(role == "ignore" for role in normalized.values()):
        raise ValueError("At least one field must be included for training.")
    return normalized


def apply_column_roles(df, column_roles=None):
    roles = validate_column_roles(df, column_roles)
    if not roles:
        return df.copy(), roles

    prepared = df.copy()
    ignored = [column for column, role in roles.items() if role == "ignore"]
    prepared.drop(columns=ignored, inplace=True)
    for column, role in roles.items():
        if role == "ignore":
            continue
        if role == "numerical":
            text = prepared[column].astype("string").str.strip()
            missing_like = text.str.lower().isin(MISSING_TEXT_VALUES) | text.isna()
            converted = pd.to_numeric(text.str.replace(",", "", regex=False), errors="coerce")
            invalid_count = int((~missing_like & converted.isna()).sum())
            if invalid_count:
                raise ValueError(
                    f"Field {column!r} was marked numerical but contains "
                    f"{invalid_count} non-numeric value(s)."
                )
            prepared[column] = converted.astype(float)
        elif role in {"categorical", "ordinal"}:
            prepared[column] = prepared[column].map(
                lambda value: np.nan if pd.isna(value) else str(value).strip()
            )
    return prepared, roles


def config_with_column_roles(current_config, column_roles, target_column=None):
    configured = copy.deepcopy(current_config)
    configured.setdefault("cleaning", {})["column_roles"] = column_roles or {}
    if target_column:
        configured.setdefault("model", {})["target_column"] = target_column
    return configured


def build_dataset_validation(df, column_roles=None):
    df, roles = apply_column_roles(df, column_roles)
    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    inferred_numerical_cols = infer_numeric_text_columns(
        df,
        config.get("cleaning", {}).get("numeric_inference_threshold", 0.9),
    )
    forced_non_numeric = {
        column for column, role in roles.items() if role in {"categorical", "ordinal"}
    }
    inferred_numerical_cols = [
        column for column in inferred_numerical_cols if column not in forced_non_numeric
    ]
    numerical_cols.extend(inferred_numerical_cols)
    categorical_cols = [
        col
        for col in df.select_dtypes(exclude=[np.number]).columns.tolist()
        if col not in inferred_numerical_cols
    ]
    ordinal_cols = [column for column, role in roles.items() if role == "ordinal" and column in df]
    categorical_cols = [column for column in categorical_cols if column not in ordinal_cols]
    high_cardinality_cols = [
        col for col in categorical_cols
        if df[col].nunique(dropna=True) > max(20, int(len(df) * 0.5))
    ]
    invalid_type_cols = [
        col for col in df.columns
        if df[col].isna().all()
    ]
    status = "The dataset is valid for training."
    if missing_values:
        status = "The dataset is valid for training, but missing values were detected and handled during preprocessing."
    if duplicate_rows:
        status += " Duplicate rows were detected and reported."

    return {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "numerical_features": len(numerical_cols),
        "categorical_features": len(categorical_cols),
        "ordinal_features": len(ordinal_cols),
        "field_roles": roles,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "invalid_data_types": invalid_type_cols,
        "high_cardinality_columns": high_cardinality_cols,
        "status": status,
    }

def handle_training_event(event):
    stage = event.get("stage")
    if stage == "training_profile":
        report = event["report"]
        if report.get("enabled"):
            settings = report["settings"]
            set_pipeline_report(
                "adaptive-training", "Adaptive Training Settings",
                "Chooses model capacity and batch settings from training data and hardware before fitting.",
                f"{report['tier'].capitalize()} dataset profile: {report['training_rows']:,} training rows, "
                f"{report['encoded_dimensions']} encoded features, batch size {settings['hybrid_batch_size']}.",
                report,
                objective="Objective 1: Hybrid VAE-CTGAN Implementation",
            )
    elif stage == "vae_epoch":
        if event.get("early_stopping_enabled", True):
            stopping_text = (
                f"Early Stop Wait: {event['early_stopping_wait']}/{event['patience']}"
            )
        else:
            stopping_text = "Early Stop: Disabled"
        message = (
            f"Epoch {event['epoch']}/{event['total_epochs']} | "
            f"VAE Loss: {event['vae_loss']:.4f} | "
            f"LR: {event['learning_rate']:.6f} | "
            f"{stopping_text} | Device: {event.get('device', 'CPU')}"
        )
        update_model_activity(
            "vae",
            status="Training",
            current_epoch=event["epoch"],
            total_epochs=event["total_epochs"],
            current_loss=event["vae_loss"],
            device=event.get("device", "CPU"),
            message="Encoding numerical and categorical features into one compact latent space.",
        )
        set_pipeline_step(
            "VAE Training",
            "Running",
            message,
            progress_fraction=event["epoch"] / max(1, event["total_epochs"]),
        )
    elif stage == "vae_early_stop":
        update_model_activity(
            "vae",
            status="Complete",
            current_epoch=event["epoch"],
            total_epochs=event["total_epochs"],
            message="Training stopped early after the VAE reached its configured convergence limit.",
        )
        set_pipeline_step(
            "VAE Training",
            "Completed",
            f"VAE converged and stopped at epoch {event['epoch']}/{event['total_epochs']} after the configured minimum training period.",
        )
    elif stage == "vae_complete":
        completion = (
            "VAE converged early"
            if event.get("stopped_early")
            else "VAE completed every configured epoch"
        )
        update_model_activity(
            "vae",
            status="Complete",
            current_epoch=event["epochs_completed"],
            best_loss=event["best_loss"],
            device=event.get("device", "CPU"),
            message=(
                f"Latent representation learned. Best reconstruction loss: {event['best_loss']:.4f} "
                f"at epoch {event.get('best_epoch', event['epochs_completed'])}."
            ),
        )
        set_pipeline_step(
            "VAE Training",
            "Completed",
            f"{completion}: {event['epochs_completed']} epochs. Best loss {event['best_loss']:.4f} at epoch {event.get('best_epoch', event['epochs_completed'])}.",
        )
        set_pipeline_report(
            "vae-training",
            "VAE Training Report",
            "Summarizes VAE reconstruction training and the best loss reached.",
            f"Best VAE loss: {event['best_loss']:.4f}.",
            event,
            objective="Objective 1: Hybrid VAE-CTGAN Implementation",
        )
    elif stage == "ctgan_start":
        update_model_activity(
            "ctgan",
            status="Training",
            current_epoch=0,
            total_epochs=event["epochs"],
            generator_loss=None,
            discriminator_loss=None,
            device=event.get("device", "CPU"),
            message="Learning the distribution of latent values that represent all feature types.",
        )
        set_pipeline_step(
            "CTGAN Training",
            "Running",
            f"CTGAN training started on {event.get('device', 'CPU')} for "
            f"{event['epochs']} epochs with batch size {event['batch_size']}.",
            progress_fraction=0.01,
        )
    elif stage == "ctgan_progress":
        elapsed = float(event.get("elapsed_seconds", 0))
        if event.get("epoch") is not None:
            gen_loss = float(event.get("generator_loss", 0))
            disc_loss = float(event.get("discriminator_loss", 0))
            percent = int(event.get("percent", 0))
            epoch = int(event.get("epoch", 0))
            total_epochs = int(event.get("total_epochs") or event.get("epochs") or 0)
            time_info = event.get("time_info") or f"elapsed {elapsed:.1f}s"
            message = (
                f"Gen. ({gen_loss:+06.2f}) | Discrim. ({disc_loss:+06.2f}): "
                f"{percent}% | {epoch}/{total_epochs} [{time_info}]"
            )
            ctgan_fraction = epoch / max(1, total_epochs)
            update_model_activity(
                "ctgan",
                status="Training",
                current_epoch=epoch,
                total_epochs=total_epochs,
                generator_loss=gen_loss,
                discriminator_loss=disc_loss,
                message="Generator proposes synthetic records while the discriminator learns to distinguish them.",
            )
        else:
            message = (
                f"CTGAN running for {event.get('epochs', 0)} epochs | "
                f"Elapsed: {elapsed:.1f}s | Generator Loss: updating | Discriminator Loss: updating."
            )
            ctgan_fraction = None
            update_model_activity(
                "ctgan",
                status="Training",
                total_epochs=event.get("epochs", 0),
                message="Preparing adversarial updates for the complete mixed-feature latent space.",
            )
        set_pipeline_step(
            "CTGAN Training",
            "Running",
            message,
            progress_fraction=ctgan_fraction,
        )
    elif stage == "ctgan_loss_summary":
        losses = event.get("losses") or {}
        if losses:
            loss_text = " | ".join(f"{key}: {value}" for key, value in losses.items())
        else:
            loss_text = "Loss summary was not provided by the CTGAN library."
        update_model_activity(
            "ctgan",
            message="CTGAN loss summary captured. Final sampling will preserve the learned mixed-feature latent structure.",
        )
        set_pipeline_step(
            "CTGAN Training",
            "Running",
            f"CTGAN loss summary | {loss_text}",
        )
    elif stage == "decoder_conditioning_validation":
        set_pipeline_step(
            "Hybrid VAE-CTGAN Integration", "Running",
            f"Checking {event['candidate']} on training fold {event['fold']}/{event['total_folds']} "
            f"({event['phase']}).",
        )
    elif stage == "decoder_conditioning_complete":
        report = event["report"]
        set_pipeline_report(
            "decoder-conditioning-validation", "VAE Decoder Validation",
            "Compares decoder modes on excluded training folds before fitting the final generator.",
            f"Selected decoder: {report['selected']}.", report,
            objective="Objective 1: Hybrid VAE-CTGAN Implementation",
        )
    elif stage == "calibration_validation":
        set_pipeline_step(
            "Hybrid VAE-CTGAN Integration", "Running",
            f"Checking generation settings on validation data: {event['completed']}/{event['total']}.",
            progress_fraction=event["completed"] / max(1, event["total"]),
        )
    elif stage == "development_refit_start":
        set_pipeline_step(
            "Hybrid VAE-CTGAN Integration", "Running",
            f"Final fit on {event['report']['training_rows_after']} development rows "
            "with selected settings; test rows remain excluded.",
        )
    elif stage == "development_refit_complete":
        set_pipeline_report(
            "development-refit", "Final Development Fit",
            "Uses training and validation rows after selecting settings, keeping the test set separate.",
            f"Final generator fitted on {event['report']['training_rows_after']} rows.",
            event["report"], objective="Objective 1: Hybrid VAE-CTGAN Implementation",
        )
    elif stage == "small_data_validation":
        set_pipeline_step(
            "Hybrid VAE-CTGAN Integration", "Running",
            f"Checking small-data generation on training folds: {event['fold']}/{event['total_folds']} "
            f"({event['phase']}).",
            progress_fraction=(event["fold"] - (event["phase"] != "complete")) / event["total_folds"],
        )
    elif stage == "calibration_complete":
        report = event["report"]
        summary = f"Selected generation settings: {report['selected']}."
        if report.get("status") == "skipped":
            summary += f" Tuning skipped: {report.get('reason', 'Insufficient validation support')}"
        validation_reference = report.get("validation_reference", {})
        if validation_reference:
            summary += (
                f" Real-trained validation accuracy: {validation_reference['real_trained']['accuracy_pct']:.2f}%;"
                f" majority-class reference: {validation_reference['majority_class']['accuracy_pct']:.2f}%."
            )
        references = report.get("reference_models", {})
        if references.get("real_trained"):
            selected = next(candidate for candidate in report["candidates"]
                            if candidate["name"] == report["selected"])
            summary += (f" Training-fold TSTR accuracy: {selected['mean_accuracy_pct']:.2f}%; "
                        f"real-trained accuracy: {references['real_trained']['accuracy_pct']:.2f}%; "
                        f"majority-class accuracy: {references['majority_class']['accuracy_pct']:.2f}%.")
        set_pipeline_report(
            "calibration-validation", "Generation Calibration Validation",
            "Compares generation settings on held-out validation or training folds before private test evaluation.",
            summary, report,
            objective="Objective 1: Hybrid VAE-CTGAN Implementation",
        )
    elif stage == "ctgan_complete":
        update_model_activity(
            "ctgan",
            status="Complete",
            current_epoch=event["epochs_completed"],
            message="Latent distribution learned. CTGAN is ready to sample records for mixed-feature decoding.",
        )
        set_pipeline_step(
            "CTGAN Training",
            "Completed",
            f"CTGAN training completed after {event['epochs_completed']} epochs.",
        )
        set_pipeline_report(
            "ctgan-training",
            "CTGAN Training Report",
            "Summarizes adversarial training over the complete mixed-feature latent space.",
            f"CTGAN completed {event['epochs_completed']} epochs.",
            event,
            objective="Objective 1: Hybrid VAE-CTGAN Implementation",
        )

def is_user_api_request():
    return request.path.startswith("/api/user/")


def current_owner_id():
    owner_id = session.get("generation_owner_id")
    if not owner_id:
        owner_id = secrets.token_urlsafe(24)
        session["generation_owner_id"] = owner_id
    return owner_id


def requested_user_job():
    job_id = request.args.get("job_id") or session.get("active_job_id")
    if not job_id:
        abort(404, description="No generation job is selected.")
    job = job_store.get_owned(job_id, current_owner_id())
    if job is None or job['created_at'] < app.config['RESULTS_STARTED_AT']:
        # Return 404 rather than revealing whether another user's job exists.
        abort(404, description="Generation job not found.")
    return job


def is_current_result(path):
    """Only expose artifacts written since this backend process started."""
    try:
        return bool(path) and Path(path).stat().st_mtime >= app.config['RESULTS_STARTED_AT']
    except OSError:
        return False


@app.after_request
def prevent_cached_results(response):
    if request.path.startswith('/api/') or request.path == '/download-synthetic':
        response.headers['Cache-Control'] = 'no-store'
        response.headers['X-Server-Instance'] = app.config['SERVER_INSTANCE_ID']
    return response


@app.before_request
def hide_previous_process_results():
    artifacts = {
        'get_metrics': 'evaluation_report.csv',
        'get_confusion_matrices': 'matrix/confusion_matrices.json',
        'get_runtime_metrics': 'runtime_metrics.json',
        'run_baselines_api': 'evaluation_report.csv',
    }
    frame_endpoints = {'get_distributions', 'get_correlations', 'get_preview',
                       'get_nnd_data', 'get_heatmaps'}
    download_endpoints = {'download_synthetic', 'download_synthetic_data'}
    endpoint = request.endpoint
    if endpoint not in artifacts and endpoint not in frame_endpoints | download_endpoints | {'get_dashboard_data'}:
        return None
    paths = get_scope_paths(is_user_api_request())
    folder = Path(paths.get('results_folder', app.config['RESULTS_FOLDER']))
    if endpoint == 'get_dashboard_data':
        # An old background worker must not restore results after a restart.
        marker = folder / 'background_analysis.json'
        current = (is_current_result(marker) if marker.exists()
                   else is_current_result(folder / 'dashboard_data.json'))
    elif endpoint in frame_endpoints | download_endpoints:
        synthetic = paths.get('synthetic_path') or get_latest_synthetic_path(paths['synthetic_folder'])
        current = is_current_result(synthetic)
        if endpoint in frame_endpoints and not paths.get('private_holdout'):
            current = current and is_current_result(paths.get('real_path'))
    else:
        path = paths.get('report_path') if artifacts[endpoint] == 'evaluation_report.csv' else None
        current = is_current_result(path or folder / artifacts[endpoint])
    if not current:
        return jsonify({'error': 'No results yet. Generate a dataset in this backend session.',
                        'available': False}), 404
    return None


def cleaned_real_dataset_path(results_folder):
    """Return the mandatory cleaned source used by every downstream route."""
    return os.path.join(results_folder, "cleaned_dataset.csv")


def write_csv_with_retry(dataframe, output_path, attempts=8, delay_seconds=0.25):
    """Write a CSV while tolerating brief Windows file-sharing collisions."""
    for attempt in range(attempts):
        try:
            dataframe.to_csv(output_path, index=False)
            return
        except PermissionError as error:
            if attempt == attempts - 1:
                raise PermissionError(
                    f"Cannot update '{output_path}'. Close the file in Excel or another "
                    "program, then run generation again."
                ) from error
            time.sleep(delay_seconds)


def save_tstr_matrix(real_df, synthetic_df, target_column, output_folder, tstr_features=None, training_reference_df=None):
    """Save the latest TSTR class counts and raw matrix to one shared folder."""
    if not target_column:
        return None
    available_features = [
        column for column in real_df.columns
        if column != target_column and column in synthetic_df.columns
    ]
    feature_columns = available_features if tstr_features is None else [
        column for column in tstr_features if column in available_features
    ]
    excluded = excluded_prediction_target_proxies(
        training_reference_df if training_reference_df is not None else real_df,
        target_column,
        feature_columns,
    )
    feature_columns = [column for column in feature_columns if column not in excluded]
    if not feature_columns:
        return None
    confusion = compute_tstr_confusion_matrix(
        real_df,
        synthetic_df,
        target_column=target_column,
        tstr_features=feature_columns,
    )
    matrix_path = Path(output_folder) / "matrix"
    matrix_path.mkdir(parents=True, exist_ok=True)
    counts_frame = pd.DataFrame(
        [
            {
                "Class": class_name,
                "TN": counts["tn"],
                "FP": counts["fp"],
                "FN": counts["fn"],
                "TP": counts["tp"],
            }
            for class_name, counts in confusion["per_class"].items()
        ]
    )
    counts_frame.to_csv(matrix_path / "tstr_confusion_matrix.csv", index=False)
    raw_matrix = pd.DataFrame(
        confusion["matrix"],
        index=[f"Actual: {name}" for name in confusion["class_names"]],
        columns=[f"Predicted: {name}" for name in confusion["class_names"]],
    )
    raw_matrix.to_csv(matrix_path / "confusion_matrix_raw.csv")
    return str(matrix_path)


def evaluation_file_digest(path):
    with open(path, "rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        return digest.hexdigest()


def save_evaluation_confusion_matrices(evaluation, results_folder, synthetic_path, real_path=None):
    """Persist counts from the exact predictions used for the evaluation report."""
    payload = dict(evaluation.attrs.get("confusion_matrices") or {
        "available": False, "reason": "Classification results are unavailable.",
    })
    source_paths = {
        "synthetic_path": synthetic_path,
        "report_path": os.path.join(results_folder, "evaluation_report.csv"),
    }
    if real_path and os.path.exists(real_path):
        source_paths["real_path"] = real_path
    payload["source_digests"] = {
        key: evaluation_file_digest(path) for key, path in source_paths.items()
    }
    matrix_folder = Path(results_folder) / "matrix"
    matrix_folder.mkdir(parents=True, exist_ok=True)
    for source, prefix in (("real", "trtr"), ("synthetic", "tstr")):
        summary = payload.get(source, {})
        if not summary.get("available"):
            continue
        names = summary["class_names"]
        matrix_frame = pd.DataFrame(
            summary["matrix"],
            index=[f"Actual: {name}" for name in names],
            columns=[f"Predicted: {name}" for name in names],
        ).rename_axis("Actual class").reset_index()
        write_csv_with_retry(matrix_frame, matrix_folder / f"{prefix}_confusion_matrix_raw.csv")
    temporary_path = matrix_folder / "confusion_matrices.json.tmp"
    with open(temporary_path, "w", encoding="utf-8") as output:
        json.dump(make_json_safe(payload), output, ensure_ascii=False, allow_nan=False)
    os.replace(temporary_path, matrix_folder / "confusion_matrices.json")


def archive_completed_job(job, paths):
    """Copy every completed run into a readable, dataset-titled archive."""
    dataset_title = Path(job["original_filename"]).stem
    dataset_title = secure_filename(dataset_title) or "dataset"
    archive_root = Path(app.config["USER_RESULTS_FOLDER"])
    archive_path = archive_root / f"{dataset_title}_{job['id'][:8]}"
    archive_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(paths["job_dir"], archive_path)
    with open(archive_path / "run_manifest.json", "w", encoding="utf-8") as manifest_file:
        json.dump(
            {
                "dataset_title": dataset_title,
                "original_filename": job["original_filename"],
                "job_id": job["id"],
                "archive_path": str(archive_path),
                "created_at": job["created_at"],
                "completed_at": time.time(),
            },
            manifest_file,
            indent=4,
        )
    target_column = job.get("validation", {}).get("target_column")
    cleaning_report_path = archive_path / "results" / "cleaning_report.json"
    if not target_column and cleaning_report_path.exists():
        with open(cleaning_report_path, "r", encoding="utf-8") as report_file:
            target_column = json.load(report_file).get("target_column")
    real_path = archive_path / "results" / "cleaned_dataset.csv"
    synthetic_path = get_latest_synthetic_path(str(archive_path / "synthetic"))
    if target_column and real_path.exists() and os.path.exists(synthetic_path):
        save_tstr_matrix(
            pd.read_csv(real_path),
            pd.read_csv(synthetic_path),
            target_column=target_column,
            output_folder=app.config["RESULTS_FOLDER"],
        )
    return str(archive_path)


class EvaluationArtifactSchemaMismatch(ValueError):
    """Raised when dashboard artifacts came from different generation runs."""


def load_matching_evaluation_frames(scope_paths):
    """Load dashboard artifacts only when real and synthetic schemas match exactly."""
    real_df = pd.read_csv(scope_paths["real_path"])
    synthetic_df = pd.read_csv(scope_paths["synthetic_path"])
    if list(real_df.columns) != list(synthetic_df.columns):
        raise EvaluationArtifactSchemaMismatch(
            "The real and synthetic previews belong to different runs. "
            "Generate again to refresh the matched evaluation artifacts."
        )
    return real_df, synthetic_df


FIT_DIAGNOSTIC_METRICS = {
    "Training Similarity (%)",
    "Statistical Fidelity Gap (%)",
    "Training TSTR F1-Score (%)",
    "TSTR F1-Score (%)",
    "TSTR F1 Gap (%)",
    "Training NND",
    "Holdout NND",
    "NND Gap",
}


def add_train_holdout_diagnostics(holdout_evaluation, training_evaluation):
    """Attach train-versus-holdout generalization scores to an evaluation report."""
    holdout_scores = dict(zip(holdout_evaluation["Metric"], holdout_evaluation["Score"]))
    training_scores = dict(zip(training_evaluation["Metric"], training_evaluation["Score"]))
    fidelity_metrics = (
        "Mean Similarity (%)",
        "Population-Variance Similarity (%)",
        "Correlation Similarity (%)",
    )
    training_similarity = float(np.mean([
        training_scores.get(metric, 0) for metric in fidelity_metrics
    ]))
    holdout_similarity = float(np.mean([
        holdout_scores.get(metric, 0) for metric in fidelity_metrics
    ]))
    training_f1 = float(training_scores.get("TSTR F1-Score (%)", 0))
    holdout_f1 = float(holdout_scores.get("TSTR F1-Score (%)", 0))
    training_nnd = float(training_scores.get("NND (Overfit Check)", 0))
    holdout_nnd = float(holdout_scores.get("NND (Overfit Check)", 0))
    diagnostics = pd.DataFrame({
        "Metric": [
            "Training Similarity (%)",
            "Statistical Fidelity Gap (%)",
            "Training TSTR F1-Score (%)",
            "TSTR F1 Gap (%)",
            "Training NND",
            "Holdout NND",
            "NND Gap",
        ],
        "Score": [
            round(training_similarity, 2),
            round(training_similarity - holdout_similarity, 2),
            round(training_f1, 2),
            round(training_f1 - holdout_f1, 2),
            round(training_nnd, 4),
            round(holdout_nnd, 4),
            round(abs(training_nnd - holdout_nnd), 4),
        ],
    })
    report = holdout_evaluation[~holdout_evaluation["Metric"].isin(diagnostics["Metric"])]
    result = pd.concat([report, diagnostics], ignore_index=True)
    result.attrs.update(holdout_evaluation.attrs)
    return result


def _matching_pretrained_diagnostic_frames(scope_paths, synthetic_df):
    """Resolve the private train/holdout pair used by an older pretrained run."""
    validation = scope_paths.get("validation") or {}
    template_id = validation.get("template_id")
    output_columns = [str(column) for column in synthetic_df.columns]
    target_column = validation.get("target_column")
    preview_path = scope_paths.get("real_path")
    preview_df = pd.read_csv(preview_path) if preview_path and os.path.exists(preview_path) else None

    current_config = load_project_config(PROJECT_ROOT)
    candidate_ids = [template_id] if template_id else [
        entry.get("id") for entry in pretrained_catalog_entries(current_config)
    ]
    schema_matches = []
    for candidate_id in candidate_ids:
        if not candidate_id:
            continue
        try:
            bundle = resolve_pretrained_evaluation_bundle(current_config, template_id=candidate_id)
            if target_column and bundle.get("target_column") not in {None, target_column}:
                continue
            test_header = pd.read_csv(bundle["test_path"], nrows=0)
            if any(column not in test_header.columns for column in output_columns):
                continue
            test_df = pd.read_csv(bundle["test_path"], usecols=output_columns).loc[:, output_columns]
            training_df = pd.read_csv(
                bundle["training_path"], usecols=output_columns
            ).loc[:, output_columns]
            schema_matches.append((training_df, test_df))
            if preview_df is not None:
                comparable_preview = preview_df.loc[:, output_columns].fillna("Missing").astype(str)
                comparable_test = test_df.fillna("Missing").astype(str)
                if not comparable_preview.reset_index(drop=True).equals(
                    comparable_test.reset_index(drop=True)
                ):
                    continue
            return training_df, test_df
        except (OSError, ValueError, RuntimeError, LookupError, pd.errors.ParserError):
            continue
    # CSV inference can turn an integer identifier into float text in the
    # preview (for example 7768 versus 7768.0). A unique target/schema match is
    # still the same protected pretrained bundle.
    if len(schema_matches) == 1:
        return schema_matches[0]
    return None, None


def upgrade_fit_diagnostic_report(scope_paths, force=False):
    """Backfill train-versus-holdout fit checks in reports from older runs."""
    report_path = scope_paths["report_path"]
    report_df = pd.read_csv(report_path)
    existing_metrics = set(report_df.get("Metric", pd.Series(dtype=str)).astype(str))
    if FIT_DIAGNOSTIC_METRICS.issubset(existing_metrics) and not force:
        return report_df

    if scope_paths.get("private_holdout") or scope_paths.get("pretrained_run"):
        synthetic_path = scope_paths.get("synthetic_path")
        if not synthetic_path or not os.path.exists(synthetic_path):
            return report_df
        synthetic_df = pd.read_csv(synthetic_path)
        training_df, holdout_df = _matching_pretrained_diagnostic_frames(
            scope_paths, synthetic_df
        )
        if training_df is None or holdout_df is None:
            return report_df
        cleaning_report = {}
        validation = scope_paths.get("validation") or {}
        target_column = validation.get("target_column")
        field_roles = validation.get("field_roles") or {}
    else:
        source_df, synthetic_df = load_matching_evaluation_frames(scope_paths)
        cleaning_report = {}
        cleaning_report_path = os.path.join(scope_paths["results_folder"], "cleaning_report.json")
        if os.path.exists(cleaning_report_path):
            with open(cleaning_report_path, "r", encoding="utf-8") as report_file:
                cleaning_report = json.load(report_file)

        target_column = cleaning_report.get("target_column")
        holdout_fraction = float(config.get("model", {}).get("evaluation_holdout_fraction", 0.2))
        training_df = source_df.copy()
        holdout_df = source_df.copy()
        if (
            target_column in source_df.columns
            and 0.0 < holdout_fraction < 0.5
            and source_df[target_column].fillna("Missing").astype(str).value_counts().min() >= 2
        ):
            training_df, holdout_df = train_test_split(
                source_df,
                test_size=holdout_fraction,
                random_state=get_config_seed(config),
                stratify=source_df[target_column].fillna("Missing").astype(str),
            )
        field_roles = cleaning_report.get("field_roles", {})

    categorical_fields = [
        str(column)
        for column, role in field_roles.items()
        if column in holdout_df.columns and role in {"categorical", "ordinal"}
    ]
    upgraded = evaluate_tstr(
        holdout_df,
        synthetic_df,
        target_column=target_column,
        categoricals=categorical_fields or None,
        training_reference_df=training_df,
    )
    training_evaluation = evaluate_tstr(
        training_df,
        synthetic_df,
        target_column=target_column,
        categoricals=categorical_fields or None,
        training_reference_df=training_df,
    )
    upgraded = add_train_holdout_diagnostics(upgraded, training_evaluation)
    diagnostic_rows = upgraded[upgraded["Metric"].isin(FIT_DIAGNOSTIC_METRICS)]
    report_df = report_df[~report_df["Metric"].isin(FIT_DIAGNOSTIC_METRICS)]
    report_df = pd.concat([report_df, diagnostic_rows], ignore_index=True)
    write_csv_with_retry(report_df, report_path)
    return report_df


def persist_pretrained_preview_holdout(real_df, results_folder, enabled=False):
    """Save the matched admin holdout used by the current pretrained evaluation."""
    if not enabled:
        return None
    os.makedirs(results_folder, exist_ok=True)
    output_path = cleaned_real_dataset_path(results_folder)
    real_df.to_csv(output_path, index=False)
    return output_path


def clean_and_persist_uploaded_dataset(
    raw_df,
    results_folder,
    current_config=None,
    cleaned_data_folder=None,
    column_roles=None,
    clean_data=True,
):
    """Prepare an upload, optionally applying the configured cleaning steps."""
    current_config = current_config or config
    prepared_df, roles = apply_column_roles(raw_df, column_roles)
    role_config = config_with_column_roles(current_config, roles)
    if clean_data:
        cleaned_df, cleaning_report = clean_dataset(prepared_df, role_config)
        cleaning_report["mode"] = "cleaned"
    else:
        cleaned_df = prepared_df.copy()
        cleaning_report = {
            "enabled": False,
            "mode": "original",
            "original_rows": int(len(raw_df)),
            "original_columns": int(len(raw_df.columns)),
            "cleaned_rows": int(len(cleaned_df)),
            "cleaned_columns": int(len(cleaned_df.columns)),
            "missing_values_before": int(prepared_df.isna().sum().sum()),
            "missing_values_after": int(cleaned_df.isna().sum().sum()),
            "duplicate_rows_removed": 0,
            "trimmed_text_cells": 0,
            "numeric_columns_inferred": [],
            "numeric_values_imputed": 0,
            "categorical_values_imputed": 0,
            "outlier_values_detected": 0,
            "outlier_values_clipped": 0,
            "dropped_columns": [],
            "target_column": role_config.get("model", {}).get("target_column"),
        }
    cleaning_report["field_roles"] = {
        column: role for column, role in roles.items() if role != "ignore" and column in cleaned_df
    }
    cleaning_report["ignored_fields"] = [
        column for column, role in roles.items() if role == "ignore"
    ]

    output_folders = [results_folder]
    if cleaned_data_folder:
        resolved_cleaned_folder = str(Path(cleaned_data_folder).resolve())
        if resolved_cleaned_folder != str(Path(results_folder).resolve()):
            output_folders.append(resolved_cleaned_folder)

    for output_folder in output_folders:
        os.makedirs(output_folder, exist_ok=True)
        cleaned_df.to_csv(
            os.path.join(output_folder, "cleaned_dataset.csv"),
            index=False,
        )
        with open(
            os.path.join(output_folder, "cleaning_report.json"),
            "w",
            encoding="utf-8",
        ) as report_file:
            json.dump(cleaning_report, report_file, indent=4)
    return cleaned_df, cleaning_report


def load_or_clean_uploaded_dataset(
    filepath, results_folder, current_config, column_roles=None, clean_data=True
):
    """Load the upload plus its selected cleaned or original preparation."""
    raw_df = read_csv_safe(filepath)
    validation = build_dataset_validation(raw_df, column_roles)
    cleaned_path = cleaned_real_dataset_path(results_folder)
    report_path = os.path.join(results_folder, "cleaning_report.json")

    try:
        artifacts_are_current = (
            os.path.exists(cleaned_path)
            and os.path.exists(report_path)
            and os.path.getmtime(cleaned_path) >= os.path.getmtime(filepath)
            and os.path.getmtime(report_path) >= os.path.getmtime(filepath)
        )
        if artifacts_are_current:
            cleaned_df = pd.read_csv(cleaned_path)
            with open(report_path, "r", encoding="utf-8") as report_file:
                cleaning_report = json.load(report_file)
            expected_columns = len(raw_df.columns) - sum(
                role == "ignore" for role in (column_roles or {}).values()
            )
            source_shape_matches = (
                int(cleaning_report.get("original_rows", -1)) == len(raw_df)
                and int(cleaning_report.get("original_columns", -1)) == expected_columns
            )
            expected_mode = "cleaned" if clean_data else "original"
            expected_target = (current_config.get("model", {}).get("target_column")
                               or current_config.get("model", {}).get("tstr_target_column"))
            target_matches = (expected_target is None or
                              " ".join(str(cleaning_report.get("target_column", "")).split()) ==
                              " ".join(str(expected_target).split()))
            if (
                source_shape_matches
                and target_matches
                and cleaning_report.get("mode", "cleaned") == expected_mode
                and not cleaned_df.empty
                and len(cleaned_df.columns) > 0
            ):
                cleaned_roles = cleaning_report.get("field_roles", {})
                cleaned_df, _ = apply_column_roles(cleaned_df, cleaned_roles)
                return raw_df, validation, cleaned_df, cleaning_report
    except (
        OSError,
        ValueError,
        TypeError,
        AttributeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        pd.errors.ParserError,
        pd.errors.EmptyDataError,
    ):
        pass

    cleaned_df, cleaning_report = clean_and_persist_uploaded_dataset(
        raw_df,
        results_folder,
        current_config,
        column_roles=column_roles,
        clean_data=clean_data,
    )
    return raw_df, validation, cleaned_df, cleaning_report


def get_scope_paths(user_scope=False):
    if user_scope:
        job = requested_user_job()
        paths = job_store.paths(job["id"])
        private_holdout = job.get("validation", {}).get("job_type") in {
            "pretrained_evaluation", "composite_pretrained"
        }
        return {
            "upload_folder": paths["job_dir"],
            "synthetic_folder": paths["synthetic_folder"],
            "results_folder": paths["results_folder"],
            "models_folder": paths["models_folder"],
            "real_path": cleaned_real_dataset_path(paths["results_folder"]),
            "synthetic_path": get_latest_synthetic_path(paths["synthetic_folder"]),
            "report_path": os.path.join(paths["results_folder"], "evaluation_report.csv"),
            "private_holdout": private_holdout,
            "pretrained_run": private_holdout,
            "validation": job.get("validation", {}),
        }

    upload_folder = app.config['UPLOAD_FOLDER']
    synthetic_folder = app.config['SYNTHETIC_FOLDER']
    results_folder = app.config['RESULTS_FOLDER']
    models_folder = config['paths']['models_dir']
    return {
        "upload_folder": upload_folder,
        "synthetic_folder": synthetic_folder,
        "results_folder": results_folder,
        "models_folder": models_folder,
        "real_path": cleaned_real_dataset_path(results_folder),
        "synthetic_path": get_latest_synthetic_path(synthetic_folder),
        "report_path": os.path.join(results_folder, "evaluation_report.csv"),
        "private_holdout": active_pipeline_state().get("operation") == "composite_pretrained",
        "pretrained_run": active_pipeline_state().get("operation") in {
            "pretrained_evaluation", "composite_pretrained"
        },
        "validation": active_pipeline_state().get("dataset_validation", {}),
    }


def pretrained_catalog_entries(current_config=None):
    """Return catalog entries while preserving the legacy single-bundle config."""
    stored_entries = pretrained_store.entries()
    if stored_entries:
        return [entry for entry in stored_entries if entry.get("enabled", True)]
    if current_config is None:
        current_config = load_project_config(PROJECT_ROOT)
    catalog = current_config.get("pretrained_catalog")
    if isinstance(catalog, dict):
        entries = catalog.get("datasets", catalog.get("entries", []))
    else:
        entries = catalog
    if not isinstance(entries, list) or not entries:
        legacy = current_config.get("pretrained_evaluation", {})
        entries = [legacy] if isinstance(legacy, dict) and legacy else []
    return [entry for entry in entries if isinstance(entry, dict) and entry.get("enabled", True)]


def resolve_pretrained_evaluation_bundle(current_config=None, template_id=None):
    if current_config is None:
        current_config = load_project_config(PROJECT_ROOT)
    deployments = pretrained_catalog_entries(current_config)
    if not deployments:
        raise RuntimeError("The pretrained evaluation workflow is not configured.")
    deployment = next(
        (
            entry for entry in deployments
            if template_id is not None and str(entry.get("id")) == str(template_id)
        ),
        deployments[0] if template_id is None else None,
    )
    if deployment is None:
        raise LookupError("The selected pretrained dataset is unavailable.")

    stored_paths = pretrained_store.materialize(str(deployment.get("id"))) if pretrained_store.available else None

    def project_path(value, label):
        if not value:
            raise RuntimeError(f"The pretrained {label} path is not configured.")
        path = Path(value)
        return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()

    model_dir = stored_paths["model_dir"] if stored_paths else project_path(deployment.get("model_dir"), "model")
    training_path = stored_paths["training_data"] if stored_paths else project_path(deployment.get("training_data"), "training data")
    test_path = stored_paths["test_data"] if stored_paths else project_path(deployment.get("test_data"), "test data")
    forbidden_roots = [Path(STATIC_FOLDER).resolve(), Path(job_storage_root).resolve()]
    protected_paths = [training_path, test_path]
    if any(
        root == path or root in path.parents
        for root in forbidden_roots
        for path in protected_paths
    ):
        raise RuntimeError("Pretrained data must be stored outside public and job folders.")
    if not model_dir.is_dir() or not training_path.is_file() or not test_path.is_file():
        raise RuntimeError("The configured pretrained bundle is unavailable.")
    target_columns = deployment.get("target_columns")
    if not isinstance(target_columns, list):
        target_columns = [deployment.get("target_column")] if deployment.get("target_column") else []
    bundle = {
        "id": str(deployment.get("id") or "default-pretrained"),
        "name": str(deployment.get("name") or "Pretrained Dataset"),
        "category": str(deployment.get("category") or "other").strip().lower(),
        "model_dir": str(model_dir),
        "training_path": str(training_path),
        "test_path": str(test_path),
        "target_column": deployment.get("target_column") or (target_columns[0] if target_columns else None),
        "target_columns": [str(column) for column in target_columns if column],
        "synthetic_sample_count": deployment.get("synthetic_sample_count"),
        "synthetic_sample_multiplier": max(1, int(deployment.get("synthetic_sample_multiplier", 5))),
    }
    bundle.update(pretrained_dataset_metadata.get(bundle["id"], {}))
    return bundle


pretrained_description_cache = {}
pretrained_summary_cache = {}


def summarize_pretrained_bundle(bundle):
    """Return inexpensive catalog metadata without loading the full CSV."""
    training_stat = os.stat(bundle["training_path"])
    cache_key = (
        bundle["id"],
        bundle["training_path"],
        training_stat.st_mtime_ns,
        training_stat.st_size,
        tuple(bundle.get("target_columns") or []),
        bundle.get("target_column"),
    )
    cached = pretrained_summary_cache.get(cache_key)
    if cached is not None:
        return cached

    sample_df = pd.read_csv(bundle["training_path"], nrows=256)
    if len(sample_df.columns) == 0:
        raise ValueError("The pretrained training dataset has no fields.")
    target_columns = bundle.get("target_columns") or [
        bundle.get("target_column") or str(sample_df.columns[-1])
    ]
    target_columns = [str(column) for column in target_columns]
    inferred_numeric = set(
        sample_df.select_dtypes(include=[np.number]).columns.tolist()
        + infer_numeric_text_columns(
            sample_df,
            config.get("cleaning", {}).get("numeric_inference_threshold", 0.9),
        )
    )
    feature_columns = [column for column in sample_df.columns if str(column) not in target_columns]
    numerical_columns = [str(column) for column in feature_columns if column in inferred_numeric]
    categorical_columns = [str(column) for column in feature_columns if column not in inferred_numeric]
    with open(bundle["training_path"], "rb") as training_file:
        row_count = max(0, sum(chunk.count(b"\n") for chunk in iter(lambda: training_file.read(1024 * 1024), b"")) - 1)
    summary = {
        "id": bundle["id"],
        "name": bundle["name"],
        "category": bundle["category"],
        "description": bundle.get("description"),
        "rural_urban_classification": bundle.get("rural_urban_classification"),
        "rural_urban_basis": bundle.get("rural_urban_basis"),
        "topic": dataset_topic(bundle["category"], bundle["name"]),
        "target_column": target_columns[0],
        "target_fields": target_columns,
        "stats": {
            "rows": row_count,
            "columns": len(sample_df.columns),
            "numerical": len(numerical_columns),
            "categorical": len(categorical_columns),
            "targets": len(target_columns),
        },
        "columns": [str(column) for column in sample_df.columns],
        "numerical_fields": numerical_columns,
        "categorical_fields": categorical_columns,
        "detail_loaded": False,
    }
    pretrained_summary_cache[cache_key] = summary
    return summary


def describe_pretrained_bundle(bundle):
    training_stat = os.stat(bundle["training_path"])
    cache_key = (
        bundle["id"],
        bundle["training_path"],
        training_stat.st_mtime_ns,
        training_stat.st_size,
        tuple(bundle.get("target_columns") or []),
        bundle.get("target_column"),
    )
    cached = pretrained_description_cache.get(cache_key)
    if cached is not None:
        return cached

    training_df = pd.read_csv(bundle["training_path"])
    if training_df.empty or len(training_df.columns) == 0:
        raise ValueError("The pretrained training dataset is empty.")

    inferred_numeric = set(
        training_df.select_dtypes(include=[np.number]).columns.tolist()
        + infer_numeric_text_columns(
            training_df,
            config.get("cleaning", {}).get("numeric_inference_threshold", 0.9),
        )
    )
    target_columns = bundle.get("target_columns") or [
        bundle.get("target_column") or str(training_df.columns[-1])
    ]
    target_columns = [str(column) for column in target_columns]
    if not target_columns or any(column not in training_df.columns for column in target_columns):
        raise ValueError("The pretrained target field is unavailable.")

    feature_columns = [column for column in training_df.columns if str(column) not in target_columns]
    numerical_columns = [str(column) for column in feature_columns if column in inferred_numeric]
    categorical_columns = [str(column) for column in feature_columns if column not in inferred_numeric]
    preview = training_df.head(8).where(pd.notna(training_df.head(8)), None)
    description = {
        "id": bundle["id"],
        "name": bundle["name"],
        "category": bundle["category"],
        "description": bundle.get("description"),
        "rural_urban_classification": bundle.get("rural_urban_classification"),
        "rural_urban_basis": bundle.get("rural_urban_basis"),
        "target_column": target_columns[0],
        "target_fields": target_columns,
        "stats": {
            "rows": int(len(training_df)),
            "columns": int(len(training_df.columns)),
            "numerical": len(numerical_columns),
            "categorical": len(categorical_columns),
            "targets": len(target_columns),
        },
        "columns": [str(column) for column in training_df.columns],
        "numerical_fields": numerical_columns,
        "categorical_fields": categorical_columns,
        "fields": [
            {
                "name": str(column),
                "inferred_role": (
                    "target"
                    if str(column) in target_columns
                    else "numerical" if column in inferred_numeric else "categorical"
                ),
                "feature_role": (
                    "numerical" if column in inferred_numeric else "categorical"
                ),
                "unique_values": int(training_df[column].nunique(dropna=True)),
            }
            for column in training_df.columns
        ],
        "preview": make_json_safe(preview.to_dict(orient="records")),
    }
    pretrained_description_cache[cache_key] = description
    return description


def absolute_project_path(path):
    """Resolve configured relative artifact paths from the project root."""
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))


def get_synthetic_manifest_path(synthetic_folder):
    return os.path.join(absolute_project_path(synthetic_folder), "synthetic_manifest.json")

def get_latest_synthetic_path(synthetic_folder):
    synthetic_folder = absolute_project_path(synthetic_folder)
    manifest_path = get_synthetic_manifest_path(synthetic_folder)
    if os.path.exists(manifest_path):
        try:
            with open(manifest_path, "r") as f:
                manifest = json.load(f)
            latest_filename = manifest.get("latest_filename")
            latest_path = os.path.join(synthetic_folder, latest_filename) if latest_filename else None
            if latest_path and os.path.exists(latest_path):
                return latest_path
        except Exception as e:
            print(f"WARNING: Could not read synthetic manifest: {e}")

    return os.path.join(synthetic_folder, "synthetic_dataset.csv")

def write_synthetic_dataset(synthetic_df, synthetic_folder):
    synthetic_folder = absolute_project_path(synthetic_folder)
    os.makedirs(synthetic_folder, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_filename = f"synthetic_dataset_{timestamp}_{int(time.time() * 1000) % 1000:03d}.csv"
    run_path = os.path.join(synthetic_folder, run_filename)
    fixed_path = os.path.join(synthetic_folder, "synthetic_dataset.csv")

    synthetic_df.to_csv(run_path, index=False)

    manifest = {
        "latest_filename": run_filename,
        "latest_path": run_path,
        "rows": int(len(synthetic_df)),
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(get_synthetic_manifest_path(synthetic_folder), "w") as f:
        json.dump(manifest, f, indent=4)

    try:
        synthetic_df.to_csv(fixed_path, index=False)
    except PermissionError:
        print(f"WARNING: {fixed_path} is locked. Latest output was saved to {run_path}")

    return run_path

def load_runtime_metrics(results_folder=None):
    metrics_path = os.path.join(
        results_folder or app.config['RESULTS_FOLDER'],
        "runtime_metrics.json",
    )
    if not is_current_result(metrics_path):
        return {}
    try:
        with open(metrics_path, "r") as f:
            metrics = json.load(f)
        return metrics if isinstance(metrics, dict) else {}
    except Exception as e:
        print(f"WARNING: Could not read runtime metrics: {e}")
        return {}

def sync_runtime_metrics_to_dashboard(metrics):
    dashboard_path = os.path.join(app.config['RESULTS_FOLDER'], "dashboard_data.json")
    if not is_current_result(dashboard_path):
        return

    try:
        with open(dashboard_path, "r") as f:
            dashboard_json = json.load(f)

        performance = dashboard_json.setdefault("Computational performance", {
            "metrics": ["Execution Time (ms)", "Latency (ms)", "Memory Usage (MB)"],
            "data": []
        })

        rows_by_model = {
            row.get("model"): row
            for row in performance.get("data", [])
            if isinstance(row, dict) and row.get("model")
        }
        for model_name, model_metrics in metrics.items():
            rows_by_model[model_name] = {"model": model_name, **model_metrics}

        model_order = ["Standard VAE", "Standard GAN", "Standard CTGAN", "Hybrid VAE-CTGAN"]
        ordered_models = [model for model in model_order if model in rows_by_model]
        ordered_models.extend(model for model in rows_by_model if model not in ordered_models)
        performance["data"] = [rows_by_model[model] for model in ordered_models]

        with open(dashboard_path, "w") as f:
            json.dump(dashboard_json, f, indent=4)
    except Exception as e:
        print(f"WARNING: Could not sync dashboard runtime metrics: {e}")

def print_startup_urls():
    host = str(config['server'].get('host', '127.0.0.1'))
    port = int(config['server'].get('port', 5000))

    print("\nHybrid VAE-CTGAN server links:")
    print(f" * CS dashboard: http://127.0.0.1:{port}/")
    print(f" * Simple studio: http://127.0.0.1:{port}/hybrid-vae-ctgan")
    print(f" * User client: http://127.0.0.1:{port}/user.html")
    print(f" * Study results: http://127.0.0.1:{port}/study-results")
    if host != "127.0.0.1":
        print(f" * Bound host: {host}")
    print("Press CTRL+C to quit\n")

def update_runtime_metrics(model_name, elapsed_ms, sample_count, memory_usage_mb, results_folder=None):
    results_folder = results_folder or app.config['RESULTS_FOLDER']
    metrics_path = os.path.join(results_folder, "runtime_metrics.json")
    try:
        if results_folder == app.config['RESULTS_FOLDER']:
            metrics = load_runtime_metrics()
        elif os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                metrics = json.load(f)
        else:
            metrics = {}

        metrics[model_name] = {
            "Execution Time (ms)": int(elapsed_ms),
            "Latency (ms)": round(elapsed_ms / max(1, sample_count), 3),
            "Memory Usage (MB)": max(0.0, round(memory_usage_mb, 2)),
            "Sample Count": int(sample_count),
            "Benchmark Scope": "fit_generate_write",
        }

        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)
        if results_folder == app.config['RESULTS_FOLDER']:
            sync_runtime_metrics_to_dashboard(metrics)
    except Exception as e:
        print(f"WARNING: Could not write runtime metrics: {e}")

@app.route('/')
def index():
    if PUBLIC_DEPLOYMENT:
        return redirect('/user.html')
    return send_from_directory(ADMIN_FRONTEND_FOLDER, 'index.html')

@app.route('/index.html')
@app.route('/cs')
@app.route('/cs/')
@app.route('/admin')
@app.route('/admin/')
def cs_index():
    return send_from_directory(ADMIN_FRONTEND_FOLDER, 'index.html')

@app.route('/hybrid-vae-ctgan')
@app.route('/hybrid-vae-ctgan/')
def hybrid_vae_ctgan_studio():
    return send_from_directory(ADMIN_FRONTEND_FOLDER, 'studio.html')

@app.route('/cs/studio')
@app.route('/cs/studio/')
def legacy_cs_studio():
    return redirect('/hybrid-vae-ctgan')

@app.route('/user.html')
def user_index():
    return send_from_directory(USER_FRONTEND_FOLDER, 'user.html')

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory(STATIC_FOLDER, path)

@app.route('/api/status', methods=['GET'])
def get_status():
    return jsonify(pipeline_state_snapshot())


@app.route('/api/health', methods=['GET'])
def get_health():
    return jsonify({"status": "ok", "server_instance_id": app.config["SERVER_INSTANCE_ID"]})

@app.route('/api/server-info', methods=['GET'])
def get_server_info():
    host = str(request.environ.get("SERVER_NAME") or config['server'].get('host', '127.0.0.1'))
    port = int(request.environ.get("SERVER_PORT") or config['server'].get('port', 5000))

    lines = []
    lines.append(f"Running on http://127.0.0.1:{port}")

    return jsonify({
        "host": host,
        "port": port,
        "lan_ip": None,
        "lines": lines
    })

@app.route('/download-synthetic')
def download_synthetic():
    path = get_latest_synthetic_path(app.config['SYNTHETIC_FOLDER'])
    if os.path.exists(path):
        return send_file(path, as_attachment=True, download_name="synthetic_dataset.csv")
    else:
        print(f"DEBUG: File not found at {path}")
        return "File not found", 404

# =====================================================================
# OBJECTIVE 2: GENERATE SYNTHETIC DATA (HYBRID VAE-CTGAN)
# =====================================================================
def dataset_statistics(df, validation, cleaning_report=None):
    statistics = {
        "rows": len(df),
        "columns": len(df.columns),
        "numerical": validation["numerical_features"],
        "categorical": validation["categorical_features"],
        "ordinal": validation.get("ordinal_features", 0),
        "field_roles": validation.get("field_roles", {}),
        "missing_values": validation["missing_values"],
        "duplicate_rows": validation["duplicate_rows"],
        "invalid_data_types": validation["invalid_data_types"],
        "high_cardinality_columns": validation["high_cardinality_columns"],
        "validation_status": validation["status"],
    }
    if cleaning_report:
        statistics["cleaning"] = {
            "original_rows": cleaning_report["original_rows"],
            "cleaned_rows": cleaning_report["cleaned_rows"],
            "original_columns": cleaning_report["original_columns"],
            "cleaned_columns": cleaning_report["cleaned_columns"],
            "duplicates_removed": cleaning_report["duplicate_rows_removed"],
            "missing_values_after": cleaning_report["missing_values_after"],
            "dropped_columns": len(cleaning_report["dropped_columns"]),
        }
    return statistics


def initialize_uploaded_pipeline_state(state, status, filename, validation, persist_callback=None):
    with pipeline_state_scope(state, persist_callback):
        reset_pipeline_state(status)
        with pipeline_lock:
            current_state = active_pipeline_state()
            current_state["operation"] = "generation"
            current_state["results_ready"] = False
            current_state["dataset_validation"] = validation
        persist_active_pipeline_state()
        set_pipeline_step("Dataset Upload", "Completed", f"Uploaded {filename}.")
        set_pipeline_step("Dataset Validation", "Completed", validation["status"])
        set_pipeline_report(
            "dataset-validation",
            "Dataset Validation Report",
            "Checks whether the uploaded dataset is suitable for model training.",
            validation["status"],
            validation,
            objective="Dataset Preparation Before Training",
        )
        set_pipeline_report(
            "missing-values",
            "Missing Values Report",
            "Shows how many missing cells were found before preprocessing.",
            f"{validation['missing_values']} missing values detected.",
            {"missing_values": validation["missing_values"]},
            objective="Dataset Preparation Before Training",
        )
        set_pipeline_report(
            "dataset-analysis",
            "Dataset Analysis Report",
            "Summarizes the basic structure of the uploaded dataset.",
            f"{validation['total_rows']} rows, {validation['total_columns']} columns, "
            f"{validation['numerical_features']} numerical features, and "
            f"{validation['categorical_features']} categorical features.",
            validation,
            objective="Dataset Preparation Before Training",
        )
        set_pipeline_report(
            "duplicate-data",
            "Duplicate Data Report",
            "Shows whether repeated rows were detected before training.",
            f"{validation['duplicate_rows']} duplicate rows detected.",
            {"duplicate_rows": validation["duplicate_rows"]},
            objective="Dataset Preparation Before Training",
        )


@app.route('/api/user/upload_and_run', methods=['POST'])
def enqueue_user_generation():
    public_limit = int(job_config.get("public_max_upload_mb", 32)) * 1024 * 1024
    if request.content_length and request.content_length > public_limit:
        return jsonify({"error": "The uploaded CSV is larger than the public upload limit."}), 413
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    uploaded_filename = file.filename
    if not uploaded_filename:
        return jsonify({"error": "Empty filename"}), 400

    uploaded_name = secure_filename(uploaded_filename)
    if not uploaded_name.lower().endswith('.csv'):
        return jsonify({"error": "Invalid format. CSV required."}), 400

    job_id = job_store.new_job_id()
    paths = job_store.prepare_job_directories(job_id)
    try:
        file.save(paths["input_path"])
        raw_df = read_csv_safe(paths["input_path"])
        if raw_df.empty or len(raw_df.columns) == 0:
            raise ValueError("The CSV must contain at least one data row and one column.")
        requested_sample_count = parse_requested_sample_count(
            request.form.get("sample_count"), required=True
        )
        validation = build_dataset_validation(raw_df)
        validation["requested_sample_count"] = requested_sample_count
        cleaned_df, cleaning_report = clean_and_persist_uploaded_dataset(
            raw_df,
            paths["results_folder"],
        )
        cleaned_validation = build_dataset_validation(cleaned_df)
        stats = dataset_statistics(cleaned_df, cleaned_validation, cleaning_report)
        stats["synthetic_rows"] = requested_sample_count
        state = create_pipeline_state("Queued for generation.")
        persist = lambda snapshot: job_store.write_state(job_id, snapshot)
        initialize_uploaded_pipeline_state(
            state,
            "Queued for generation.",
            uploaded_name,
            validation,
            persist,
        )
        job_store.enqueue(
            job_id=job_id,
            owner_id=current_owner_id(),
            original_filename=uploaded_name,
            dataset_stats=stats,
            validation=validation,
            max_outstanding_per_owner=int(job_config.get("max_outstanding_per_session", 3)),
            max_total_outstanding=int(job_config.get("max_total_outstanding", 50)),
            max_submissions_per_hour=int(job_config.get("max_submissions_per_hour", 10)),
        )
    except QueueLimitError as error:
        job_store.discard_unqueued_job(job_id)
        return jsonify({"error": str(error)}), 429
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as error:
        job_store.discard_unqueued_job(job_id)
        return jsonify({"error": f"The CSV could not be accepted: {error}"}), 400
    except Exception:
        job_store.discard_unqueued_job(job_id)
        raise

    session["active_job_id"] = job_id
    ensure_job_worker_started()
    position = job_store.queue_position(job_id)
    return jsonify({
        "message": "Dataset cleaned and generation queued",
        "job_id": job_id,
        "status": "queued",
        "queue_position": position,
        "status_url": f"/api/user/jobs/{job_id}/status",
        "download_url": f"/api/user/jobs/{job_id}/download",
        "stats": stats,
        "cleaning_report": cleaning_report,
    }), 202


def available_pretrained_summaries():
    options = []
    current_config = load_project_config(PROJECT_ROOT)
    for entry in pretrained_catalog_entries(current_config):
        template_id = entry.get("id")
        try:
            options.append(summarize_pretrained_bundle(
                resolve_pretrained_evaluation_bundle(current_config, template_id=template_id)
            ))
        except (OSError, ValueError, RuntimeError, LookupError, pd.errors.ParserError) as error:
            logging.warning("Skipping unavailable pretrained dataset %s: %s", template_id, error)
    return options


def load_composition_training(plan, current_config=None):
    """Read only fields needed for fusion checks and per-column diagnostics."""
    if current_config is None:
        current_config = load_project_config(PROJECT_ROOT)
    source_ids = [plan["base_template_id"], *plan["bridges"]]
    required = {source_id: set() for source_id in source_ids}
    required[plan["base_template_id"]].add(plan["target_column"])
    for item in plan["fields"]:
        required[item["template_id"]].add(item["field"])
    for source_id, anchors in plan["bridges"].items():
        for base_name, donor_name in [
            *anchors, *plan["categorical_bridges"][source_id]
        ]:
            required[plan["base_template_id"]].add(base_name)
            required[source_id].add(donor_name)
        if source_id in plan["target_bridges"]:
            required[source_id].add(plan["target_bridges"][source_id])
    bundles, training = {}, {}
    for source_id in source_ids:
        bundle = resolve_pretrained_evaluation_bundle(current_config, template_id=source_id)
        bundles[source_id] = bundle
        training[source_id] = pd.read_csv(
            bundle["training_path"], usecols=sorted(required[source_id])
        )
    return bundles, training


def preflight_composition(plan, current_config=None):
    """Check each source and record whether matching or independent sampling applies."""
    bundles, training = load_composition_training(plan, current_config)
    try:
        details = validate_composition_sources(plan, training)
    except ValueError as error:
        raise ValueError(str(error)) from error
    return details


def composition_relationship_status(details):
    statuses = {item.get("relationship_status", "estimated_from_shared_fields") for item in details.values()}
    if len(statuses) > 1:
        return "mixed"
    return next(iter(statuses), "independent_sampling")


@app.route('/api/pretrained/options', methods=['GET'])
@app.route('/api/user/pretrained/options', methods=['GET'])
def pretrained_options():
    options = available_pretrained_summaries()
    if not options:
        return jsonify({"error": "The pretrained dataset catalog is unavailable."}), 503
    categories = sorted({option["category"] for option in options})
    return jsonify({"options": options, "categories": categories})


@app.route('/api/pretrained/compose', methods=['POST'])
@app.route('/api/user/pretrained/compose', methods=['POST'])
def start_composite_generation():
    """Generate one CSV from selected pretrained sources."""
    global is_training
    payload = request.get_json(silent=True) or {}
    try:
        sample_count = parse_requested_sample_count(payload.get("sample_count"), required=True)
        allow_independent = payload.get("allow_independent", False)
        if not isinstance(allow_independent, bool):
            raise ValueError("Allow independent sources must be true or false.")
        plan = plan_composition(
            available_pretrained_summaries(),
            str(payload.get("base_template_id") or ""),
            payload.get("fields"),
        )
        bridge_validation = preflight_composition(plan)
        independent = {
            source_id: details.get("reason", "No reliable shared-field match is available.")
            for source_id, details in bridge_validation.items()
            if details["relationship_status"] == "independent_sampling"
        }
        if independent and not allow_independent:
            reasons = "; ".join(
                f"{plan['source_names'][source_id]}: {reason}"
                for source_id, reason in independent.items()
            )
            raise ValueError(
                "These datasets cannot be joined reliably: " + reasons +
                ". Choose sources with compatible shared fields, or explicitly allow "
                "independent sampling."
            )
    except ValueError as error:
        return jsonify({"error": str(error)}), 400
    except (OSError, RuntimeError, LookupError, pd.errors.ParserError) as error:
        return jsonify({"error": f"Selected dataset could not be checked: {error}"}), 503
    validation = {
        "job_type": "composite_pretrained",
        "base_template_id": plan["base_template_id"],
        "target_column": plan["target_column"],
        "selected_fields": plan["fields"],
        "requested_sample_count": sample_count,
        "bridges": plan["bridges"],
        "bridge_validation": bridge_validation,
        "allow_independent": allow_independent,
        "domain": plan["category"],
        "outcome_dataset_type": plan["topic"],
        "source_dataset_types": plan["source_topics"],
        "source_domains": plan["source_categories"],
    }
    stats = {
        "synthetic_rows": sample_count,
        "columns": len(plan["fields"]) + 1,
        "source_datasets": list(plan["source_names"].values()),
        "target_column": plan["target_column"],
        "outcome_dataset_type": plan["topic"],
        "source_dataset_types": plan["source_topics"],
        "source_domains": plan["source_categories"],
        "relationship_status": composition_relationship_status(bridge_validation),
    }
    if is_user_api_request():
        job_id = job_store.new_job_id()
        paths = job_store.prepare_job_directories(job_id)
        try:
            state = create_pipeline_state("Queued for combined generation.")
            state["operation"] = "composite_pretrained"
            state["dataset_validation"] = validation
            job_store.write_state(job_id, state)
            job_store.enqueue(
                job_id=job_id,
                owner_id=current_owner_id(),
                original_filename=f"combined_{plan['category']}.csv",
                dataset_stats=stats,
                validation=validation,
                max_outstanding_per_owner=int(job_config.get("max_outstanding_per_session", 3)),
                max_total_outstanding=int(job_config.get("max_total_outstanding", 50)),
                max_submissions_per_hour=int(job_config.get("max_submissions_per_hour", 10)),
            )
        except QueueLimitError as error:
            job_store.discard_unqueued_job(job_id)
            return jsonify({"error": str(error)}), 429
        except Exception:
            job_store.discard_unqueued_job(job_id)
            raise
        session["active_job_id"] = job_id
        ensure_job_worker_started()
        return jsonify({
            "message": "Combined generation queued",
            "job_id": job_id,
            "status": "queued",
            "queue_position": job_store.queue_position(job_id),
            "status_url": f"/api/user/jobs/{job_id}/status",
            "download_url": f"/api/user/jobs/{job_id}/download",
            "stats": stats,
        }), 202

    with pipeline_lock:
        if is_training or job_store.has_running_job():
            return jsonify({"error": "A generation run is already in progress."}), 409
        is_training = True
    reset_pipeline_state("Starting combined generation...")
    with pipeline_lock:
        pipeline_state["operation"] = "composite_pretrained"
        pipeline_state["dataset_validation"] = validation
    scope_paths = get_scope_paths(False)
    try:
        threading.Thread(
            target=run_composite_generation_pipeline,
            args=(scope_paths["synthetic_folder"], scope_paths["results_folder"]),
            kwargs={"validation": validation, "release_admin_slot": True},
            daemon=True,
        ).start()
    except Exception:
        with pipeline_lock:
            is_training = False
        raise
    return jsonify({
        "message": "Combined generation started",
        "status": "running",
        "status_url": "/api/status",
        "download_url": "/api/download",
        "stats": stats,
    }), 202


@app.route('/api/pretrained/options/<template_id>', methods=['GET'])
def pretrained_option_detail(template_id):
    try:
        current_config = load_project_config(PROJECT_ROOT)
        option = describe_pretrained_bundle(
            resolve_pretrained_evaluation_bundle(current_config, template_id=template_id)
        )
        option["detail_loaded"] = True
        return jsonify(option)
    except LookupError as error:
        return jsonify({"error": str(error)}), 404
    except (OSError, ValueError, RuntimeError, pd.errors.ParserError) as error:
        logging.warning("Pretrained template detail is unavailable: %s", error)
        return jsonify({"error": "The selected template details are unavailable."}), 503


@app.route('/api/schema-match', methods=['POST'])
@app.route('/api/user/schema-match', methods=['POST'])
def match_user_schema():
    payload = request.get_json(silent=True) or {}
    category = str(payload.get("category") or "all").strip().lower()
    current_config = load_project_config(PROJECT_ROOT)
    catalog_entries = pretrained_catalog_entries(current_config)
    valid_categories = {"all"} | {
        str(entry.get("category") or "other").strip().lower()
        for entry in catalog_entries
    }
    if category not in valid_categories:
        return jsonify({"error": "Choose a valid dataset category."}), 400
    try:
        requested = {
            role: int(payload.get(role, 0))
            for role in ("numerical", "categorical", "targets")
        }
    except (TypeError, ValueError):
        return jsonify({"error": "Field counts must be whole numbers."}), 400
    if any(count < 0 or count > 100 for count in requested.values()):
        return jsonify({"error": "Each field count must be between 0 and 100."}), 400
    options = []
    for entry in catalog_entries:
        entry_category = str(entry.get("category") or "other").strip().lower()
        if category != "all" and category != entry_category:
            continue
        try:
            option = summarize_pretrained_bundle(resolve_pretrained_evaluation_bundle(
                current_config,
                template_id=entry.get("id")
            ))
        except (OSError, ValueError, RuntimeError, LookupError, json.JSONDecodeError, pd.errors.ParserError) as error:
            logging.warning("Skipping catalog dataset %s during schema match: %s", entry.get("id"), error)
            continue
        if all(option["stats"][role] >= minimum for role, minimum in requested.items()):
            options.append(option)

    if not options:
        return jsonify({
            "match": None,
            "matches": [],
            "requested": requested,
            "category": category,
            "message": "No dataset meets all of the selected minimum field counts.",
        })
    options.sort(key=lambda option: (
        option["stats"]["numerical"] + option["stats"]["categorical"] + option["stats"]["targets"],
        option["name"].lower(),
    ))
    return jsonify({
        "match": options[0],
        "matches": options,
        "count": len(options),
        "requested": requested,
        "category": category,
    })


@app.route('/api/pretrained/generate-evaluate', methods=['POST'])
@app.route('/api/user/pretrained/generate-evaluate', methods=['POST'])
def start_pretrained_evaluation():
    global is_training
    try:
        payload = request.get_json(silent=True) or {}
        selected_id = payload.get("template_id")
        bundle = resolve_pretrained_evaluation_bundle(template_id=selected_id)
        training_df = pd.read_csv(bundle["training_path"])
        test_df = pd.read_csv(bundle["test_path"])
        if test_df.empty or len(test_df.columns) == 0:
            raise ValueError("The hidden test dataset is empty.")
        if bundle.get("target_column") and bundle["target_column"] not in test_df.columns:
            raise ValueError("The configured target column is unavailable.")
    except LookupError as error:
        return jsonify({"error": str(error)}), 404
    except (OSError, ValueError, RuntimeError, pd.errors.ParserError) as error:
        logging.warning("Pretrained evaluation is unavailable: %s", error)
        return jsonify({"error": "The pretrained evaluation bundle is unavailable."}), 503

    configured_target = bundle.get("target_column") or str(training_df.columns[-1])
    default_roles = {
        str(column): (
            "target"
            if str(column) == configured_target
            else "numerical"
            if pd.api.types.is_numeric_dtype(training_df[column])
            else "categorical"
        )
        for column in training_df.columns
    }
    try:
        requested_roles = payload.get("column_roles") or default_roles
        if not isinstance(requested_roles, dict):
            raise ValueError("Field types must be provided as a column-to-type mapping.")
        target_fields = [
            str(column)
            for column, role in requested_roles.items()
            if str(role).strip().lower() == "target"
        ]
        if len(target_fields) != 1:
            raise ValueError("Choose exactly one target field for live TSTR.")
        target_column = target_fields[0]
        requested_features = payload.get("selected_features")
        if requested_features is None:
            selected_features = [
                str(column) for column in training_df.columns if str(column) != target_column
            ]
        elif not isinstance(requested_features, list):
            raise ValueError("Selected features must be provided as a list.")
        else:
            selected_features = list(dict.fromkeys(str(column) for column in requested_features))
        available_features = {
            str(column) for column in training_df.columns if str(column) != target_column
        }
        unknown_features = sorted(set(selected_features) - available_features)
        if unknown_features:
            raise ValueError(
                f"Unknown or target fields cannot be used as X: {', '.join(unknown_features)}"
            )
        if not selected_features:
            raise ValueError("Choose at least one X feature for live TSTR.")
        requested_sample_count = parse_requested_sample_count(payload.get("sample_count"))
        evaluation_roles = {
            str(column): (
                "categorical"
                if str(role).strip().lower() == "target"
                else str(role).strip().lower()
            )
            for column, role in requested_roles.items()
        }
        field_roles = validate_column_roles(
            training_df,
            evaluation_roles,
        )
        if any(role == "ignore" for role in field_roles.values()):
            raise ValueError("Pretrained model fields cannot be ignored.")
    except ValueError as error:
        return jsonify({"error": str(error)}), 400

    validation = {
        "job_type": "pretrained_evaluation",
        "template_id": bundle["id"],
        "status": "A private real test partition is available for live evaluation.",
        "field_roles": field_roles,
        "target_column": target_column,
        "selected_features": selected_features,
        "requested_sample_count": requested_sample_count,
    }
    role_counts = {
        role: sum(
            str(requested_roles.get(column, "")).strip().lower() == role
            for column in selected_features
        )
        for role in ("numerical", "categorical")
    }
    stats = {
        "rows": int(len(training_df)),
        "columns": int(len(training_df.columns)),
        "numerical": role_counts["numerical"],
        "categorical": role_counts["categorical"],
        "target": 1,
        "target_column": target_column,
        "field_roles": requested_roles,
        "selected_features": selected_features,
        "private_test_rows": int(len(test_df)),
        "synthetic_rows": requested_sample_count,
    }

    if is_user_api_request():
        job_id = job_store.new_job_id()
        paths = job_store.prepare_job_directories(job_id)
        try:
            state = create_pipeline_state("Queued for pretrained generation.")
            state["operation"] = "pretrained_evaluation"
            state["dataset_validation"] = validation
            job_store.write_state(job_id, state)
            job_store.enqueue(
                job_id=job_id,
                owner_id=current_owner_id(),
                original_filename=f"{bundle['id']}.csv",
                dataset_stats=stats,
                validation=validation,
                max_outstanding_per_owner=int(job_config.get("max_outstanding_per_session", 3)),
                max_total_outstanding=int(job_config.get("max_total_outstanding", 50)),
                max_submissions_per_hour=int(job_config.get("max_submissions_per_hour", 10)),
            )
        except QueueLimitError as error:
            job_store.discard_unqueued_job(job_id)
            return jsonify({"error": str(error)}), 429
        except Exception:
            job_store.discard_unqueued_job(job_id)
            raise

        session["active_job_id"] = job_id
        ensure_job_worker_started()
        position = job_store.queue_position(job_id)
        return jsonify({
            "message": "Pretrained generation and live evaluation queued",
            "job_id": job_id,
            "status": "queued",
            "queue_position": position,
            "status_url": f"/api/user/jobs/{job_id}/status",
            "download_url": f"/api/user/jobs/{job_id}/download",
            "stats": stats,
        }), 202

    with pipeline_lock:
        if is_training or job_store.has_running_job():
            return jsonify({"error": "A generation run is already in progress."}), 409
        is_training = True

    reset_pipeline_state("Starting pretrained generation and live evaluation...")
    with pipeline_lock:
        pipeline_state["operation"] = "pretrained_evaluation"
        pipeline_state["dataset_validation"] = validation

    scope_paths = get_scope_paths(False)
    try:
        threading.Thread(
            target=run_pretrained_evaluation_pipeline,
            args=(scope_paths["synthetic_folder"], scope_paths["results_folder"]),
            kwargs={
                "field_roles": field_roles,
                "target_column_override": target_column,
                "selected_features": selected_features,
                "template_id": bundle["id"],
                "requested_sample_count": requested_sample_count,
                "expose_real_preview": True,
                "release_admin_slot": True,
            },
            daemon=True,
        ).start()
    except Exception:
        with pipeline_lock:
            is_training = False
        raise

    return jsonify({
        "message": "Pretrained generation and live evaluation started",
        "status": "running",
        "status_url": "/api/status",
        "download_url": "/api/download",
        "stats": stats,
    }), 202


@app.route('/api/inspect-dataset', methods=['POST'])
@app.route('/api/user/inspect-dataset', methods=['POST'])
def inspect_admin_dataset():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    if not file.filename or not secure_filename(file.filename).lower().endswith('.csv'):
        return jsonify({"error": "Invalid format. CSV required."}), 400
    try:
        dataframe = read_csv_safe(file.stream)
        if dataframe.empty or len(dataframe.columns) == 0:
            raise ValueError("The CSV must contain at least one data row and one column.")
        inferred_numeric = set(
            dataframe.select_dtypes(include=[np.number]).columns.tolist()
            + infer_numeric_text_columns(
                dataframe,
                config.get("cleaning", {}).get("numeric_inference_threshold", 0.9),
            )
        )
        fields = [
            {
                "name": str(column),
                "inferred_role": "numerical" if column in inferred_numeric else "categorical",
                "unique_values": int(dataframe[column].nunique(dropna=True)),
            }
            for column in dataframe.columns
        ]
        return jsonify({
            "rows": int(len(dataframe)),
            "columns": int(len(dataframe.columns)),
            "fields": fields,
        })
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as error:
        return jsonify({"error": f"The CSV could not be inspected: {error}"}), 400


@app.route('/api/upload_and_run', methods=['POST'])
def upload_and_run():
    global is_training
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files['file']
    uploaded_filename = file.filename
    if not uploaded_filename:
        return jsonify({"error": "Empty filename"}), 400
    uploaded_name = secure_filename(uploaded_filename)
    if not uploaded_name.lower().endswith('.csv'):
        return jsonify({"error": "Invalid format. CSV required."}), 400

    # Reserve the shared admin path before saving so it cannot be overwritten
    # by a second request while a run is active.
    with pipeline_lock:
        if is_training or job_store.has_running_job():
            return jsonify({"error": "A generation run is already in progress."}), 409
        is_training = True

    scope_paths = get_scope_paths(False)
    filename = config['paths'].get('dataset_file', 'dataset.csv')
    filepath = os.path.join(scope_paths["upload_folder"], filename)
    try:
        file.save(filepath)
        raw_df = read_csv_safe(filepath)
        if raw_df.empty or len(raw_df.columns) == 0:
            raise ValueError("The CSV must contain at least one data row and one column.")
        raw_roles = request.form.get("column_roles")
        column_roles = json.loads(raw_roles) if raw_roles else {}
        column_roles = validate_column_roles(raw_df, column_roles)
        target_column = str(request.form.get("target_column") or "").strip()
        if not target_column or target_column not in raw_df.columns:
            raise ValueError("Choose one valid target variable Y.")
        selected_features_raw = request.form.get("selected_features")
        selected_features = (
            json.loads(selected_features_raw)
            if selected_features_raw
            else [str(column) for column in raw_df.columns if str(column) != target_column]
        )
        if not isinstance(selected_features, list):
            raise ValueError("Selected TSTR features must be provided as a list.")
        selected_features = list(dict.fromkeys(str(column) for column in selected_features))
        available_features = {
            str(column) for column in raw_df.columns if str(column) != target_column
        }
        if not selected_features or any(column not in available_features for column in selected_features):
            raise ValueError("Choose at least one valid non-target feature for TSTR.")
        cleaning_mode = str(request.form.get("cleaning_mode") or "cleaned").strip().lower()
        if cleaning_mode not in {"cleaned", "original"}:
            raise ValueError("Choose either cleaned data or original uploaded data.")
        clean_data = cleaning_mode == "cleaned"
        requested_sample_count = parse_requested_sample_count(
            request.form.get("sample_count"), required=True
        )
        validation = build_dataset_validation(raw_df, column_roles)
        cleaned_df, cleaning_report = clean_and_persist_uploaded_dataset(
            raw_df,
            scope_paths["results_folder"],
            current_config=config_with_column_roles(config, column_roles, target_column),
            cleaned_data_folder=config["paths"].get(
                "processed_data",
                "data/processed",
            ),
            column_roles=column_roles,
            clean_data=clean_data,
        )
        surviving_roles = cleaning_report.get("field_roles", {})
        cleaned_validation = build_dataset_validation(cleaned_df, surviving_roles)
        stats = dataset_statistics(cleaned_df, cleaned_validation, cleaning_report)
        initialize_uploaded_pipeline_state(
            pipeline_state,
            (
                "Dataset uploaded and cleaned. Initializing engine..."
                if clean_data
                else "Dataset uploaded without cleaning. Initializing engine..."
            ),
            uploaded_name,
            validation,
        )
    except Exception as error:
        with pipeline_lock:
            is_training = False
        return jsonify({"error": f"The CSV could not be accepted: {error}"}), 400

    threading.Thread(
        target=run_background_pipeline,
        args=(filepath, scope_paths["synthetic_folder"], scope_paths["results_folder"], scope_paths["models_folder"]),
        kwargs={
            "column_roles": column_roles,
            "target_column": target_column,
            "selected_features": selected_features,
            "cleaning_mode": cleaning_mode,
            "requested_sample_count": requested_sample_count,
        },
        daemon=True,
    ).start()
    return jsonify({
        "message": (
            "Dataset cleaned and generation started"
            if clean_data
            else "Original uploaded data will be used and generation started"
        ),
        "stats": stats,
        "cleaning_report": cleaning_report,
    }), 202

def run_background_pipeline(
    filepath,
    synthetic_folder=None,
    results_folder=None,
    models_folder=None,
    *,
    column_roles=None,
    target_column=None,
    selected_features=None,
    cleaning_mode="cleaned",
    requested_sample_count=None,
    release_admin_slot=True,
    raise_errors=False,
):
    global is_training
    synthetic_folder = synthetic_folder or app.config['SYNTHETIC_FOLDER']
    results_folder = results_folder or app.config['RESULTS_FOLDER']
    models_folder = models_folder or config['paths']['models_dir']
    memory_monitor = None
    try:
        # --- HOT RELOAD CONFIGURATION ---
        current_config = load_project_config(PROJECT_ROOT)
        current_config = config_with_column_roles(
            current_config,
            column_roles or {},
            target_column=target_column,
        )
        set_global_seed(get_config_seed(current_config))

        hybrid_device = current_config.get("model", {}).get("hybrid_device", "auto")
        engine = HybridNeuralEngine(current_config, device=hybrid_device)
        raw_df, validation, df, cleaning_report = load_or_clean_uploaded_dataset(
            filepath,
            results_folder,
            current_config,
            column_roles,
            clean_data=cleaning_mode == "cleaned",
        )
        cleaned_roles = cleaning_report.get("field_roles", {})
        cleaned_validation = build_dataset_validation(df, cleaned_roles)

        set_pipeline_step(
            "Dataset Analysis",
            "Completed",
            f"{'Cleaning retained' if cleaning_mode == 'cleaned' else 'Original-data preparation retained'} {cleaned_validation['numerical_features']} numerical and "
            f"{cleaned_validation['categorical_features']} categorical and "
            f"{cleaned_validation.get('ordinal_features', 0)} ordinal features.",
        )
        set_pipeline_step(
            "Missing Value Detection",
            "Completed",
            f"Detected {validation['missing_values']} missing values.",
        )
        set_pipeline_step(
            "Duplicate Data Detection",
            "Completed",
            f"Detected {validation['duplicate_rows']} duplicate rows.",
        )
        set_pipeline_step(
            "Data Preprocessing",
            "Running",
            (
                "Cleaning missing values, duplicates, identifiers, text, and numeric ranges."
                if cleaning_mode == "cleaned"
                else "Using the uploaded data without dataset-cleaning steps."
            ),
        )
        set_pipeline_step(
            "Data Preprocessing",
            "Completed",
            (
                f"Cleaning completed: {cleaning_report['cleaned_rows']} rows and "
                f"{cleaning_report['cleaned_columns']} columns remain."
                if cleaning_mode == "cleaned"
                else f"Original data retained: {cleaning_report['cleaned_rows']} rows and "
                f"{cleaning_report['cleaned_columns']} columns."
            ),
        )
        set_pipeline_step(
            "Feature Encoding and Scaling",
            "Running",
            "Preparing feature encoding and scaling before model training.",
        )
        set_pipeline_step(
            "Feature Encoding and Scaling",
            "Completed",
            "Feature encoding and scaling configuration prepared.",
        )

        epochs = current_config['model'].get('hybrid_vae_epochs') or current_config['model'].get('epochs', 50)
        ctgan_epochs = current_config['model'].get('hybrid_ctgan_epochs') or epochs
        set_pipeline_status(
            f"Training Hybrid VAE-CTGAN on {engine.device_name} "
            f"(VAE {epochs} Epochs, CTGAN {ctgan_epochs} Epochs)..."
        )

        progress_state = active_pipeline_state()
        progress_persist = getattr(_pipeline_context, "persist_callback", None)

        def scoped_training_event(event):
            # CTGAN can emit progress from its own monitor thread, so explicitly
            # attach that callback to this job's isolated state.
            with pipeline_state_scope(progress_state, progress_persist):
                handle_training_event(event)

        training_df, validation_df, evaluation_df, target_column = engine.training_validation_test_split(df)
        maximum_sample_count = maximum_synthetic_rows(len(raw_df))
        synthetic_sample_count = (
            maximum_sample_count
            if requested_sample_count is None
            else parse_requested_sample_count(requested_sample_count, required=True)
        )

        # Keep this benchmark boundary identical to the baselines: model fitting,
        # synthetic generation, and writing the generated dataset.
        benchmark_started_at = time.perf_counter()
        memory_monitor = PeakMemoryMonitor().start()
        requested_tstr_features = df.columns if selected_features is None else selected_features
        available_tstr_features = resolve_tstr_feature_columns(
            requested_tstr_features, [column for column in training_df if column != target_column],
        )
        if not available_tstr_features:
            raise ValueError("At least one selected TSTR feature must remain after cleaning.")
        background_config = None
        tuning_cache_path = None
        if current_config.get("model", {}).get("background_full_analysis", False):
            from backend.background_analysis import make_foreground_engine, tuning_key
            background_config = copy.deepcopy(current_config)
            background_config['model']['target_column'] = target_column
            key = tuning_key(training_df, validation_df, background_config, available_tstr_features)
            tuning_cache_path = PROJECT_ROOT / 'models' / 'validation_cache' / (key + '.json')
            engine = make_foreground_engine(
                background_config, tuning_cache_path, device=hybrid_device,
                split_profile=engine.split_profile,
            )

        engine.fit(
            training_df, validation_df=validation_df, progress_callback=scoped_training_event,
            tstr_features=available_tstr_features,
        )
        tuning_training_df, tuning_validation_df = training_df, validation_df
        from src.final_refit import refit_development_pool
        engine, training_df, validation_df = refit_development_pool(
            engine, training_df, validation_df, progress_callback=scoped_training_event,
            tstr_features=available_tstr_features,
        )
        def update_generation_batch(generated, total, batch_index):
            set_pipeline_step(
                "Synthetic Data Generation",
                "Running",
                f"Batch {batch_index}: generated {generated:,} of {total:,} requested rows "
                f"(at most {maximum_sample_count:,} rows per batch, source rows × 5).",
                progress_fraction=generated / total,
            )

        set_pipeline_step("Synthetic Data Generation", "Running", "Generating synthetic rows in 5× batches.")
        synthetic_df = generate_synthetic_in_batches(
            engine,
            synthetic_sample_count,
            maximum_sample_count,
            on_batch=update_generation_batch,
        )
        out_path = write_synthetic_dataset(synthetic_df, synthetic_folder)
        benchmark_elapsed_ms = int((time.perf_counter() - benchmark_started_at) * 1000)
        benchmark_memory_mb = memory_monitor.stop()

        set_pipeline_step("Hybrid VAE-CTGAN Integration", "Completed", "Numerical and categorical features were integrated into VAE latent vectors for CTGAN modeling.")
        set_pipeline_report(
            "data-preprocessing",
            "Data Preprocessing Report",
            "Explains the cleaning operations completed before model generation.",
            (
                "The cleaned dataset was saved separately and used for training and evaluation."
                if cleaning_mode == "cleaned"
                else "The uploaded data was used without dataset-cleaning steps for training and evaluation."
            ),
            cleaning_report,
            objective="Objective 1: Hybrid VAE-CTGAN Implementation",
        )
        set_pipeline_report(
            "feature-encoding-scaling",
            "Feature Encoding and Scaling Report",
            "Explains how raw fields were transformed into model-ready numerical and categorical representations.",
            "Numerical features were scaled and categorical features were one-hot encoded before both were passed through the VAE.",
            {
                "numerical_features": cleaned_validation["numerical_features"],
                "categorical_features": cleaned_validation["categorical_features"],
            },
            objective="Objective 1: Hybrid VAE-CTGAN Implementation",
        )
        
        set_pipeline_status("Generating Synthetic Data & Evaluating Metrics...")

        set_pipeline_step("Synthetic Data Generation", "Completed", f"Generated {len(synthetic_df)} rows to {out_path}.")

        set_pipeline_step("Model Evaluation", "Running", "Calculating full-schema fidelity and diversity metrics, then TSTR with the selected X features.")
        eval_df = evaluate_tstr(
            evaluation_df,
            synthetic_df,
            target_column=target_column,
            tstr_features=available_tstr_features,
            training_reference_df=training_df,
            include_confusion_matrices=True,
        )
        eval_df = use_full_data_fidelity_metrics(eval_df, df, synthetic_df)
        training_eval_df = evaluate_tstr(
            training_df,
            synthetic_df,
            target_column=target_column,
            tstr_features=available_tstr_features,
            training_reference_df=training_df,
        )
        eval_df = add_train_holdout_diagnostics(eval_df, training_eval_df)
        write_csv_with_retry(
            eval_df,
            os.path.join(results_folder, "evaluation_report.csv"),
        )
        save_evaluation_confusion_matrices(
            eval_df, results_folder, out_path,
            real_path=cleaned_real_dataset_path(results_folder),
        )
        eval_dict = dict(zip(eval_df["Metric"], eval_df["Score"]))
        set_pipeline_step("Model Evaluation", "Completed", "Evaluation metrics computed successfully.")
        set_pipeline_report(
            "synthetic-quality",
            "Synthetic Data Quality Report",
            "Summarizes statistical fidelity, diversity, and downstream usefulness of the synthetic data.",
            "Synthetic quality metrics were calculated after generation.",
            eval_dict,
            objective="Objective 2: Hybrid Model Evaluation",
        )
        set_pipeline_report(
            "diversity-nnd",
            "Diversity Report",
            "Uses Nearest Neighbor Distance to check whether synthetic rows are varied and not overly copied from the source dataset.",
            f"Nearest Neighbor Distance: {eval_dict.get('NND (Overfit Check)', 0)}.",
            {"NND (Overfit Check)": eval_dict.get("NND (Overfit Check)")},
            objective="Objective 2.2: Diversity",
        )
        set_pipeline_report(
            "fit-diagnosis",
            "Underfitting and Overfitting Diagnosis",
            "Compares the generated data with training and unseen holdout references to measure generalization.",
            "100% TSTR alone does not mean overfitting. Review prediction gaps, distribution gaps and copying signals separately. Low similarity on both references can indicate underfitting.",
            {
                "Training Similarity (%)": eval_dict.get("Training Similarity (%)"),
                "Statistical Fidelity Gap (%)": eval_dict.get("Statistical Fidelity Gap (%)"),
                "Training TSTR F1-Score (%)": eval_dict.get("Training TSTR F1-Score (%)"),
                "TSTR F1-Score (%)": eval_dict.get("TSTR F1-Score (%)"),
                "TSTR F1 Gap (%)": eval_dict.get("TSTR F1 Gap (%)"),
                "Training NND": eval_dict.get("Training NND"),
                "Holdout NND": eval_dict.get("Holdout NND"),
                "NND Gap": eval_dict.get("NND Gap"),
                "Gower NND Ratio": eval_dict.get("Gower NND Ratio"),
                "Adjusted Exact Copy Rate (%)": eval_dict.get("Adjusted Exact Copy Rate (%)"),
            },
            [
                "Possible overfitting: training TSTR F1 exceeds holdout F1 by at least 10 points, or a fidelity gap is accompanied by copying signals",
                "Memorization review: unusually low Gower NND ratio or excess exact training copies; distance alone does not prove overfitting",
                "GWA-derived targets: detected GWA shortcuts are excluded from main TSTR and TRTR; a separate GWA-assisted result retains the grade-to-class comparison",
                "Possible underfitting: training and holdout similarity are both below 70%",
                "No strong fit problem: holdout performance is acceptable and both gaps are below 10 points",
            ],
            objective="Objective 2.4: Fit and Memorization Diagnostics",
        )
        metric_report_map = {
            "accuracy": ("Accuracy Report", "Measured held-out TSTR accuracy excluding detected target proxies. GWA-assisted comparison and finite-sample lower estimates are in the evaluation CSV.", "TSTR Accuracy (%)"),
            "precision": ("Precision Report", "Measured held-out TSTR precision excluding detected target proxies. GWA-assisted comparison and finite-sample lower estimates are in the evaluation CSV.", "TSTR Precision (%)"),
            "recall": ("Recall Report", "Measured held-out TSTR recall excluding detected target proxies. GWA-assisted comparison and finite-sample lower estimates are in the evaluation CSV.", "TSTR Recall (%)"),
            "f1-score": ("F1-Score Report", "Measured held-out TSTR F1 excluding detected target proxies. GWA-assisted comparison and finite-sample lower estimates are in the evaluation CSV.", "TSTR F1-Score (%)"),
        }
        guide = ["90-100%: Excellent", "80-89%: Very Good", "70-79%: Good", "60-69%: Acceptable but needs improvement", "Below 60%: Poor performance"]
        for report_id, (title, description, metric_key) in metric_report_map.items():
            metric_value = eval_dict.get(metric_key)
            set_pipeline_report(
                report_id,
                title,
                description,
                metric_interpretation(title.replace(" Report", ""), metric_value),
                {metric_key: metric_value},
                guide,
                objective="Objective 2.3: Machine Learning Usability",
            )
        set_pipeline_report(
            "distribution-comparison",
            "Distribution Comparison Report",
            "Compares numerical statistics and categorical distributions between real and synthetic data.",
            f"Numerical mean similarity: {eval_dict.get('Mean Similarity (%)', 0)}%. Population-variance similarity: {eval_dict.get('Population-Variance Similarity (%)', 0)}%. Numerical correlation similarity: {eval_dict.get('Correlation Similarity (%)', 0)}%. Category-distribution similarity: {eval_dict.get('Category-Distribution Similarity (%)', 0)}%. Optional categorical-association similarity: {eval_dict.get('Categorical-Association Similarity (%)', 0)}%.",
            {
                "Mean Similarity (%)": eval_dict.get("Mean Similarity (%)"),
                "Population-Variance Similarity (%)": eval_dict.get("Population-Variance Similarity (%)"),
                "Correlation Similarity (%)": eval_dict.get("Correlation Similarity (%)"),
                "Category-Distribution Similarity (%)": eval_dict.get("Category-Distribution Similarity (%)"),
                "Categorical-Association Similarity (%)": eval_dict.get("Categorical-Association Similarity (%)"),
            },
            objective="Objective 2.1: Statistical Fidelity",
        )
        set_pipeline_report(
            "training-loss",
            "Training Loss Report",
            "Shows VAE loss values captured during training.",
            "VAE loss logs are available in the training log panel.",
            {"vae_history": engine.history[-20:]},
            objective="Objective 1: Hybrid VAE-CTGAN Implementation",
        )
        if getattr(engine, "information_diagnostics", None):
            set_pipeline_report(
                "information-retention",
                "Information Retention Report",
                "Checks reconstruction errors and column relationships before and after calibration.",
                "Lower relationship errors indicate closer associations to the reference. "
                "Generation checks describe the most recent generation batch and the inspected row count.",
                engine.information_diagnostics,
                objective="Objective 2.1: Statistical Fidelity",
            )

        set_pipeline_step("Save Results", "Running", "Saving model artifacts, metrics, and generated dataset.")
        engine.save(models_folder)
        pd.DataFrame(engine.history).to_csv(
            os.path.join(models_folder, "training_history.csv"),
            index=False,
        )
        update_runtime_metrics(
            "Hybrid VAE-CTGAN",
            benchmark_elapsed_ms,
            len(synthetic_df),
            benchmark_memory_mb,
            results_folder=results_folder,
        )
        # Formula use: latency per row = total execution time / generated rows.
        set_pipeline_report(
            "computational-performance",
            "Computational Performance Report",
            "Measures the same fit-generate-write scope used by every model, including combined peak CPU RAM and GPU VRAM increases.",
            f"Execution time: {benchmark_elapsed_ms} ms. Latency: {round(benchmark_elapsed_ms / max(1, len(synthetic_df)), 3)} ms per row. Combined peak CPU and GPU memory increase: {benchmark_memory_mb} MB.",
            {
                "Execution Time (ms)": benchmark_elapsed_ms,
                "Latency (ms)": round(benchmark_elapsed_ms / max(1, len(synthetic_df)), 3),
                "Memory Usage (MB)": benchmark_memory_mb,
            },
            objective="Objective 2.4: Computational Performance",
        )
        if current_config.get("model", {}).get("automatic_baseline_comparison", False) and background_config is None:
            comparison_config = copy.deepcopy(current_config)
            comparison_config["paths"].update(
                synthetic_data=synthetic_folder, results_dir=results_folder,
            )
            set_pipeline_status("Comparing VAE, GAN and CTGAN on this run's held-out test set...")

            def baseline_progress(model_name):
                set_pipeline_status(f"Baseline comparison: training {model_name}...")
                set_pipeline_step("Save Results", "Running", f"Training {model_name} on the same real training partition before saving the comparison.")

            train_baselines.main(
                comparison_config, training_df=training_df.copy(),
                num_samples=len(synthetic_df), include_gan=True,
                progress_callback=baseline_progress,
            )
            comparison = evaluate_baselines.main(
                comparison_config, training_df=training_df, evaluation_df=evaluation_df,
                target_column=target_column, tstr_features=available_tstr_features,
                include_gan=True,
            )
            set_pipeline_report(
                "automatic-baseline-comparison", "VAE / GAN / CTGAN / Hybrid Comparison",
                "All models use the same real training partition, final test rows, prediction features and synthetic sample count.",
                "Final test scores are reported only; they do not select the hybrid settings.",
                comparison, objective="Objective 3: Baseline Comparison",
            )
            add_pipeline_log("VAE, GAN, CTGAN and hybrid comparison results saved.", step_name="Save Results")

        if background_config is not None:
            from backend.background_analysis import launch
            try:
                launch(background_config, training_df, validation_df, evaluation_df, synthetic_df,
                       target_column, available_tstr_features, results_folder, tuning_cache_path,
                       tuning_training=tuning_training_df, tuning_validation=tuning_validation_df)
                add_pipeline_log("Data is ready. Full tuning and baseline comparison continue in the background; selected settings apply to the next matching run.", step_name="Save Results")
            except Exception as background_error:
                add_pipeline_log(f"Data is ready, but background analysis could not start: {background_error}", step_name="Save Results")

        set_pipeline_step("Save Results", "Completed", "Model artifacts, runtime metrics, and reports saved.")
        
        with pipeline_lock:
            active_pipeline_state()["results_ready"] = True
        persist_active_pipeline_state()
        set_pipeline_status("Generation complete. Results are ready.", progress=100)
            
    except Exception as e:
        print(f"GENERATION FAILED: {e}")
        import traceback
        traceback.print_exc()
        with pipeline_lock:
            state = active_pipeline_state()
            active_models = [
                name
                for name, model_state in state.get("model_activity", {}).items()
                if model_state.get("status") == "Training"
            ]
        for model_name in active_models:
            update_model_activity(
                model_name,
                status="Failed",
                message="Training stopped before completion. Check the run activity log for details.",
            )
        with pipeline_lock:
            state = active_pipeline_state()
            running_steps = [step for step in state.get("steps", []) if step.get("status") == "Running"]
        for step in running_steps:
            set_pipeline_step(step["name"], "Failed", str(e))
        set_pipeline_status(f"Error: {str(e)}", progress=0)
        if raise_errors:
            raise
    finally:
        if memory_monitor is not None:
            memory_monitor.stop()
        if release_admin_slot:
            with pipeline_lock:
                is_training = False


def run_pretrained_evaluation_pipeline(
    synthetic_folder,
    results_folder,
    *,
    field_roles=None,
    target_column_override=None,
    selected_features=None,
    template_id=None,
    requested_sample_count=None,
    expose_real_preview=False,
    release_admin_slot=False,
    raise_errors=False,
):
    global is_training
    start_time = time.time()
    memory_monitor = PeakMemoryMonitor().start()
    try:
        current_config = load_project_config(PROJECT_ROOT)
        bundle = resolve_pretrained_evaluation_bundle(current_config, template_id=template_id)
        set_global_seed(get_config_seed(current_config))
        engine = HybridNeuralEngine(
            current_config,
            device=current_config.get("model", {}).get("hybrid_device", "auto"),
        )
        for name in PIPELINE_STEP_NAMES:
            if name not in {"Synthetic Data Generation", "Model Evaluation", "Save Results"}:
                set_pipeline_step(name, "Completed", "Not required for the read-only pretrained workflow.")
        with pipeline_lock:
            state = active_pipeline_state()
            state["operation"] = "pretrained_evaluation"
            state["model_activity"] = {
                "vae": {"status": "Loading", "message": "Loading the server-owned pretrained VAE."},
                "ctgan": {"status": "Loading", "message": "Loading the server-owned pretrained CTGAN."},
            }
        persist_active_pipeline_state()
        set_pipeline_status("Loading the pretrained model bundle...")
        engine.load(bundle["model_dir"])
        update_model_activity("vae", status="Complete", message="Pretrained VAE loaded; no retraining was performed.")
        update_model_activity("ctgan", status="Complete", message="Pretrained CTGAN loaded; no retraining was performed.")

        test_df = pd.read_csv(bundle["test_path"])
        if engine.original_columns and list(test_df.columns) != list(engine.original_columns):
            raise ValueError("The hidden test schema does not match the pretrained model schema.")
        target_column = (
            target_column_override
            or bundle.get("target_column")
            or engine.calibration_profile.get("target_column")
        )
        if not target_column or target_column not in test_df.columns:
            raise ValueError("A valid pretrained evaluation target is required.")
        if selected_features is None:
            selected_features = [
                str(column) for column in test_df.columns if str(column) != target_column
            ]
        selected_features = list(dict.fromkeys(str(column) for column in selected_features))
        available_features = {
            str(column) for column in test_df.columns if str(column) != target_column
        }
        if not selected_features or any(
            column not in available_features for column in selected_features
        ):
            raise ValueError("At least one valid non-target feature is required.")
        training_reference_df = pd.read_csv(bundle["training_path"])
        engine.reconcile_numeric_types(training_reference_df)
        training_row_count = len(training_reference_df)
        maximum_sample_count = maximum_synthetic_rows(training_row_count)
        configured_count = bundle.get("synthetic_sample_count")
        if requested_sample_count is not None:
            sample_count = parse_requested_sample_count(requested_sample_count, required=True)
        elif configured_count is not None:
            sample_count = min(maximum_sample_count, max(1, int(configured_count)))
        else:
            sample_count = min(
                maximum_sample_count,
                len(test_df) * bundle["synthetic_sample_multiplier"],
            )
        def update_generation_batch(generated, total, batch_index):
            set_pipeline_step(
                "Synthetic Data Generation",
                "Running",
                f"Batch {batch_index}: generated {generated:,} of {total:,} requested rows "
                f"(at most {maximum_sample_count:,} rows per batch, training rows × 5).",
                progress_fraction=generated / total,
            )

        set_pipeline_step("Synthetic Data Generation", "Running", "Generating rows in 5× batches from the loaded model without retraining.")
        full_synthetic_df = generate_synthetic_in_batches(
            engine,
            sample_count,
            maximum_sample_count,
            on_batch=update_generation_batch,
        )
        output_columns = selected_features + [target_column]
        missing_output_columns = [column for column in output_columns if column not in full_synthetic_df.columns]
        if missing_output_columns:
            raise ValueError("The generated dataset is missing selected output fields.")
        # No-data templates generate from the full pretrained model, then retain
        # only checked X fields and the required target in the downloadable CSV.
        synthetic_df = full_synthetic_df.loc[:, output_columns].copy()
        write_synthetic_dataset(synthetic_df, synthetic_folder)
        set_pipeline_step("Synthetic Data Generation", "Completed", f"Generated {len(synthetic_df)} rows with the selected output fields.")
        set_pipeline_step("Model Evaluation", "Running", "Running live TSTR against the private real holdout.")
        evaluation_test_df = test_df.loc[:, output_columns].copy()
        evaluation_synthetic_df = synthetic_df.copy()
        evaluation_training_df = training_reference_df.loc[:, output_columns].copy()
        categorical_fields = None
        if field_roles:
            prepared_test_df, _ = apply_column_roles(test_df, field_roles)
            prepared_synthetic_df, _ = apply_column_roles(full_synthetic_df, field_roles)
            prepared_training_df, _ = apply_column_roles(training_reference_df, field_roles)
            evaluation_test_df = prepared_test_df.loc[:, output_columns].copy()
            evaluation_synthetic_df = prepared_synthetic_df.loc[:, output_columns].copy()
            evaluation_training_df = prepared_training_df.loc[:, output_columns].copy()
            categorical_fields = [
                column
                for column, role in field_roles.items()
                if column in output_columns and role in {"categorical", "ordinal"}
            ]
        if list(evaluation_test_df.columns) != list(evaluation_synthetic_df.columns):
            raise EvaluationArtifactSchemaMismatch(
                "The pretrained real and synthetic schemas do not match."
            )
        persist_pretrained_preview_holdout(
            evaluation_test_df,
            results_folder,
            enabled=expose_real_preview,
        )
        evaluation = evaluate_tstr(
            evaluation_test_df,
            evaluation_synthetic_df,
            target_column=target_column,
            categoricals=categorical_fields,
            tstr_features=selected_features,
            training_reference_df=evaluation_training_df,
            include_confusion_matrices=True,
        )
        full_real_reference = pd.concat(
            [evaluation_training_df, evaluation_test_df], ignore_index=True
        )
        evaluation = use_full_data_fidelity_metrics(
            evaluation, full_real_reference, evaluation_synthetic_df
        )
        training_evaluation = evaluate_tstr(
            evaluation_training_df,
            evaluation_synthetic_df,
            target_column=target_column,
            categoricals=categorical_fields,
            tstr_features=selected_features,
            training_reference_df=evaluation_training_df,
        )
        evaluation = add_train_holdout_diagnostics(evaluation, training_evaluation)
        write_csv_with_retry(
            evaluation,
            os.path.join(results_folder, "evaluation_report.csv"),
        )
        save_evaluation_confusion_matrices(
            evaluation, results_folder, get_latest_synthetic_path(synthetic_folder),
            real_path=cleaned_real_dataset_path(results_folder) if expose_real_preview else None,
        )
        metrics = dict(zip(evaluation["Metric"], evaluation["Score"]))
        set_pipeline_step("Model Evaluation", "Completed", "Live TSTR and aggregate quality metrics completed.")
        set_pipeline_report(
            "pretrained-live-evaluation",
            "Pretrained Live Evaluation",
            "The classifier was trained on newly generated synthetic rows and tested on a private real holdout.",
            f"Measured live holdout TSTR accuracy: {metrics.get('TSTR Accuracy (%)', 0):.2f}%.",
            metrics,
            objective="Paraan 1: Pretrained Model Live Testing",
        )
        set_pipeline_step("Save Results", "Running", "Saving synthetic output and aggregate metrics only.")
        elapsed_ms = int((time.time() - start_time) * 1000)
        memory_usage = memory_monitor.stop()
        update_runtime_metrics("Pretrained Hybrid VAE-CTGAN", elapsed_ms, len(synthetic_df), memory_usage, results_folder=results_folder)
        set_pipeline_step("Save Results", "Completed", "Outputs saved; model and holdout remained read-only.")
        with pipeline_lock:
            active_pipeline_state()["results_ready"] = True
        persist_active_pipeline_state()
        set_pipeline_status("Pretrained generation and live evaluation complete.", progress=100)
    except Exception:
        logging.exception("Pretrained generation and evaluation failed")
        set_pipeline_status("Error: Pretrained generation and evaluation failed.", progress=0)
        if raise_errors:
            raise
    finally:
        memory_monitor.stop()
        if release_admin_slot:
            with pipeline_lock:
                is_training = False


def run_composite_generation_pipeline(
    synthetic_folder,
    results_folder,
    *,
    validation,
    release_admin_slot=False,
    raise_errors=False,
):
    """Combine generated bundles with matched or independent donor rows.

    TSTR is deliberately unavailable: no real holdout has all cross-source X
    fields alongside the chosen target.
    """
    global is_training
    start_time = time.time()
    memory_monitor = PeakMemoryMonitor().start()
    try:
        current_config = load_project_config(PROJECT_ROOT)
        plan = plan_composition(
            available_pretrained_summaries(),
            validation["base_template_id"],
            validation["selected_fields"],
        )
        bundles, training = load_composition_training(plan, current_config)
        bridge_validation = validate_composition_sources(plan, training)
        allow_independent = validation.get("allow_independent", False)
        if not allow_independent:
            independent = [
                plan["source_names"][source_id]
                for source_id, details in bridge_validation.items()
                if details["relationship_status"] == "independent_sampling"
            ]
            if independent:
                raise ValueError(
                    "Cannot join these datasets reliably: " + ", ".join(independent) +
                    ". Choose compatible sources or explicitly allow independent sampling."
                )
        sample_count = parse_requested_sample_count(
            validation["requested_sample_count"], required=True
        )
        set_global_seed(get_config_seed(current_config))
        matching_rng = np.random.default_rng(get_config_seed(current_config))
        for name in PIPELINE_STEP_NAMES:
            if name not in {"Synthetic Data Generation", "Model Evaluation", "Save Results"}:
                set_pipeline_step(name, "Completed", "Not required for pretrained generation.")
        with pipeline_lock:
            active_pipeline_state()["operation"] = "composite_pretrained"
        persist_active_pipeline_state()
        set_pipeline_step(
            "Synthetic Data Generation", "Running",
            "Generating source datasets and combining selected fields.",
        )
        source_ids = [plan["base_template_id"], *plan["bridges"]]
        generated = {}
        for position, source_id in enumerate(source_ids, start=1):
            bundle = bundles[source_id]
            engine = HybridNeuralEngine(
                current_config,
                device=current_config.get("model", {}).get("hybrid_device", "auto"),
            )
            engine.load(bundle["model_dir"])
            engine.reconcile_numeric_types(training[source_id])
            training_rows = len(training[source_id])
            generated_rows = (
                sample_count if source_id == plan["base_template_id"]
                else min(max(sample_count * 2, 50), sample_count + 5000)
            )
            generated[source_id] = generate_synthetic_in_batches(
                engine, generated_rows, maximum_synthetic_rows(training_rows)
            )
            set_pipeline_step(
                "Synthetic Data Generation", "Running",
                f"Generated source {position} of {len(source_ids)}: {plan['source_names'][source_id]}.",
                progress_fraction=position / (len(source_ids) + 1),
            )

        base_rows = generated[plan["base_template_id"]]
        output = pd.DataFrame(index=range(sample_count))
        match_details = {}
        for source_id in source_ids:
            source_fields = [
                item["field"] for item in plan["fields"] if item["template_id"] == source_id
            ]
            if not source_fields:
                continue
            missing = [field for field in source_fields if field not in generated[source_id]]
            if missing:
                raise ValueError(f"The generated source is missing: {', '.join(missing)}")
            if source_id == plan["base_template_id"]:
                attached = base_rows[source_fields].reset_index(drop=True)
            else:
                source_check = bridge_validation[source_id]
                if source_check["relationship_status"] == "estimated_from_shared_fields":
                    donor_target = plan["target_bridges"].get(source_id)
                    target_pair = (
                        (plan["target_column"], donor_target)
                        if donor_target and source_check["target_matching_available"]
                        else None
                    )
                    try:
                        attached, match_details[source_id] = match_synthetic_rows(
                            base_rows, generated[source_id], source_check["numeric_anchors"], source_fields,
                            categorical_anchors=source_check["categorical_anchors"],
                            target_pair=target_pair,
                            target_semantic_name=target_semantic(plan["target_column"], plan["category"]),
                            rng=matching_rng,
                        )
                    except ValueError as error:
                        if not allow_independent:
                            raise ValueError(
                                f"Could not match generated rows from {plan['source_names'][source_id]}: "
                                f"{error} Try more rows or another compatible source."
                            ) from error
                        attached, match_details[source_id] = sample_independent_rows(
                            generated[source_id], source_fields, len(base_rows), rng=matching_rng
                        )
                        match_details[source_id]["reason"] = str(error)
                else:
                    if not allow_independent:
                        raise ValueError(
                            f"Cannot join {plan['source_names'][source_id]} reliably: "
                            f"{source_check['reason']}"
                        )
                    attached, match_details[source_id] = sample_independent_rows(
                        generated[source_id], source_fields, len(base_rows), rng=matching_rng
                    )
                    match_details[source_id]["reason"] = source_check["reason"]
            for field in source_fields:
                output_field = next(
                    item["output_field"] for item in plan["fields"]
                    if item["template_id"] == source_id and item["field"] == field
                )
                output[output_field] = attached[field].to_numpy()
        target = plan["target_column"]
        if target not in base_rows:
            raise ValueError("The target is missing from the generated base dataset.")
        output[target] = base_rows[target].to_numpy()
        output = output[[item["output_field"] for item in plan["fields"]] + [target]]
        fidelity = column_fidelity_metrics(output, plan, training)
        write_synthetic_dataset(output, synthetic_folder)
        set_pipeline_step(
            "Synthetic Data Generation", "Completed",
            f"Generated {sample_count:,} rows with {len(plan['fields'])} selected X fields.",
        )

        set_pipeline_step("Model Evaluation", "Running", "Recording relationship limitations.")
        relationship_status = composition_relationship_status(match_details)
        independent_sources = {
            source_id: details["reason"]
            for source_id, details in match_details.items()
            if details["relationship_status"] == "independent_sampling"
        }
        target_relationship_evidence = {}
        for source_id, details in match_details.items():
            if details["relationship_status"] == "independent_sampling":
                evidence = "none"
            elif details.get("target_match_fraction") is not None:
                evidence = "matched_on_equivalent_target"
            else:
                evidence = "shared_fields_only"
            target_relationship_evidence[source_id] = evidence
        unverified_target_fields = [
            item["output_field"] for item in plan["fields"]
            if item["template_id"] != plan["base_template_id"]
            and target_relationship_evidence[item["template_id"]] != "matched_on_equivalent_target"
        ]
        report = {
            "method": "shared-field matching where possible; whole-row independent sampling otherwise",
            "relationship_status": relationship_status,
            "target_source": plan["base_template_id"],
            "outcome_dataset_type": plan["topic"],
            "source_dataset_types": plan["source_topics"],
            "source_domains": plan["source_categories"],
            "selected_fields": plan["fields"],
            "source_names": plan["source_names"],
            "bridges": plan["bridges"],
            "categorical_bridges": plan["categorical_bridges"],
            "target_bridges": plan["target_bridges"],
            "bridge_validation": bridge_validation,
            "match_details": match_details,
            "independent_sources": independent_sources,
            "target_relationship_evidence": target_relationship_evidence,
            "unverified_target_fields": unverified_target_fields,
            "column_fidelity": fidelity,
            "tstr_available": False,
            "tstr_reason": (
                "No private real holdout contains every selected cross-dataset field "
                "and the target together."
            ),
            "limitation": (
                "Matched source relationships are estimates from shared fields, not observed "
                "links between real records. Independently sampled sources have no inferred "
                "relationship to the outcome or other sources. Fields listed in "
                "unverified_target_fields have no measured relationship to the chosen outcome. "
                "Column fidelity measures marginal distributions, not cross-source relationships."
            ),
        }
        os.makedirs(results_folder, exist_ok=True)
        with open(os.path.join(results_folder, "composition_report.json"), "w", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
        matched_distances = [
            detail["mean_standardized_match_distance"] for detail in match_details.values()
            if "mean_standardized_match_distance" in detail
        ]
        mean_distance = round(float(np.mean(matched_distances)), 4) if matched_distances else "N/A"
        summary_rows = [
            {"Metric": "Generated Rows", "Score": sample_count},
            {"Metric": "Source Datasets", "Score": len(source_ids)},
            {"Metric": "Matched Sources", "Score": len(match_details) - len(independent_sources)},
            {"Metric": "Independent Sources", "Score": len(independent_sources)},
            {"Metric": "Fields Without Verified Outcome Relationship", "Score": len(unverified_target_fields)},
            {"Metric": "Mean Anchor Match Distance", "Score": mean_distance},
        ]
        summary_rows.extend({
            "Metric": f"{item['field']} · {item['measure']} (lower is better)",
            "Score": item["distance"],
        } for item in fidelity)
        pd.DataFrame(summary_rows).to_csv(
            os.path.join(results_folder, "evaluation_report.csv"), index=False
        )
        set_pipeline_report(
            "cross-dataset-relationships",
            "Cross-Dataset Relationship Report",
            "Selected source fields were combined; each source records whether rows were matched or sampled independently.",
            report["limitation"],
            report,
            objective="Combined Pretrained Generation",
        )
        set_pipeline_step(
            "Model Evaluation", "Completed",
            "Combination methods recorded. Full TSTR is unavailable for cross-dataset fields.",
        )
        set_pipeline_step("Save Results", "Running", "Saving the combined CSV and provenance report.")
        elapsed_ms = int((time.time() - start_time) * 1000)
        update_runtime_metrics(
            "Combined Pretrained Hybrid VAE-CTGAN", elapsed_ms, sample_count,
            memory_monitor.stop(), results_folder=results_folder,
        )
        set_pipeline_step("Save Results", "Completed", "Combined output saved.")
        with pipeline_lock:
            active_pipeline_state()["results_ready"] = True
        persist_active_pipeline_state()
        set_pipeline_status("Combined generation complete. Relationship limits are recorded in the report.", progress=100)
    except Exception as error:
        logging.exception("Combined pretrained generation failed")
        message = str(error) if isinstance(error, ValueError) and str(error).startswith((
            "Could not match generated rows", "Cannot join these datasets", "Cannot join "
        )) else "Combined pretrained generation failed."
        set_pipeline_status(f"Error: {message}", progress=0)
        if raise_errors:
            raise
    finally:
        memory_monitor.stop()
        if release_admin_slot:
            with pipeline_lock:
                is_training = False


_job_worker_start_lock = threading.Lock()
_job_worker_wakeup = threading.Event()
_job_worker_thread = None


def ensure_job_worker_started():
    global _job_worker_thread
    if _job_worker_thread is not None and _job_worker_thread.is_alive():
        _job_worker_wakeup.set()
        return
    with _job_worker_start_lock:
        if _job_worker_thread is None or not _job_worker_thread.is_alive():
            _job_worker_thread = threading.Thread(
                target=job_worker_loop,
                name="synthetic-job-worker",
                daemon=True,
            )
            _job_worker_thread.start()
    _job_worker_wakeup.set()


def job_worker_loop():
    worker_id = f"{socket.gethostname()}-{os.getpid()}-{secrets.token_hex(4)}"
    poll_seconds = max(0.25, float(job_config.get("worker_poll_seconds", 2)))
    retention_seconds = max(1, int(job_config.get("retention_hours", 72))) * 3600
    cleanup_interval = max(300, int(job_config.get("cleanup_interval_seconds", 3600)))
    next_cleanup = 0.0

    while True:
        try:
            if time.time() >= next_cleanup:
                job_store.purge_expired(retention_seconds)
                next_cleanup = time.time() + cleanup_interval

            with pipeline_lock:
                if is_training:
                    job = None
                else:
                    job = job_store.claim_next(worker_id)
            if job is None:
                _job_worker_wakeup.wait(poll_seconds)
                _job_worker_wakeup.clear()
                continue

            job_id = job["id"]
            paths = job_store.prepare_job_directories(job_id)
            state = create_pipeline_state("Starting generation worker...")
            persist = lambda snapshot, current_job_id=job_id: job_store.write_state(
                current_job_id, snapshot
            )
            job_type = job.get("validation", {}).get("job_type")
            is_pretrained_job = job_type in {"pretrained_evaluation", "composite_pretrained"}
            if is_pretrained_job:
                state["operation"] = job_type
                state["dataset_validation"] = job["validation"]
                persist(state)
            else:
                initialize_uploaded_pipeline_state(
                    state,
                    "Starting generation worker...",
                    job["original_filename"],
                    job["validation"],
                    persist,
                )

            heartbeat_stop = threading.Event()

            def renew_lease():
                heartbeat_interval = max(5.0, job_store.lease_seconds / 3)
                while not heartbeat_stop.wait(heartbeat_interval):
                    if not job_store.heartbeat(job_id, worker_id):
                        return

            heartbeat_thread = threading.Thread(
                target=renew_lease,
                name=f"job-heartbeat-{job_id[:8]}",
                daemon=True,
            )
            heartbeat_thread.start()

            try:
                with pipeline_state_scope(state, persist):
                    if job_type == "composite_pretrained":
                        run_composite_generation_pipeline(
                            paths["synthetic_folder"],
                            paths["results_folder"],
                            validation=job.get("validation", {}),
                            raise_errors=True,
                        )
                    elif is_pretrained_job:
                        validation = job.get("validation", {})
                        run_pretrained_evaluation_pipeline(
                            paths["synthetic_folder"],
                            paths["results_folder"],
                            field_roles=validation.get("field_roles"),
                            target_column_override=validation.get("target_column"),
                            selected_features=validation.get("selected_features"),
                            template_id=validation.get("template_id"),
                            requested_sample_count=validation.get("requested_sample_count"),
                            expose_real_preview=False,
                            raise_errors=True,
                        )
                    else:
                        run_background_pipeline(
                            paths["input_path"],
                            paths["synthetic_folder"],
                            paths["results_folder"],
                            paths["models_folder"],
                            requested_sample_count=job.get("validation", {}).get("requested_sample_count"),
                            release_admin_slot=False,
                            raise_errors=True,
                        )
                    archive_path = archive_completed_job(job, paths)
                    state["dataset_archive_path"] = archive_path
                    persist(state)
                job_store.finish(job_id, worker_id, "completed")
            except Exception as error:
                public_error = "Pretrained generation and evaluation failed." if is_pretrained_job else str(error)
                if job_type == "composite_pretrained" and isinstance(error, ValueError) and str(error).startswith((
                    "Could not match generated rows", "Cannot join these datasets", "Cannot join "
                )):
                    public_error = str(error)
                job_store.finish(job_id, worker_id, "failed", public_error)
            finally:
                heartbeat_stop.set()
                heartbeat_thread.join(timeout=2.0)
                _job_worker_wakeup.set()
        except Exception as error:
            logging.exception("Public generation worker error: %s", error)
            _job_worker_wakeup.wait(poll_seconds)
            _job_worker_wakeup.clear()


@app.before_request
def wake_public_job_worker():
    # This also resumes queued work after a process restart as soon as the
    # deployed service receives its first health check or browser request.
    ensure_job_worker_started()


def owned_job_or_404(job_id):
    job = job_store.get_owned(job_id, current_owner_id())
    if job is None or job['created_at'] < app.config['RESULTS_STARTED_AT']:
        abort(404, description="Generation job not found.")
    return job


def public_job_snapshot(job):
    state = job_store.read_state(job["id"])
    if not state:
        state = create_pipeline_state("Waiting for the generation worker...")
    position = job_store.queue_position(job["id"])
    if job["status"] == "queued":
        state["status"] = (
            f"Queued for generation (position {position})."
            if position is not None
            else "Queued for generation."
        )
    elif job["status"] == "failed":
        state["status"] = f"Error: {job['error'] or 'Generation failed.'}"
    state["job"] = {
        "id": job["id"],
        "status": job["status"],
        "queue_position": position,
        "original_filename": job["original_filename"],
        "created_at": job["created_at"],
        "started_at": job["started_at"],
        "completed_at": job["completed_at"],
        "error": job["error"],
    }
    return state


@app.route('/api/user/jobs/<job_id>/status', methods=['GET'])
def get_user_job_status(job_id):
    return jsonify(public_job_snapshot(owned_job_or_404(job_id)))


@app.route('/api/user/jobs/<job_id>/download', methods=['GET'])
def download_user_job(job_id):
    job = owned_job_or_404(job_id)
    if job["status"] != "completed":
        return jsonify({"error": "This generation job is not complete yet."}), 409
    paths = job_store.paths(job_id)
    synthetic_path = get_latest_synthetic_path(paths["synthetic_folder"])
    if not os.path.exists(synthetic_path):
        return jsonify({"error": "The generated dataset is no longer available."}), 404
    return send_file(
        synthetic_path,
        as_attachment=True,
        download_name=f"synthetic_dataset_{job_id[:8]}.csv",
    )


@app.errorhandler(404)
def api_not_found(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": getattr(error, "description", "Not found")}), 404
    return error

# =====================================================================
# OBJECTIVE 3: MULTI-MODEL BASELINE COMPARISON ENGINE
# =====================================================================
@app.route('/api/run_baselines', methods=['POST'])
def run_baselines_api():
    global pipeline_state, is_training

    from backend.background_analysis import read_status
    marker = Path(get_scope_paths(False)['results_folder']) / 'background_analysis.json'
    comparison_folder = None
    if marker.exists():
        comparison_folder = Path(json.loads(marker.read_text(encoding='utf-8'))['folder'])
        if read_status(comparison_folder).get('status') == 'running':
            return jsonify({'error': 'The current baseline comparison is still running.'}), 409

    with pipeline_lock:
        if (
            is_training
            or job_store.has_running_job()
            or (0 < pipeline_state.get("progress", 0) < 100)
        ):
            return jsonify({"error": f"System Busy. Active operation: {pipeline_state.get('status')}"}), 409
        is_training = True
        pipeline_state.clear()
        pipeline_state.update(create_pipeline_state("Initializing baseline comparison..."))
        pipeline_state["operation"] = "baseline"
        pipeline_state["progress"] = 10

    # Fork background lifecycle tracking thread for objective metrics
    threading.Thread(target=background_baseline_pipeline, args=(comparison_folder,), daemon=True).start()
    return jsonify({"message": "Baseline benchmarking loop initiated successfully."}), 202

def background_baseline_pipeline(comparison_folder=None):
    global pipeline_state, is_training
    try:
        with pipeline_lock:
            pipeline_state["status"] = "Training Standard VAE, GAN, and CTGAN (This will take a few minutes)..."
            pipeline_state["progress"] = 30

        if comparison_folder is not None:
            # Reuse the saved split, target, and features with the current baseline epochs.
            from backend.background_analysis import run
            model_config = load_project_config(PROJECT_ROOT)['model']
            run(
                comparison_folder, tune=False,
                baseline_epochs=model_config['epochs'],
                baseline_gan_epochs=model_config.get('baseline_gan_epochs'),
                baseline_ctgan_epochs=model_config.get('baseline_ctgan_epochs'),
            )
        else:
            train_baselines.main()
            with pipeline_lock:
                pipeline_state["status"] = "Evaluating all 4 models against the real dataset..."
                pipeline_state["progress"] = 75
            evaluate_baselines.main()
            sync_runtime_metrics_to_dashboard(load_runtime_metrics())

        with pipeline_lock:
            pipeline_state["status"] = "Complete: Base models loaded successfully!"
            pipeline_state["progress"] = 100

    except Exception as e:
        print(f"BASELINE COMPARISON FAILED: {e}")
        import traceback
        traceback.print_exc()
        with pipeline_lock:
            pipeline_state["status"] = f"Baseline Error: {str(e)}"
            pipeline_state["progress"] = 0
    finally:
        with pipeline_lock:
            is_training = False
        

@app.route('/api/dashboard-data', methods=['GET'])
@app.route('/api/user/dashboard-data', methods=['GET'])
def get_dashboard_data():
    """Serves the final nested matrix tracking baseline vs hybrid performance metrics."""
    try:
        scope_paths = get_scope_paths(is_user_api_request())
        results_folder = scope_paths["results_folder"]
        background_marker = Path(results_folder) / 'background_analysis.json'
        if background_marker.exists():
            background = json.loads(background_marker.read_text(encoding='utf-8'))
            folder = Path(background['folder'])
            from backend.background_analysis import read_status
            status = read_status(folder)
            if status['status'] != 'completed' and not status.get('comparison_ready'):
                return jsonify(status), 202 if status['status'] == 'running' else 500
            results_folder = str(folder)
        report_path = os.path.join(results_folder, "dashboard_data.json")
        if not os.path.exists(report_path):
            return jsonify({"error": "No baseline comparison is available for this run."}), 404

        with open(report_path, 'r') as f:
            dashboard_json = json.load(f)
        dashboard_json = _override_hybrid_metrics_from_evaluation(
            dashboard_json,
            results_folder,
        )
        return jsonify(make_json_safe(dashboard_json))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


def _override_hybrid_metrics_from_evaluation(dashboard_json, results_folder):
    """Keep the hybrid comparison row aligned with the holdout-based evaluation report."""
    report_path = os.path.join(results_folder, "evaluation_report.csv")
    if not os.path.exists(report_path):
        return dashboard_json
    try:
        eval_df = pd.read_csv(report_path)
        eval_dict = dict(zip(eval_df["Metric"], eval_df["Score"]))
    except Exception:
        return dashboard_json

    section_map = {
        "Statistical fidelity": {
            "Mean": "Mean Similarity (%)",
            "Population Variance": "Population-Variance Similarity (%)",
            "Correlation": "Correlation Similarity (%)",
            "Category Distribution": "Category-Distribution Similarity (%)",
            "Categorical Association": "Categorical-Association Similarity (%)",
        },
        "Diversity": {"Nearest Neighbor Distance": "NND (Overfit Check)"},
        "Usability": {
            "Accuracy": "TSTR Accuracy (%)",
            "Precision": "TSTR Precision (%)",
            "Recall": "TSTR Recall (%)",
            "F1-score": "TSTR F1-Score (%)",
        },
    }
    for section, field_map in section_map.items():
        entries = dashboard_json.get(section, {}).get("data", [])
        entry = next(
            (item for item in entries if item.get("model") == "Hybrid VAE-CTGAN"),
            None,
        )
        if entry is None:
            continue
        if section == "Usability" and "TSTR Available" in eval_dict:
            entry["Available"] = bool(eval_dict["TSTR Available"])
            status_rows = eval_df.loc[eval_df["Metric"] == "TSTR Available", "Details"] if "Details" in eval_df else pd.Series(dtype=str)
            entry["Reason"] = str(status_rows.iloc[0]) if not status_rows.empty and pd.notna(status_rows.iloc[0]) else ""
        for field, report_key in field_map.items():
            if report_key not in eval_dict:
                continue
            value = float(eval_dict[report_key])
            if not np.isfinite(value):
                entry[field] = None
                continue
            entry[field] = (
                round(value, 4) if section == "Diversity" else
                value / 100 if section == "Usability" else round(value / 100, 3)
            )
    return dashboard_json

# =====================================================================
# UI ANALYTICAL METRICS PREVIEW ENDPOINTS
# =====================================================================
@app.route('/api/distributions', methods=['GET'])
@app.route('/api/user/distributions', methods=['GET'])
def get_distributions():
    try:
        scope_paths = get_scope_paths(is_user_api_request())
        if scope_paths.get("private_holdout"):
            return jsonify({"error": "Detailed private holdout data is not exposed."}), 403
        real_df, synth_df = load_matching_evaluation_frames(scope_paths)

        num_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_details = categorical_fidelity_details(real_df, synth_df)

        # Formula use: dashboard distribution cards compare real and synthetic
        # column means and variances for the first numeric columns.
        return jsonify({
            "labels": num_cols,
            "real_mean": [round(real_df[col].mean(), 4) for col in num_cols],
            "synth_mean": [round(synth_df[col].mean(), 4) for col in num_cols],
            "real_var": [round(real_df[col].var(ddof=0), 4) for col in num_cols],
            "synth_var": [round(synth_df[col].var(ddof=0), 4) for col in num_cols],
            **categorical_details,
        })
    except EvaluationArtifactSchemaMismatch as e:
        return jsonify({"error": str(e)}), 409
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/correlations', methods=['GET'])
@app.route('/api/user/correlations', methods=['GET'])
def get_correlations():
    try:
        scope_paths = get_scope_paths(is_user_api_request())
        if scope_paths.get("private_holdout"):
            return jsonify({"error": "Detailed private holdout data is not exposed."}), 403
        real_df, synth_df = load_matching_evaluation_frames(scope_paths)
        num_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()
        if len(num_cols) < 2: return jsonify({"labels": ["N/A"], "differences": [0]})

        # Formula use: correlation matrices show relationships between every
        # pair of numeric columns in the real and synthetic datasets.
        r_corr = real_df[num_cols].corr().fillna(0)
        s_corr = synth_df[num_cols].corr().fillna(0)

        labels, differences, pairs_plotted = [], [], 0
        for i in range(len(num_cols)):
            for j in range(i+1, len(num_cols)):
                if pairs_plotted >= 5: break
                labels.append(f"{num_cols[i][:3]}-{num_cols[j][:3]}")
                real_correlation = cast(float, r_corr.iloc[i, j])
                synthetic_correlation = cast(float, s_corr.iloc[i, j])
                # Formula use: absolute difference shows how far one synthetic
                # relationship is from the matching real relationship.
                differences.append(round(abs(real_correlation - synthetic_correlation), 4))
                pairs_plotted += 1

        return jsonify({"labels": labels, "differences": differences})
    except EvaluationArtifactSchemaMismatch as e:
        return jsonify({"error": str(e)}), 409
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/metrics', methods=['GET'])
@app.route('/api/user/metrics', methods=['GET'])
def get_metrics():
    try:
        scope_paths = get_scope_paths(is_user_api_request())
        report_path = scope_paths["report_path"]
        if not os.path.exists(report_path):
            return jsonify({"error": "No report found"}), 404

        if not scope_paths.get("private_holdout"):
            load_matching_evaluation_frames(scope_paths)

        if scope_paths.get("validation", {}).get("job_type") == "composite_pretrained":
            df = pd.read_csv(report_path)
        elif active_pipeline_state().get("operation") == "composite_pretrained" and not is_user_api_request():
            df = pd.read_csv(report_path)
        else:
            df = upgrade_fit_diagnostic_report(scope_paths)
        metrics_dict = dict(zip(df['Metric'], df['Score']))
        if "Details" in df.columns:
            for count_metric, feature_metric in (
                ("TSTR Excluded Target Proxy Count", "TSTR Excluded Target Proxy Features"),
                ("TSTR Included GWA Feature Count", "TSTR Included GWA Features"),
                ("TSTR Included Target Proxy Count", "TSTR Included Target Proxy Features"),
                ("GWA-Assisted Target Proxy Count", "GWA-Assisted Target Proxy Features"),
            ):
                proxy_rows = df.loc[df["Metric"] == count_metric, "Details"]
                if not proxy_rows.empty and pd.notna(proxy_rows.iloc[0]):
                    metrics_dict[feature_metric] = str(proxy_rows.iloc[0])
            status_rows = df.loc[df["Metric"] == "TSTR Available", "Details"]
            if not status_rows.empty and pd.notna(status_rows.iloc[0]):
                metrics_dict["TSTR Unavailable Reason"] = str(status_rows.iloc[0])
        return jsonify(make_json_safe(metrics_dict))
    except EvaluationArtifactSchemaMismatch as e:
        return jsonify({"error": str(e)}), 409
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/confusion-matrices', methods=['GET'])
@app.route('/api/user/confusion-matrices', methods=['GET'])
def get_confusion_matrices():
    try:
        scope_paths = get_scope_paths(is_user_api_request())
        matrix_path = Path(scope_paths["results_folder"]) / "matrix" / "confusion_matrices.json"
        if not matrix_path.exists():
            report_path = scope_paths.get("report_path")
            if report_path and os.path.exists(report_path):
                report = pd.read_csv(report_path)
                status = report.loc[report["Metric"] == "TSTR Available"]
                if not status.empty and status.iloc[0]["Score"] == 0:
                    reason = status.iloc[0].get("Details")
                    return jsonify({
                        "available": False,
                        "reason": str(reason) if pd.notna(reason) else "No valid classification evaluation is available.",
                    })
            return jsonify({
                "available": False,
                "reason": "Generate a dataset to calculate real (TRTR) and synthetic (TSTR) confusion matrices.",
            })
        if not scope_paths.get("private_holdout"):
            load_matching_evaluation_frames(scope_paths)
        with open(matrix_path, encoding="utf-8") as source:
            payload = json.load(source)
        digests = payload.pop("source_digests", {})
        if not {"synthetic_path", "report_path"}.issubset(digests) or any(
            not scope_paths.get(key) or not os.path.exists(scope_paths[key])
            or evaluation_file_digest(scope_paths[key]) != digest
            for key, digest in digests.items()
        ):
            return jsonify({
                "available": False,
                "reason": "Evaluation data changed. Generate again to refresh the confusion matrices.",
            })
        return jsonify(payload)
    except EvaluationArtifactSchemaMismatch as error:
        return jsonify({"error": str(error)}), 409
    except (OSError, ValueError) as error:
        return jsonify({"error": str(error)}), 404


@app.route('/api/preview', methods=['GET'])
@app.route('/api/user/preview', methods=['GET'])
def get_preview():
    try:
        scope_paths = get_scope_paths(is_user_api_request())
        synth_df = pd.read_csv(scope_paths["synthetic_path"])
        synth_preview = synth_df.head(5)
        if scope_paths.get("private_holdout"):
            return jsonify({
                "real": None,
                "synthetic": {
                    "columns": synth_preview.columns.tolist(),
                    "rows": synth_preview.values.tolist(),
                    "total_rows": len(synth_df),
                },
                "columns": synth_preview.columns.tolist(),
                "rows": synth_preview.values.tolist(),
                "total_rows": len(synth_df),
            })
        real_df, synth_df = load_matching_evaluation_frames(scope_paths)
        synth_preview = synth_df.head(5)
        real_preview = real_df.head(5)
        return jsonify({
            "real": {
                "columns": real_preview.columns.tolist(),
                "rows": real_preview.values.tolist(),
                "total_rows": len(real_df)
            },
            "synthetic": {
                "columns": synth_preview.columns.tolist(),
                "rows": synth_preview.values.tolist(),
                "total_rows": len(synth_df)
            },
            "columns": synth_preview.columns.tolist(),
            "rows": synth_preview.values.tolist(),
            "total_rows": len(synth_df)
        })
    except EvaluationArtifactSchemaMismatch as e:
        return jsonify({"error": str(e)}), 409
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/runtime-metrics', methods=['GET'])
@app.route('/api/user/runtime-metrics', methods=['GET'])
def get_runtime_metrics():
    """Serves execution, latency, and memory telemetry for every trained model."""
    results_folder = None
    if is_user_api_request():
        results_folder = get_scope_paths(True)["results_folder"]
    metrics = load_runtime_metrics(results_folder)
    if not metrics:
        return jsonify({"error": "Runtime metrics not found. Generate data or run a baseline comparison first."}), 404
    return jsonify(metrics)

@app.route('/api/download', methods=['GET'])
@app.route('/api/user/download', methods=['GET'])
def download_synthetic_data():
    try:
        scope_paths = get_scope_paths(is_user_api_request())
        synthetic_path = get_latest_synthetic_path(scope_paths["synthetic_folder"])
        return send_file(synthetic_path, as_attachment=True, download_name="synthetic_dataset.csv")
    except Exception as e:
        return jsonify({"error": str(e)}), 404

@app.route('/api/nnd_data', methods=['GET'])
@app.route('/api/user/nnd_data', methods=['GET'])
def get_nnd_data():
    try:
        scope_paths = get_scope_paths(is_user_api_request())
        if scope_paths.get("private_holdout"):
            return jsonify({"error": "Detailed private holdout data is not exposed."}), 403
        real_df, synth_df = load_matching_evaluation_frames(scope_paths)

        num_cols = real_df.select_dtypes(include=[np.number]).columns
        r_num, s_num = real_df[num_cols].fillna(0)[:1000], synth_df[num_cols].fillna(0)[:1000]

        scaler = StandardScaler()
        # Formula use: standardize first so nearest-neighbor distance treats
        # every numeric column fairly, even when units are different.
        r_scaled = scaler.fit_transform(r_num)
        s_scaled = scaler.transform(s_num)

        # Formula use: for each synthetic row, find the closest real row.
        # These distances are used for the overfit/diversity chart.
        distances, _ = NearestNeighbors(n_neighbors=1, algorithm='auto').fit(r_scaled).kneighbors(s_scaled)

        return jsonify({"distances": distances.flatten().tolist()})
    except EvaluationArtifactSchemaMismatch as e:
        return jsonify({"error": str(e)}), 409
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/heatmaps', methods=['GET'])
@app.route('/api/user/heatmaps', methods=['GET'])
def get_heatmaps():
    try:
        scope_paths = get_scope_paths(is_user_api_request())
        if scope_paths.get("private_holdout"):
            return jsonify({"error": "Detailed private holdout data is not exposed."}), 403
        real_df, synth_df = load_matching_evaluation_frames(scope_paths)
        num_cols = real_df.select_dtypes(include=[np.number]).columns.tolist()

        # Formula use: heatmaps display the full real and synthetic numeric
        # correlation matrices side by side.
        r_corr = real_df[num_cols].corr().fillna(0).values.tolist()
        s_corr = synth_df[num_cols].corr().fillna(0).values.tolist()

        return jsonify({
            "features": num_cols,
            "real_matrix": r_corr,
            "synth_matrix": s_corr
        })
    except EvaluationArtifactSchemaMismatch as e:
        return jsonify({"error": str(e)}), 409
    except Exception as e:
        return jsonify({"error": str(e)}), 500

class TqdmLoggingHandler(logging.Handler):
    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)

werkzeug_logger = logging.getLogger('werkzeug')
werkzeug_logger.handlers = []
werkzeug_logger.addHandler(TqdmLoggingHandler())
werkzeug_logger.setLevel(logging.INFO)

if __name__ == "__main__":
    startup_engine = HybridNeuralEngine(
        config, device=config.get("model", {}).get("hybrid_device", "auto"),
    )
    print(f"Backend process: {os.getpid()} | Python: {sys.executable}", flush=True)
    print(f"Backend source: {Path(__file__).resolve()}", flush=True)
    print(f"Hybrid training device: {startup_engine.device_name}", flush=True)
    print_startup_urls()
    app.run(host=config['server']['host'], port=config['server']['port'], debug=False)
