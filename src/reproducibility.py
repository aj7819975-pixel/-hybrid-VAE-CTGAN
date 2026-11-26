"""Reproducibility helpers for the Hybrid VAE-CTGAN training stack.

Seeding all random generators (Python ``random``, NumPy, PyTorch, and CUDA)
from a single integer ensures that training runs are deterministic across
restarts, which is essential for fair comparisons and debugging.
"""

from __future__ import annotations

import logging
import os
import random

import numpy as np

logger = logging.getLogger(__name__)


def set_global_seed(seed: int | None) -> None:
    """Seed all random generators used by the training stack.

    Seeds ``PYTHONHASHSEED``, Python's built-in ``random``, NumPy, and
    (when available) PyTorch CPU/CUDA generators.  Calling with ``None``
    is a no-op, making it safe to call unconditionally when the seed is
    optional.

    Args:
        seed: The integer seed value, or ``None`` to skip seeding.
    """
    if seed is None:
        return

    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        logger.debug("PyTorch is not installed; skipping torch seed configuration.")


def get_config_seed(config: dict, default: int = 42) -> int:
    """Extract the random seed from the project configuration dictionary.

    Args:
        config: The top-level configuration dict (loaded from ``config.yaml``).
        default: Fallback seed when the key is absent.

    Returns:
        The configured seed, or *default* if the config is empty or the
        key ``model.random_seed`` is not set.
    """
    if not config:
        return default
    return config.get("model", {}).get("random_seed", default)
