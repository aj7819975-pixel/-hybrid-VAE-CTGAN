"""CTGAN-based tabular synthesizer wrapper.

This module wraps :class:`ctgan.CTGANSynthesizer` with a cleaner interface,
consistent logging, and explicit type annotations so it integrates cleanly
with the rest of the Hybrid VAE-CTGAN pipeline.
"""

from __future__ import annotations

import pandas as pd
from ctgan import CTGANSynthesizer

from src.logger import get_logger


class TabularSynthesizer:
    """Thin wrapper around :class:`~ctgan.CTGANSynthesizer`.

    Hyperparameters are exposed at construction time so they can be driven
    from ``config.yaml`` without touching this class.

    Args:
        epochs: Number of training epochs for the GAN.
        batch_size: Mini-batch size.  Smaller batches introduce noise that
            helps preserve variance in small datasets.
        discriminator_steps: Number of discriminator updates per generator
            step.  Higher values keep the generator learning effectively
            without being overpowered.
    """

    def __init__(
        self,
        epochs: int = 100,
        batch_size: int = 50,
        discriminator_steps: int = 2,
    ) -> None:
        self._logger = get_logger(__name__)
        self.epochs = epochs
        self.batch_size = batch_size
        self.discriminator_steps = discriminator_steps

        self.model = CTGANSynthesizer(
            epochs=self.epochs,
            batch_size=self.batch_size,
            discriminator_steps=self.discriminator_steps,
            verbose=True,
        )

    def train_model(self, data: pd.DataFrame, discrete_columns: list[str]) -> None:
        """Fit the CTGAN on *data*.

        Args:
            data: Training DataFrame.  Columns listed in *discrete_columns*
                are treated as categorical by CTGAN's mode-specific
                normalisation.
            discrete_columns: Names of the columns to treat as discrete
                (categorical / ordinal).
        """
        self._logger.info(
            "Training CTGAN — epochs: %d | batch_size: %d | discriminator_steps: %d",
            self.epochs,
            self.batch_size,
            self.discriminator_steps,
        )
        self.model.fit(data, discrete_columns)
        self._logger.info("CTGAN training complete.")

    def generate_data(self, num_samples: int) -> pd.DataFrame:
        """Generate *num_samples* synthetic rows.

        Args:
            num_samples: Number of rows to sample from the trained generator.

        Returns:
            A :class:`~pandas.DataFrame` with the same columns as the
            training data.
        """
        self._logger.info("Generating %d synthetic rows from CTGAN.", num_samples)
        return self.model.sample(num_samples)
