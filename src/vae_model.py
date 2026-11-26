"""Variational Autoencoder (VAE) model and loss function.

The VAE encodes numerical and categorical features into a compact latent
representation (``z``).  The decoder reconstructs the original feature
space from latent samples, and the CTGAN operates entirely within that
latent space to produce diverse synthetic records.

Architecture
~~~~~~~~~~~~
- **Encoder**: two fully-connected hidden layers with BatchNorm1d and
  Dropout → mean (``mu``) and log-variance (``logvar``) projections.
  BatchNorm stabilises training and speeds convergence; Dropout prevents
  the encoder from memorising individual training rows.
- **Reparameterisation**: ``z = mu + eps * std`` keeps the gradient
  flowing through the sampling step.
- **Decoder**: mirror of the encoder with BatchNorm on hidden layers;
  outputs raw logits (no sigmoid) because the preprocessor scales
  numerical data to (-3, 3).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAE(nn.Module):
    """Variational Autoencoder for mixed numerical/categorical tabular data.

    Args:
        input_dim: Total width of the input tensor (numerical dims +
            sum of all one-hot category widths).
        latent_dim: Dimensionality of the latent space ``z``.
        hidden_dims: Sizes of the two shared hidden layers used by both
            the encoder and the decoder.
        dropout_rate: Dropout probability applied after each encoder hidden
            layer during training. Set to 0.0 to disable. Values in the
            range 0.05–0.15 work well for tabular VAEs.
        use_batch_norm: Restore False for older checkpoints that were trained
            without BatchNorm. New models use BatchNorm by default.
        condition_dim: Optional class-vector width appended to z at decoding.
            The complete mixed record still enters the encoder.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 16,
        hidden_dims: tuple[int, int] = (256, 128),
        dropout_rate: float = 0.10,
        use_batch_norm: bool = True,
        condition_dim: int = 0,
    ) -> None:
        super().__init__()
        self.condition_dim = int(condition_dim)
        if self.condition_dim < 0:
            raise ValueError("condition_dim must be nonnegative.")

        hidden_1, hidden_2 = int(hidden_dims[0]), int(hidden_dims[1])
        dropout_rate = float(max(0.0, min(0.5, dropout_rate)))

        # Encoder — BatchNorm after each linear layer stabilises activations
        # across batches; Dropout discourages memorisation of training rows.
        self.fc1 = nn.Linear(input_dim, hidden_1)
        self.bn1 = nn.BatchNorm1d(hidden_1) if use_batch_norm else nn.Identity()
        self.drop1 = nn.Dropout(p=dropout_rate)

        self.fc2 = nn.Linear(hidden_1, hidden_2)
        self.bn2 = nn.BatchNorm1d(hidden_2) if use_batch_norm else nn.Identity()
        self.drop2 = nn.Dropout(p=dropout_rate)

        self.fc_mu = nn.Linear(hidden_2, latent_dim)
        self.fc_logvar = nn.Linear(hidden_2, latent_dim)

        # Decoder — BatchNorm on hidden layers; final projection is linear
        # (no sigmoid) because the preprocessor scales numerics to (-3, 3).
        self.fc3 = nn.Linear(latent_dim + self.condition_dim, hidden_2)
        self.bn3 = nn.BatchNorm1d(hidden_2) if use_batch_norm else nn.Identity()

        self.fc4 = nn.Linear(hidden_2, hidden_1)
        self.bn4 = nn.BatchNorm1d(hidden_1) if use_batch_norm else nn.Identity()

        self.fc5 = nn.Linear(hidden_1, input_dim)

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map an input batch to latent mean and log-variance.

        Formula: the encoder predicts ``mu_z`` and ``log(sigma_z^2)`` for
        each row, as described in the Kingma & Welling (2013) VAE paper.
        BatchNorm is applied before the activation; Dropout follows it so
        that normalised activations are dropped, not raw pre-norm values.

        Args:
            x: Input tensor of shape ``(batch, input_dim)``.

        Returns:
            A ``(mu, logvar)`` pair, each of shape ``(batch, latent_dim)``.
        """
        # BatchNorm1d requires batch size > 1; fall back gracefully when
        # a single-row batch arrives (e.g. during generation inference).
        h1 = self.drop1(F.relu(self._normalize(self.bn1, self.fc1(x))))
        h2 = self.drop2(F.relu(self._normalize(self.bn2, self.fc2(h1))))
        return self.fc_mu(h2), self.fc_logvar(h2)

    @staticmethod
    def _normalize(layer, values):
        # The last training batch can contain a single row. Use running
        # statistics then, just as at inference, instead of skipping BatchNorm.
        if isinstance(layer, nn.BatchNorm1d) and layer.training and len(values) == 1:
            return F.batch_norm(values, layer.running_mean, layer.running_var,
                                layer.weight, layer.bias, training=False, eps=layer.eps)
        return layer(values)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample a latent vector using the reparameterisation trick.

        Formula: ``std = exp(0.5 * logvar)``; ``z = mu + eps * std``.
        Using ``eps ~ N(0, I)`` keeps the gradient flowing through the
        sampling step during backpropagation.

        Args:
            mu: Latent mean, shape ``(batch, latent_dim)``.
            logvar: Log-variance, shape ``(batch, latent_dim)``.

        Returns:
            Sampled latent vector ``z`` of shape ``(batch, latent_dim)``.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, condition: torch.Tensor | None = None) -> torch.Tensor:
        """Reconstruct the input space from a latent vector.

        A linear output (no sigmoid) is used because the preprocessor
        scales numerical data to the range (-3, 3) rather than (0, 1).
        BatchNorm is applied on the two hidden decoder layers to keep the
        reconstruction signal well-scaled throughout training.

        Args:
            z: Latent tensor of shape ``(batch, latent_dim)``.
            condition: Class vectors of shape ``(batch, condition_dim)`` when
                conditioning is enabled. Required at training and generation.

        Returns:
            Reconstructed tensor of shape ``(batch, input_dim)``.
        """
        # getattr also supports frozen VAEs inside older pickled CTGAN bundles.
        condition_dim = getattr(self, "condition_dim", 0)
        if condition_dim:
            if condition is None or condition.ndim != 2 or condition.shape != (len(z), condition_dim):
                raise ValueError("Conditional VAE decoding requires one class vector per latent row.")
            z = torch.cat([z, condition.to(device=z.device, dtype=z.dtype)], dim=1)
        elif condition is not None:
            raise ValueError("This VAE was trained without decoder conditioning.")
        h3 = F.relu(self._normalize(self.bn3, self.fc3(z)))
        h4 = F.relu(self._normalize(self.bn4, self.fc4(h3)))
        return self.fc5(h4)

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run a full encode → reparameterise → decode forward pass.

        Args:
            x: Input tensor of shape ``(batch, input_dim)``.

        Returns:
            A ``(reconstruction, mu, logvar)`` triple.
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, condition=condition), mu, logvar


def relationship_loss(recon_x, x, numeric_dim, category_sizes, max_features=256,
                      target_indices=None):
    """Differentiable mixed-feature correlation error, ignoring constant fields."""
    if len(x) < 3 or x.shape[1] < 2:
        return recon_x.sum() * 0.0
    parts = [recon_x[:, :numeric_dim]] if numeric_dim else []
    offset = numeric_dim
    for size in category_sizes:
        parts.append(F.softmax(recon_x[:, offset:offset + size], dim=1))
        offset += size
    if not parts:
        return recon_x.sum() * 0.0
    reconstructed = torch.cat(parts, dim=1)
    # A full one-hot correlation matrix is quadratic in cardinality. Keep a
    # deterministic spread of features and always retain the target anchors.
    maximum = max(2, int(max_features))
    anchors = sorted(set(int(i) for i in (target_indices or []) if 0 <= i < x.shape[1]))
    maximum = max(maximum, len(anchors) + 1)
    if x.shape[1] > maximum:
        remaining = torch.ones(x.shape[1], dtype=torch.bool, device=x.device)
        remaining[anchors] = False
        pool = remaining.nonzero(as_tuple=True)[0]
        positions = torch.linspace(0, len(pool) - 1, maximum - len(anchors), device=x.device).long()
        chosen = torch.cat([pool[positions], torch.tensor(anchors, device=x.device, dtype=torch.long)]).sort().values
    else:
        chosen = torch.arange(x.shape[1], device=x.device)
    reconstructed = reconstructed[:, chosen]
    x = x[:, chosen]
    actual = x.detach() - x.detach().mean(dim=0)
    active = actual.square().sum(dim=0) > 1e-6
    if int(active.sum()) < 2:
        return recon_x.sum() * 0.0
    actual = F.normalize(actual[:, active], dim=0, eps=1e-4)
    predicted = reconstructed[:, active] - reconstructed[:, active].mean(dim=0)
    predicted = F.normalize(predicted, dim=0, eps=1e-4)
    expected_corr = actual.T @ actual
    predicted_corr = predicted.T @ predicted
    mask = ~torch.eye(expected_corr.shape[0], dtype=torch.bool, device=x.device)
    error = (predicted_corr - expected_corr).square()
    general_loss = error[mask].mean()
    if anchors:
        target_mask = torch.isin(chosen[active], torch.tensor(anchors, device=x.device))
        target_pairs = mask & (target_mask[:, None] ^ target_mask[None, :])
        if target_pairs.any():
            return 0.5 * (general_loss + error[target_pairs].mean())
    return general_loss


def vae_loss(
    recon_x: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 0.00001,
    numeric_dim: int | None = None,
    category_sizes: list[int] | None = None,
    categorical_weight: float = 1.0,
    relationship_weight: float = 0.0,
    category_field_weights: list[float] | None = None,
    category_class_weights: list[torch.Tensor | None] | None = None,
    numeric_field_weights: list[float] | None = None,
    relationship_max_features: int = 256,
    relationship_target_indices: list[int] | None = None,
) -> torch.Tensor:
    """Return the total VAE loss (reconstruction + β-weighted KL divergence).

    Numerical fields use mean-squared-error reconstruction loss.
    Categorical fields are represented as consecutive one-hot groups and
    use cross-entropy loss, which treats each group as class logits.

    Formula::

        L = L_recon + beta * KL(q(z|x) || p(z))
        KL = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))

    A lower *beta* lets the VAE prioritise reconstruction accuracy over
    keeping the latent space close to a standard normal distribution.

    Args:
        recon_x: Reconstructed output, shape ``(batch, input_dim)``.
        x: Original input, shape ``(batch, input_dim)``.
        mu: Latent mean from the encoder.
        logvar: Latent log-variance from the encoder.
        beta: Weight applied to the KL divergence term.
        numeric_dim: Number of leading numerical dimensions.  When
            ``None`` and *category_sizes* is empty, pure MSE is used.
        category_sizes: List of one-hot widths for each categorical
            field, in the order they appear after the numerical columns.
        categorical_weight: Scale factor applied to the cross-entropy
            loss for categorical fields.
        relationship_weight: Optional penalty for changes to mixed-feature
            correlations. Zero preserves the previous training objective.
        category_field_weights: Optional per-field reconstruction weights.
        category_class_weights: Optional training-derived class weights per field.
        numeric_field_weights: Optional weights for numerical reconstruction.
        relationship_max_features: Bound the mixed correlation matrix width.
        relationship_target_indices: Encoded target positions to emphasize.

    Returns:
        Scalar loss tensor.
    """
    if numeric_dim is None and not category_sizes:
        reconstruction = F.mse_loss(recon_x, x, reduction="sum")
    else:
        numeric_dim = int(numeric_dim or 0)
        reconstruction = recon_x.new_tensor(0.0)
        if numeric_dim:
            numeric_errors = F.mse_loss(
                recon_x[:, :numeric_dim],
                x[:, :numeric_dim],
                reduction="none",
            )
            if numeric_field_weights:
                numeric_errors = numeric_errors * x.new_tensor(numeric_field_weights)
            reconstruction = reconstruction + numeric_errors.sum()

        offset = numeric_dim
        for index, size in enumerate(category_sizes or []):
            size = int(size)
            logits = recon_x[:, offset : offset + size]
            targets = x[:, offset : offset + size].argmax(dim=1)
            field_weight = category_field_weights[index] if category_field_weights else 1.0
            class_weight = category_class_weights[index] if category_class_weights else None
            reconstruction = reconstruction + float(categorical_weight) * float(field_weight) * F.cross_entropy(
                logits,
                targets,
                weight=class_weight,
                reduction="sum",
            )
            offset += size

    # KL divergence: keeps the latent space smooth and close to N(0, I).
    kl_divergence = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    total = reconstruction + (beta * kl_divergence)
    if relationship_weight > 0:
        numerical_width = x.shape[1] if numeric_dim is None else int(numeric_dim)
        field_count = numerical_width + len(category_sizes or [])
        total = total + float(relationship_weight) * len(x) * max(1, field_count) * relationship_loss(
            recon_x, x, numerical_width, category_sizes or [],
            max_features=relationship_max_features, target_indices=relationship_target_indices,
        )
    return total
