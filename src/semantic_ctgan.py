"""CTGAN conditioning that also teaches the generated latent row its label.

The ordinary conditional loss supervises CTGAN's label output. This additional
loss passes generated latents through a frozen training-fitted VAE decoder, so
the row representation must support that same requested class. No real test
features or classifier predictions are used by this objective.
"""

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F
from ctgan import CTGAN


class SemanticCTGAN(CTGAN):
    def __init__(self, *, vae, target_offset, target_classes, condition_field,
                 semantic_weight=1.0, **kwargs):
        super().__init__(**kwargs)
        if not np.isfinite(semantic_weight) or semantic_weight <= 0:
            raise ValueError("hybrid_semantic_loss_weight must be positive and finite.")
        self.semantic_weight = float(semantic_weight)
        self.semantic_vae = deepcopy(vae).to(self._device).eval()
        self.semantic_vae.requires_grad_(False)
        self.semantic_target_offset = int(target_offset)
        self.semantic_target_classes = [str(label) for label in target_classes]
        self.semantic_condition_field = condition_field
        self._semantic_spans = None
        self._semantic_class_map = None

    def _prepare_semantic_spans(self):
        spans = []
        offset = 0
        for info in self._transformer._column_transform_info_list:
            if info.column_type == "continuous":
                # Mirror CTGAN/RDT's inverse normalization. Mixture probabilities
                # provide a differentiable expectation instead of an argmax mode.
                normalizer = info.transform
                valid = normalizer.valid_component_indicator
                mixture = normalizer._bgm_transformer
                means = mixture.means_.reshape(-1)[valid]
                stds = np.sqrt(mixture.covariances_.reshape(-1)[valid])
                spans.append((offset,
                              torch.as_tensor(means, dtype=torch.float32, device=self._device),
                              torch.as_tensor(stds, dtype=torch.float32, device=self._device)))
            offset += info.output_dimensions
        if len(spans) != self.semantic_vae.fc_mu.out_features:
            raise ValueError("Semantic CTGAN expects one continuous field per VAE latent dimension.")
        indices = {}
        for index, label in enumerate(self.semantic_target_classes):
            identity = self._transformer.convert_column_name_value_to_id(self.semantic_condition_field, label)
            if identity["discrete_column_id"] != 0:
                raise ValueError("Semantic CTGAN supports one target condition column.")
            indices[identity["value_id"]] = index
        if sorted(indices) != list(range(len(indices))):
            raise ValueError("CTGAN and VAE target classes must match.")
        self._semantic_spans = spans
        self._semantic_class_map = torch.tensor(
            [indices[i] for i in range(len(indices))], dtype=torch.long, device=self._device,
        )

    def _semantic_loss(self, data, condition):
        if self._semantic_spans is None:
            self._prepare_semantic_spans()
        latents = []
        for offset, means, stds in self._semantic_spans:
            normalized = torch.tanh(data[:, offset:offset + 1])
            weights = F.softmax(data[:, offset + 1:offset + 1 + len(means)], dim=1)
            latents.append((weights * (normalized * (4.0 * stds) + means)).sum(1))
        labels = self._semantic_class_map[condition.argmax(1)]
        decoder_condition = (F.one_hot(labels, num_classes=len(self.semantic_target_classes)).float()
                             if getattr(self.semantic_vae, "condition_dim", 0) else None)
        decoded = self.semantic_vae.decode(torch.stack(latents, dim=1), condition=decoder_condition)
        target_logits = decoded[:, self.semantic_target_offset:
                                self.semantic_target_offset + len(self.semantic_target_classes)]
        return F.cross_entropy(target_logits, labels)

    def _cond_loss(self, data, c, m):
        return super()._cond_loss(data, c, m) + self.semantic_weight * self._semantic_loss(data, c)

    def set_device(self, device):
        super().set_device(device)
        if hasattr(self, "semantic_vae"):
            self.semantic_vae.to(self._device).eval()
        # Rebuild immutable normalization tensors on the new device. Never
        # cache a differentiable graph across generator updates.
        self._semantic_spans = None
        self._semantic_class_map = None
