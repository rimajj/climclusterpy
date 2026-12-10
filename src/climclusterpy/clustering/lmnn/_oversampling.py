"""Small-class oversampling for the per-cell metric trainers.

Classes with few cells are oversampled with small, physically plausible jitter so that every
class can supply target neighbours inside a training batch. Used by
:func:`~climclusterpy.clustering.lmnn.lowrank.train_local_mahalanobis_lmnn`
(``enable_oversampling=True``, the default).
"""

from __future__ import annotations

import logging

import numpy as np
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class OversamplingDataset(Dataset):
    """
    Dataset that oversamples small classes with ecologically-plausible jittering.

    Small classes (< small_class_threshold samples) are oversampled by a factor
    between 3x and 10x. Jittered copies are created with random perturbations:

    - Temperature features: ±0.5°C
    - Precipitation features: ±5%
    - Radiation features: ±2%
    - Other features: ±3%

    Jittered values are clamped to valid physical ranges.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix, shape (n_samples, n_features)
    y : np.ndarray
        Labels, shape (n_samples,)
    small_class_threshold : int
        Classes with fewer samples are oversampled (default: 20)
    oversample_factor_range : tuple
        Min and max oversample factors (default: (3, 10))
    feature_names : list of str, optional
        Feature names for detecting variable types
    random_state : int
        Random seed (default: 42)

    Notes
    -----
    Oversampling is computed once at initialization. To update, create new instance.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        small_class_threshold: int = 20,
        oversample_factor_range: tuple[int, int] = (3, 10),
        feature_names: list[str] | None = None,
        random_state: int = 42,
    ):
        self.original_X = X
        self.original_y = y
        self.small_class_threshold = small_class_threshold
        self.random_state = random_state
        self.rng = np.random.RandomState(random_state)

        # Analyze class sizes
        unique_classes, class_counts = np.unique(y, return_counts=True)
        self.class_info = dict(zip(unique_classes, class_counts))

        # Identify small classes
        small_classes = [c for c, count in self.class_info.items() if count < small_class_threshold]

        # Identify feature types for appropriate jittering
        self.feature_types = self._identify_feature_types(feature_names, X.shape[1])

        # Build oversampled dataset
        X_oversampled = []
        y_oversampled = []

        for c in unique_classes:
            mask = y == c
            X_c = X[mask]
            y_c = y[mask]
            n_c = X_c.shape[0]

            # Always include originals
            X_oversampled.append(X_c)
            y_oversampled.append(y_c)

            if c in small_classes:
                # Compute oversample factor: more for smaller classes
                factor = int(
                    np.clip(
                        oversample_factor_range[0]
                        + (oversample_factor_range[1] - oversample_factor_range[0])
                        * (1.0 - n_c / small_class_threshold),
                        oversample_factor_range[0],
                        oversample_factor_range[1],
                    )
                )

                # Create jittered copies
                for _ in range(factor - 1):  # -1 because we already have originals
                    X_jittered = self._apply_jittering(X_c)
                    X_oversampled.append(X_jittered)
                    y_oversampled.append(y_c)

                logger.debug(f"Class {c}: {n_c} samples -> {n_c * factor} (factor={factor})")

        self.X = np.vstack(X_oversampled).astype(np.float32)
        self.y = np.hstack(y_oversampled).astype(np.int64)

        logger.debug(f"Oversampling: {len(self.original_y)} -> {len(self.y)} samples")
        logger.debug(f"Small classes oversampled: {len(small_classes)}/{len(unique_classes)}")

    def _identify_feature_types(
        self, feature_names: list[str] | None, n_features: int
    ) -> dict[int, str]:
        """
        Identify feature types (temperature, precipitation, radiation, other).

        Returns dict mapping feature_idx -> type_str
        """
        feature_types = {}

        if feature_names is None:
            # Default: assume all features are 'other'
            return {i: "other" for i in range(n_features)}

        for i, name in enumerate(feature_names):
            name_lower = name.lower()
            if "temp" in name_lower or "tas" in name_lower:
                feature_types[i] = "temperature"
            elif "precip" in name_lower or "pr" in name_lower or "rain" in name_lower:
                feature_types[i] = "precipitation"
            elif (
                "rad" in name_lower
                or "sw" in name_lower
                or "lw" in name_lower
                or "rsds" in name_lower
                or "rlds" in name_lower
            ):
                feature_types[i] = "radiation"
            else:
                feature_types[i] = "other"

        return feature_types

    def _apply_jittering(self, X: np.ndarray) -> np.ndarray:
        """
        Apply ecologically-plausible jittering to features.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix, shape (n_samples, n_features)

        Returns
        -------
        X_jittered : np.ndarray
            Jittered copy, same shape as X
        """
        X_jittered = X.copy()
        n_samples, n_features = X.shape

        for feat_idx in range(n_features):
            feat_type = self.feature_types.get(feat_idx, "other")

            if feat_type == "temperature":
                # ±0.5°C noise
                noise = self.rng.normal(0, 0.25, size=n_samples)  # std=0.25 → ~95% within ±0.5
                X_jittered[:, feat_idx] += noise
                # Clamp to reasonable temperature range (-50°C to +50°C after standardization)
                # Note: features are already standardized, so clamp in standardized space
                X_jittered[:, feat_idx] = np.clip(X_jittered[:, feat_idx], -5, 5)

            elif feat_type == "precipitation":
                # ±5% multiplicative noise
                mult = self.rng.normal(1.0, 0.025, size=n_samples)  # std=0.025 → ~95% within ±5%
                X_jittered[:, feat_idx] *= mult
                # Clamp to non-negative (precipitation can't be negative)
                X_jittered[:, feat_idx] = np.maximum(
                    X_jittered[:, feat_idx], -3
                )  # Allow small negatives in standardized space

            elif feat_type == "radiation":
                # ±2% multiplicative noise
                mult = self.rng.normal(1.0, 0.01, size=n_samples)
                X_jittered[:, feat_idx] *= mult
                X_jittered[:, feat_idx] = np.clip(X_jittered[:, feat_idx], -5, 5)

            else:
                # Other features: ±3% additive noise
                noise = self.rng.normal(0, 0.015, size=n_samples) * np.abs(X[:, feat_idx]).mean()
                X_jittered[:, feat_idx] += noise
                X_jittered[:, feat_idx] = np.clip(X_jittered[:, feat_idx], -5, 5)

        return X_jittered

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
