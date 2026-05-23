from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Tuple

import torch
from torch import Tensor


@dataclass
class EncodeOutput:
    """Output of a single encode() call.

    patches: Tensor[B, N, d]   — per-patch token embeddings
    summary: Tensor[B, d_sum]  — whole-image embedding (CLS or pooled)
    """

    patches: Tensor
    summary: Tensor


class Featurizer(ABC):
    """ABC for a frozen vision encoder.

    Subclass contract:
    - load the model in .eval() inside __init__
    - implement _encode(); encode() wraps it in torch.no_grad()
    - N == prod(patch_grid), patches.shape[-1] == embed_dim,
      summary.shape[-1] == summary_dim
    """

    @property
    @abstractmethod
    def model_id(self) -> str:
        """Checkpoint ID (HF model hub, open_clip name, torch.hub tag, …)."""
        ...

    @property
    @abstractmethod
    def patch_grid(self) -> Tuple[int, int]:
        """(H, W) patch count; e.g. (27, 27) for a 384-px/patch-14 model."""
        ...

    @property
    @abstractmethod
    def embed_dim(self) -> int:
        """Dimensionality of each patch token."""
        ...

    @property
    @abstractmethod
    def summary_dim(self) -> int:
        """Dimensionality of the summary embedding."""
        ...

    @property
    @abstractmethod
    def preprocess(self) -> Callable:
        """Encoder-specific resize/normalize transform."""
        ...

    @abstractmethod
    def _encode(self, images: Tensor) -> EncodeOutput: ...

    def encode(self, images: Tensor) -> EncodeOutput:
        with torch.no_grad():
            return self._encode(images)
