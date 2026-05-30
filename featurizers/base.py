from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Literal, Optional, Tuple

import torch
from torch import Tensor


@dataclass
class EncodeOutput:
    """Output of a single encode() call.

    patches: Tensor[B, N, d] or None if output != "both"/"patches"
    summary: Tensor[B, d_sum] or None if output != "both"/"summary"
    """

    patches: Optional[Tensor]
    summary: Optional[Tensor]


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
    def input_size(self) -> int:
        """Expected input image size in pixels (e.g. 384)."""
        ...

    @property
    @abstractmethod
    def patch_size(self) -> int:
        """Patch size in pixels (e.g. 14)."""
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
    def _encode(self, images: Tensor, output: str) -> EncodeOutput: ...

    def encode(
        self,
        images: Tensor,
        output: Literal["both", "patches", "summary"] = "both",
    ) -> EncodeOutput:
        with torch.no_grad():
            return self._encode(images, output)
