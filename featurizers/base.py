from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, List, Literal, Optional, Tuple, Union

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


@dataclass
class TextEncodeOutput:
    """Output of a single encode_text() call.

    embeds: Tensor[B, d_text] — one pooled embedding per input string, in
    the model's joint image↔text space. Score against vision summaries with
    `similarity()`, which maps the summary into that space when the two
    differ (e.g. CLIP, whose joint space is post-projection).
    """

    embeds: Tensor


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


class TextFeaturizer(ABC):
    """Mixin ABC for encoders that also carry a frozen text tower.

    Only contrastive (CLIP-family) encoders implement this; vision-only
    encoders (DINO) do not. The text mirror of the vision path is
    tokenize(strings) -> encode_text(tokens) -> TextEncodeOutput, just as
    images go preprocess(...) -> encode(...). Text `embeds` live in the
    model's joint image↔text space; `similarity()` scores them against
    vision summaries, projecting the summary into the joint space first
    when the model requires it (e.g. CLIP).

    Subclass contract (alongside the Featurizer contract):
    - load the text tower in .eval() inside __init__
    - implement _encode_text(); encode_text() wraps it in torch.no_grad()
    """

    @property
    @abstractmethod
    def text_dim(self) -> int:
        """Dimensionality of each text embedding (equals summary_dim for
        SigLIP; differs for CLIP, whose joint space is post-projection)."""
        ...

    @abstractmethod
    def tokenize(self, texts: Union[str, List[str]]) -> Any:
        """Encoder-specific tokenization; returns model-ready inputs on device."""
        ...

    @abstractmethod
    def _encode_text(self, tokens: Any) -> TextEncodeOutput: ...

    def encode_text(self, tokens: Any) -> TextEncodeOutput:
        with torch.no_grad():
            return self._encode_text(tokens)

    @abstractmethod
    def similarity(self, image_summary: Tensor, text_embeds: Tensor) -> Tensor:
        """Image↔text logits [B_img, B_txt] from pooled image/text embeddings."""
        ...
