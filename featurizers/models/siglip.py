"""SigLIP vision encoder (google/siglip-so400m-patch14-384)."""
from __future__ import annotations

from typing import Callable, List, Tuple, Union

import torch
from PIL.Image import Image
from torch import Tensor
from transformers import SiglipModel, SiglipProcessor

from featurizers.base import EncodeOutput, Featurizer
from featurizers.registry import register

_MODEL_ID = "google/siglip-so400m-patch14-384"


@register("siglip")
class SiglipFeaturizer(Featurizer):
    """SigLIP-so400m frozen vision encoder.

    No CLS token — patches are all N tokens from last_hidden_state.
    Summary is the attention-pooled output from the vision head.
    """

    def __init__(self, device: str = "cpu"):
        self._device = torch.device(device)
        _full = SiglipModel.from_pretrained(_MODEL_ID)
        self._model = _full.vision_model.to(self._device).eval()
        del _full
        self._processor = SiglipProcessor.from_pretrained(_MODEL_ID)

    @property
    def model_id(self) -> str:
        return _MODEL_ID

    @property
    def patch_grid(self) -> Tuple[int, int]:
        cfg = self._model.config
        n = cfg.image_size // cfg.patch_size
        return (n, n)

    @property
    def embed_dim(self) -> int:
        return self._model.config.hidden_size

    @property
    def summary_dim(self) -> int:
        return self._model.config.hidden_size

    @property
    def preprocess(self) -> Callable:
        def _fn(images: Union[Image, List[Image]]) -> Tensor:
            return self._processor(
                images=images, return_tensors="pt"
            )["pixel_values"].to(self._device)
        return _fn

    def _encode(self, images: Tensor) -> EncodeOutput:
        out = self._model(pixel_values=images)
        return EncodeOutput(
            patches=out.last_hidden_state,
            summary=out.pooler_output,
        )
