"""CLIP vision encoder (openai/clip-vit-large-patch14-336)."""
from __future__ import annotations

from typing import Callable, List, Tuple, Union

import torch
from PIL.Image import Image
from torch import Tensor
from transformers import CLIPModel, CLIPProcessor

from featurizers.base import EncodeOutput, Featurizer
from featurizers.registry import register

_MODEL_ID = "openai/clip-vit-large-patch14-336"


@register("clip")
class ClipFeaturizer(Featurizer):
    """CLIP ViT-L/14@336 frozen vision encoder.

    Has a CLS token — patches are last_hidden_state[:, 1:, :].
    Summary is the CLS token after post_layernorm (pre visual projection).
    """

    def __init__(self, device: str = "cpu"):
        self._device = torch.device(device)
        _full = CLIPModel.from_pretrained(_MODEL_ID)
        self._model = _full.vision_model.to(self._device).eval()
        del _full
        self._processor = CLIPProcessor.from_pretrained(_MODEL_ID)

    @property
    def model_id(self) -> str:
        return _MODEL_ID

    @property
    def patch_grid(self) -> Tuple[int, int]:
        cfg = self._model.config
        n = cfg.image_size // cfg.patch_size
        return (n, n)

    @property
    def input_size(self) -> int:
        return self._model.config.image_size

    @property
    def patch_size(self) -> int:
        return self._model.config.patch_size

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

    def _encode(self, images: Tensor, output: str) -> EncodeOutput:
        if output == "patches":
            # Skip the pooler — cheaper when summary isn't needed.
            hidden = self._model.embeddings(pixel_values=images)
            hidden = self._model.pre_layrnorm(hidden)
            hidden = self._model.encoder(inputs_embeds=hidden).last_hidden_state
            return EncodeOutput(
                patches=hidden[:, 1:, :],
                summary=None,
            )
        out = self._model(pixel_values=images)
        return EncodeOutput(
            patches=out.last_hidden_state[:, 1:, :] if output == "both" else None,
            summary=out.pooler_output,
        )
