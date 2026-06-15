"""DINOv2 vision encoder (facebook/dinov2-with-registers-large)."""
from __future__ import annotations

from typing import Callable, List, Tuple, Union

import torch
from PIL.Image import Image
from torch import Tensor
from transformers import AutoImageProcessor, AutoModel

from featurizers.base import EncodeOutput, Featurizer
from featurizers.registry import register

_MODEL_ID = "facebook/dinov2-with-registers-large"


@register("dinov2")
class Dinov2Featurizer(Featurizer):
    """DINOv2-L/14 with registers, frozen vision encoder.

    Token layout: [CLS, reg×4, patch×1369] — registers are discarded on output.
    Summary is the CLS token (pooler_output).
    """

    def __init__(self, device: str = "cpu"):
        self._device = torch.device(device)
        self._model = AutoModel.from_pretrained(_MODEL_ID).to(self._device).eval()
        img_size = self._model.config.image_size
        self._processor = AutoImageProcessor.from_pretrained(
            _MODEL_ID,
            size={"shortest_edge": img_size},
            crop_size={"height": img_size, "width": img_size},
        )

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
        n_prefix = 1 + self._model.config.num_register_tokens  # CLS + registers
        if output == "patches":
            hidden = self._model.embeddings(pixel_values=images)
            hidden = self._model.encoder(hidden_states=hidden).last_hidden_state
            hidden = self._model.layernorm(hidden)
            return EncodeOutput(patches=hidden[:, n_prefix:], summary=None)
        out = self._model(pixel_values=images)
        return EncodeOutput(
            patches=out.last_hidden_state[:, n_prefix:] if output == "both" else None,
            summary=out.pooler_output,
        )
