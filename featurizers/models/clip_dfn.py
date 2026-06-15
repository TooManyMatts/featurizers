"""OpenCLIP vision encoder (apple/DFN5B-CLIP-ViT-H-14-378)."""
from __future__ import annotations

from typing import Callable, List, Tuple, Union

import open_clip
import torch
from PIL.Image import Image
from torch import Tensor

from featurizers.base import EncodeOutput, Featurizer
from featurizers.registry import register

_HF_REPO = "apple/DFN5B-CLIP-ViT-H-14-378"


@register("clip_dfn")
class ClipDfnFeaturizer(Featurizer):
    """OpenCLIP ViT-H/14@378 (DFN5B) frozen vision encoder.

    Has a CLS token — patches are the spatial tokens from _pool (ln_post applied).
    Summary is the projected CLIP embedding (summary_dim != embed_dim).
    """

    def __init__(self, device: str = "cpu"):
        self._device = torch.device(device)
        _model, _, preprocess = open_clip.create_model_and_transforms(f"hf-hub:{_HF_REPO}")
        self._model = _model.visual.to(self._device).eval()
        del _model
        self._preprocess_fn = preprocess

    @property
    def model_id(self) -> str:
        return _HF_REPO

    @property
    def patch_grid(self) -> Tuple[int, int]:
        return self._model.grid_size

    @property
    def input_size(self) -> int:
        return self._model.image_size[0]

    @property
    def patch_size(self) -> int:
        return self._model.patch_size[0]

    @property
    def embed_dim(self) -> int:
        return self._model.conv1.out_channels

    @property
    def summary_dim(self) -> int:
        return self._model.output_dim

    @property
    def preprocess(self) -> Callable:
        def _fn(images: Union[Image, List[Image]]) -> Tensor:
            if isinstance(images, list):
                return torch.stack([self._preprocess_fn(img) for img in images]).to(self._device)
            return self._preprocess_fn(images).unsqueeze(0).to(self._device)
        return _fn

    def _encode(self, images: Tensor, output: str) -> EncodeOutput:
        # Use _embeds/_pool directly to skip proj when only patches are needed.
        x = self._model._embeds(images)
        x = self._model.transformer(x)
        pooled, tokens = self._model._pool(x)

        if output == "patches":
            return EncodeOutput(patches=tokens, summary=None)

        if self._model.proj is not None:
            pooled = pooled @ self._model.proj
        return EncodeOutput(
            patches=tokens if output == "both" else None,
            summary=pooled,
        )
