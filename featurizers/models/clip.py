"""CLIP vision + text encoder (openai/clip-vit-large-patch14-336)."""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple, Union

import torch
import torch.nn.functional as F
from PIL.Image import Image
from torch import Tensor
from transformers import CLIPModel, CLIPProcessor

from featurizers.base import (
    EncodeOutput,
    Featurizer,
    TextEncodeOutput,
    TextFeaturizer,
)
from featurizers.registry import register

_MODEL_ID = "openai/clip-vit-large-patch14-336"


@register("clip")
class ClipFeaturizer(Featurizer, TextFeaturizer):
    """CLIP ViT-L/14@336 frozen vision + text encoder.

    Vision: has a CLS token — patches are last_hidden_state[:, 1:, :].
    Summary is the CLS token after post_layernorm (pre visual projection).

    Text: unlike SigLIP, CLIP's joint image↔text space is *post*-projection
    (visual_projection: 1024→768, text_projection: 768→768). Text `embeds`
    are post-projection (as in CLIPModel.get_text_features), so
    text_dim != summary_dim here; `similarity()` projects the pre-projection
    vision summary into the joint space before scoring.
    """

    def __init__(self, device: str = "cpu"):
        self._device = torch.device(device)
        _full = CLIPModel.from_pretrained(_MODEL_ID)
        self._model = _full.vision_model.to(self._device).eval()
        self._text_model = _full.text_model.to(self._device).eval()
        # Both projections map into the joint space; kept (detached, as plain
        # weight matrices) because the vision summary stays pre-projection.
        self._visual_proj = _full.visual_projection.weight.detach().to(self._device)
        self._text_proj = _full.text_projection.weight.detach().to(self._device)
        self._logit_scale = _full.logit_scale.detach().to(self._device)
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

    # --- text path ---

    @property
    def text_dim(self) -> int:
        return self._text_proj.shape[0]

    def tokenize(self, texts: Union[str, List[str]]) -> Dict[str, Tensor]:
        # Unlike SigLIP, CLIP pools the EOS token under an attention mask, so
        # "longest" padding is fine; truncate to the 77-token context.
        enc = self._processor(
            text=texts, padding=True, truncation=True, return_tensors="pt"
        )
        return {k: v.to(self._device) for k, v in enc.items()}

    def _encode_text(self, tokens: Dict[str, Tensor]) -> TextEncodeOutput:
        out = self._text_model(**tokens)
        # pooler_output is the EOS-token state; project into the joint space
        # (matches CLIPModel.get_text_features).
        return TextEncodeOutput(embeds=out.pooler_output @ self._text_proj.t())

    def similarity(self, image_summary: Tensor, text_embeds: Tensor) -> Tensor:
        # The summary is pre-projection, so map it into the joint space, then
        # mirror CLIPModel.forward: L2-normalize both towers and scale (CLIP
        # has no logit bias). Returns logits_per_image [B_img, B_txt].
        img = F.normalize(image_summary @ self._visual_proj.t(), dim=-1)
        txt = F.normalize(text_embeds, dim=-1)
        return img @ txt.t() * self._logit_scale.exp()
