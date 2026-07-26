"""SigLIP2 vision + text encoder (google/siglip2-so400m-patch14-384)."""
from __future__ import annotations

from typing import Callable, Dict, List, Tuple, Union

import torch
import torch.nn.functional as F
from PIL.Image import Image
from torch import Tensor
from transformers import AutoModel, AutoProcessor

from featurizers.base import (
    EncodeOutput,
    Featurizer,
    TextEncodeOutput,
    TextFeaturizer,
)
from featurizers.registry import register

_MODEL_ID = "google/siglip2-so400m-patch14-384"


@register("siglip2")
class Siglip2Featurizer(Featurizer, TextFeaturizer):
    """SigLIP2-so400m frozen vision + text encoder.

    Vision: no CLS token — patches are all N tokens from last_hidden_state;
    summary is the attention-pooled output from the vision head.

    Text: the text tower's pooled output (last-token state + projection
    head) lives in the same joint space as the vision summary, so
    `similarity()` scores image↔text pairs using SigLIP2's learned
    logit scale and bias.
    """

    def __init__(self, device: str = "cpu"):
        self._device = torch.device(device)
        _full = AutoModel.from_pretrained(_MODEL_ID)
        self._model = _full.vision_model.to(self._device).eval()
        self._text_model = _full.text_model.to(self._device).eval()
        # Learned temperature/bias for the sigmoid contrastive loss; kept so
        # similarity() reproduces SigLIP2's image↔text logits exactly.
        self._logit_scale = _full.logit_scale.detach().to(self._device)
        self._logit_bias = _full.logit_bias.detach().to(self._device)
        del _full
        self._processor = AutoProcessor.from_pretrained(_MODEL_ID)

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
            # Skip the pooler head entirely — cheaper when summary isn't needed.
            hidden = self._model.embeddings(pixel_values=images)
            hidden = self._model.encoder(inputs_embeds=hidden).last_hidden_state
            return EncodeOutput(
                patches=self._model.post_layernorm(hidden),
                summary=None,
            )
        out = self._model(pixel_values=images)
        return EncodeOutput(
            patches=out.last_hidden_state if output == "both" else None,
            summary=out.pooler_output,
        )

    # --- text path ---

    @property
    def text_dim(self) -> int:
        return self._text_model.config.hidden_size

    def tokenize(self, texts: Union[str, List[str]]) -> Dict[str, Tensor]:
        # SigLIP is trained with fixed-length padding (no truncation handling
        # like CLIP), so "max_length" padding is required, not "longest".
        enc = self._processor(
            text=texts, padding="max_length", return_tensors="pt"
        )
        return {k: v.to(self._device) for k, v in enc.items()}

    def _encode_text(self, tokens: Dict[str, Tensor]) -> TextEncodeOutput:
        out = self._text_model(**tokens)
        return TextEncodeOutput(embeds=out.pooler_output)

    def similarity(self, image_summary: Tensor, text_embeds: Tensor) -> Tensor:
        # Mirrors SiglipModel.forward: L2-normalize both towers, then scale
        # and shift. Returns logits_per_image [B_img, B_txt].
        img = F.normalize(image_summary, dim=-1)
        txt = F.normalize(text_embeds, dim=-1)
        logits_per_text = (
            txt @ img.t() * self._logit_scale.exp() + self._logit_bias
        )
        return logits_per_text.t()
