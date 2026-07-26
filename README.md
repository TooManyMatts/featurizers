# featurizers

Wraps frozen vision encoders (SigLIP, DINO, CLIP, …) behind one
`encode(images) → EncodeOutput` interface. This repo is a **library**, not a
pipeline: it turns images into frozen-encoder representations and nothing else.

## Install

```bash
pip install -e .
```

## Quickstart

```python
from PIL import Image
from featurizers import build_featurizer

images = [Image.new("RGB", (384, 384)) for _ in range(2)]  # or load your own

featurizer = build_featurizer("siglip", device="cuda")
preprocessed = featurizer.preprocess(images)

# Both patches and summary (default).
out = featurizer.encode(preprocessed)
print("patches:", out.patches.shape)   # [2, 729, 1152]
print("summary:", out.summary.shape)   # [2, 1152]

# Summary only — skips storing patch tensors.
out = featurizer.encode(preprocessed, output="summary")

# Patches only — skips the pooler head entirely.
out = featurizer.encode(preprocessed, output="patches")
```

### Text (contrastive encoders only)

The contrastive encoders (`siglip`, `siglip2`, `clip`) also expose a frozen
text tower via the `TextFeaturizer` interface — mirroring the image path as
`tokenize(strings) → encode_text(tokens)`. Text embeddings live in the joint
image↔text space and `similarity()` scores image↔text pairs (for CLIP the
joint space is post-projection, so `text_dim != summary_dim` and
`similarity()` projects the vision summary internally):

```python
texts = ["a photo of a cat", "a photo of a dog"]

text_out = featurizer.encode_text(featurizer.tokenize(texts))
print("text embeds:", text_out.embeds.shape)        # [2, 1152]

summary = featurizer.encode(preprocessed, output="summary").summary
logits = featurizer.similarity(summary, text_out.embeds)  # [n_images, n_texts]
probs = logits.sigmoid()   # SigLIP trains a sigmoid head; for CLIP use
                           # logits.softmax(dim=-1) over texts
```

Vision-only encoders (DINO) do not implement `TextFeaturizer`; check with
`isinstance(featurizer, TextFeaturizer)`.

## Models

Registered featurizers (select by name via `build_featurizer`):

| name       | checkpoint                                         |
| ---------- | -------------------------------------------------- |
| `siglip`   | `google/siglip-so400m-patch14-384`                 |
| `siglip2`  | `google/siglip2-so400m-patch14-384`                |
| `clip`     | `openai/clip-vit-large-patch14-336`                |
| `clip_dfn` | `apple/DFN5B-CLIP-ViT-H-14-378`                    |
| `dinov2`   | `facebook/dinov2-with-registers-large`             |
| `dinov3`   | `facebook/dinov3-vitl16-pretrain-lvd1689m`         |

> **DINOv3 is a gated checkpoint.** Request access at
> [the model page](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m)
> and authenticate locally (`huggingface-cli login`) before first use.

More encoders are added as new files under `featurizers/models/`. Each is
registered by name so callers select it via config string, not a hard-coded
import.

## Repository layout

    featurizers/
    ├── pyproject.toml
    ├── README.md
    └── featurizers/
        ├── __init__.py
        ├── base.py          # Featurizer ABC + EncodeOutput dataclass
        ├── registry.py      # name -> class lookup, build_featurizer(...)
        └── models/
            ├── __init__.py
            └── siglip.py    # SiglipFeaturizer(Featurizer)
    tests/

### `base.py`

Defines the contract:

- `EncodeOutput` — dataclass with `patches: Tensor[B, N, d]` and
  `summary: Tensor[B, d_sum]`. This is the cross-repo seam; keep it stable.
- `Featurizer` (ABC) — abstract `encode(images) -> EncodeOutput`, plus
  required properties: `model_id`, `patch_grid`, `embed_dim`, `summary_dim`,
  and a `preprocess` for the encoder's own resize/normalize.
- `TextFeaturizer` (mixin ABC) — optional text tower for contrastive
  encoders: `tokenize(strings)`, `encode_text(tokens) -> TextEncodeOutput`,
  and `similarity(image_summary, text_embeds)`. Vision-only encoders skip it.

Contract guarantees: the model loads in `.eval()`, `encode()` runs under
`torch.no_grad()`, and outputs have `requires_grad=False`.

### `registry.py`

A `name -> class` table. Model classes self-register via a `@register("...")`
decorator; `build_featurizer(name, **cfg)` resolves a string to an instance.
Adding a model = one decorated file in `models/`; nothing downstream changes.

### `models/`

One file per model **family** (not per checkpoint). The specific `MODEL_ID`
is config. A new file is only needed when token layout or loading logic
genuinely differs (e.g. DINOv2 register tokens, CLIP pooling).

### `tests/`

Contract checks run with `pytest`:

- shape conformance — `patches` is `[B, N, d]` with `N == prod(patch_grid)`,
  `summary` is `[B, d_sum]`;
- frozen behavior — `.eval()` mode, outputs `requires_grad=False`;
- preprocess determinism — same image in, identical tensor out;
- registry wiring — `build_featurizer` resolves known names, errors on unknown.

Tests requiring real weight downloads are marked slow/integration and excluded
from the default suite.

```bash
pytest -m "not slow"   # fast only — no download required
pytest -m slow         # integration — downloads model weights
pytest                 # everything
```

