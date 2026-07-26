"""Minimal example: encode a batch of images with a featurizer.

Usage:
python examples/encode_images.py
python examples/encode_images.py --name siglip
python examples/encode_images.py --name siglip2
python examples/encode_images.py --name clip
python examples/encode_images.py --name clip_dfn
python examples/encode_images.py --name dinov2
python examples/encode_images.py --name dinov3
python examples/encode_images.py --name all
"""
import argparse

from PIL import Image

from featurizers import TextFeaturizer, build_featurizer

#ALL_MODELS = ["siglip", "siglip2", "clip", "clip_dfn", "dinov2", "dinov3"]
ALL_MODELS = ["siglip", "siglip2", "clip"]

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="siglip", choices=[*ALL_MODELS, "all"])
args = parser.parse_args()

names = ALL_MODELS if args.name == "all" else [args.name]
images = [Image.new("RGB", (384, 384)) for _ in range(2)]

for name in names:
    print(f"\n=== {name} ===")
    featurizer = build_featurizer(name, device="cuda")
    preprocessed = featurizer.preprocess(images)

    # Both patches and summary (default).
    out = featurizer.encode(preprocessed)
    print("patches:", out.patches.shape)
    print("summary:", out.summary.shape)

    # Summary only — skips storing patch tensors.
    out = featurizer.encode(preprocessed, output="summary")
    print("summary:", out.summary.shape)
    print("patches:", out.patches)

    # Patches only — skips the pooler head entirely.
    out = featurizer.encode(preprocessed, output="patches")
    print("patches:", out.patches.shape)
    print("summary:", out.summary)

    print("input_size:", featurizer.input_size)
    print("patch_size:", featurizer.patch_size)
    print("n_patches_h:", featurizer.patch_grid[0])
    print("n_patches_w:", featurizer.patch_grid[1])

    # Text path — only contrastive (CLIP-family) encoders implement it.
    if isinstance(featurizer, TextFeaturizer):
        texts = ["a photo of a cat", "a photo of a dog"]
        text_out = featurizer.encode_text(featurizer.tokenize(texts))
        print("text embeds:", text_out.embeds.shape)
        summary = featurizer.encode(preprocessed, output="summary").summary
        logits = featurizer.similarity(summary, text_out.embeds)
        print("image-text logits:", logits.shape)
    else:
        print("text: unsupported (vision-only encoder)")
