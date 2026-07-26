"""Minimal example: encode a batch of text with a contrastive featurizer.

Text encoding only exists for the CLIP-family (contrastive) encoders;
vision-only encoders (DINO) have no text tower.

Usage:
    python examples/encode_text.py
    python examples/encode_text.py --name siglip
    python examples/encode_text.py --name siglip2
    python examples/encode_text.py --name clip
    python examples/encode_text.py --name all
"""
import argparse

from PIL import Image

from featurizers import build_featurizer

ALL_MODELS = ["siglip", "siglip2", "clip"]

parser = argparse.ArgumentParser()
parser.add_argument("--name", default="siglip", choices=[*ALL_MODELS, "all"])
args = parser.parse_args()

names = ALL_MODELS if args.name == "all" else [args.name]
texts = ["a photo of a cat", "a photo of a dog", "a red bicycle"]

for name in names:
    print(f"\n=== {name} ===")
    featurizer = build_featurizer(name, device="cuda")

    # Text path mirrors the image path: tokenize(...) -> encode_text(...).
    tokens = featurizer.tokenize(texts)
    text_out = featurizer.encode_text(tokens)
    print("text embeds:", text_out.embeds.shape)
    print("text_dim:", featurizer.text_dim)

    # Image-text similarity: text embeds share the joint space with the vision
    # summary, so similarity() scores image-text pairs.
    images = [Image.new("RGB", (384, 384)) for _ in range(2)]
    summary = featurizer.encode(featurizer.preprocess(images), output="summary").summary
    logits = featurizer.similarity(summary, text_out.embeds)
    print("image-text logits:", logits.shape)   # [n_images, n_texts]
    if name.startswith("siglip"):
        print("image-text probs:", logits.sigmoid())  # SigLIP trains a sigmoid head
    else:
        print("image-text probs:", logits.softmax(dim=-1))  # CLIP: softmax over texts
