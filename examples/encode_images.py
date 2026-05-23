"""Minimal example: encode a batch of images with SigLIP."""
from PIL import Image

from featurizers import build_featurizer

images = [Image.new("RGB", (384, 384)) for _ in range(2)]

featurizer = build_featurizer("siglip", device="cuda")
out = featurizer.encode(featurizer.preprocess(images))

print("patches:", out.patches.shape)   # [2, 729, 1152]
print("summary:", out.summary.shape)   # [2, 1152]
