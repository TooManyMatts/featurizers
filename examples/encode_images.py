"""Minimal example: encode a batch of images with SigLIP."""
from PIL import Image

from featurizers import build_featurizer

images = [Image.new("RGB", (384, 384)) for _ in range(2)]

featurizer = build_featurizer("siglip", device="cuda")
preprocessed = featurizer.preprocess(images)

# Both patches and summary (default).
out = featurizer.encode(preprocessed)
print("patches:", out.patches.shape)   # [2, 729, 1152]
print("summary:", out.summary.shape)   # [2, 1152]

# Summary only — skips storing patch tensors.
out = featurizer.encode(preprocessed, output="summary")
print("summary:", out.summary.shape)   # [2, 1152]
print("patches:", out.patches)         # None

# Patches only — skips the pooler head entirely.
out = featurizer.encode(preprocessed, output="patches")
print("patches:", out.patches.shape)   # [2, 729, 1152]
print("summary:", out.summary)         # None

print("input_size:", featurizer.input_size)           # 384
print("patch_size:", featurizer.patch_size)           # 14
print("n_patches_h:", featurizer.patch_grid[0])       # 27
print("n_patches_w:", featurizer.patch_grid[1])       # 27
