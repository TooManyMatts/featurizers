from featurizers.base import (
    EncodeOutput,
    Featurizer,
    TextEncodeOutput,
    TextFeaturizer,
)
from featurizers.registry import build_featurizer, register
import featurizers.models  # noqa: F401 — registers all model classes
