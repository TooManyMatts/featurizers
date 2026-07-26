import pytest
from PIL import Image


@pytest.fixture(scope="session")
def featurizer():
    from featurizers import build_featurizer
    return build_featurizer("siglip")


@pytest.fixture
def sample_images():
    return [Image.new("RGB", (224, 224)) for _ in range(2)]


@pytest.fixture
def sample_texts():
    return ["a photo of a cat", "a photo of a dog", "a red bicycle"]
