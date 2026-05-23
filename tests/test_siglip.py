import pytest
import torch


# --- fast: no weights needed ---

def test_siglip_registered():
    import featurizers  # noqa: F401 — side-effect triggers @register
    from featurizers.registry import _REGISTRY
    assert "siglip" in _REGISTRY


def test_unknown_featurizer_raises():
    from featurizers import build_featurizer
    with pytest.raises(KeyError, match="no_such_model"):
        build_featurizer("no_such_model")


# --- slow: require weight download ---

@pytest.mark.slow
class TestSiglipFeaturizer:

    def test_output_shapes(self, featurizer, sample_images):
        out = featurizer.encode(featurizer.preprocess(sample_images))
        B = len(sample_images)
        H, W = featurizer.patch_grid
        assert out.patches.shape == (B, H * W, featurizer.embed_dim)
        assert out.summary.shape == (B, featurizer.summary_dim)

    def test_patch_grid_consistent(self, featurizer):
        H, W = featurizer.patch_grid
        cfg = featurizer._model.config
        n = cfg.image_size // cfg.patch_size
        assert (H, W) == (n, n)

    def test_eval_mode(self, featurizer):
        assert not featurizer._model.training

    def test_no_gradients(self, featurizer, sample_images):
        out = featurizer.encode(featurizer.preprocess(sample_images))
        assert not out.patches.requires_grad
        assert not out.summary.requires_grad

    def test_output_patches_only(self, featurizer, sample_images):
        out = featurizer.encode(featurizer.preprocess(sample_images), output="patches")
        B = len(sample_images)
        H, W = featurizer.patch_grid
        assert out.patches.shape == (B, H * W, featurizer.embed_dim)
        assert out.summary is None

    def test_output_summary_only(self, featurizer, sample_images):
        out = featurizer.encode(featurizer.preprocess(sample_images), output="summary")
        B = len(sample_images)
        assert out.summary.shape == (B, featurizer.summary_dim)
        assert out.patches is None

    def test_preprocess_determinism(self, featurizer, sample_images):
        t1 = featurizer.preprocess(sample_images)
        t2 = featurizer.preprocess(sample_images)
        assert torch.equal(t1, t2)
