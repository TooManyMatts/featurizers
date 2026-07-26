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


# --- text path ---

def test_siglip_is_text_featurizer():
    from featurizers import TextFeaturizer
    from featurizers.registry import _REGISTRY
    assert issubclass(_REGISTRY["siglip"], TextFeaturizer)


@pytest.mark.slow
class TestSiglipText:

    def test_text_embed_shape(self, featurizer, sample_texts):
        out = featurizer.encode_text(featurizer.tokenize(sample_texts))
        assert out.embeds.shape == (len(sample_texts), featurizer.text_dim)

    def test_text_dim_matches_summary(self, featurizer):
        assert featurizer.text_dim == featurizer.summary_dim

    def test_text_no_gradients(self, featurizer, sample_texts):
        out = featurizer.encode_text(featurizer.tokenize(sample_texts))
        assert not out.embeds.requires_grad

    def test_text_model_eval_mode(self, featurizer):
        assert not featurizer._text_model.training

    def test_tokenize_determinism(self, featurizer, sample_texts):
        t1 = featurizer.tokenize(sample_texts)
        t2 = featurizer.tokenize(sample_texts)
        assert t1.keys() == t2.keys()
        assert all(torch.equal(t1[k], t2[k]) for k in t1)

    def test_similarity_shape(self, featurizer, sample_images, sample_texts):
        summary = featurizer.encode(
            featurizer.preprocess(sample_images), output="summary"
        ).summary
        text = featurizer.encode_text(featurizer.tokenize(sample_texts)).embeds
        logits = featurizer.similarity(summary, text)
        assert logits.shape == (len(sample_images), len(sample_texts))
