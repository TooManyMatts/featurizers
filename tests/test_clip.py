import pytest
import torch


# --- fast: no weights needed ---

def test_clip_registered():
    import featurizers  # noqa: F401 — side-effect triggers @register
    from featurizers.registry import _REGISTRY
    assert "clip" in _REGISTRY


def test_clip_is_text_featurizer():
    from featurizers import TextFeaturizer
    from featurizers.registry import _REGISTRY
    assert issubclass(_REGISTRY["clip"], TextFeaturizer)


# --- slow: require weight download ---

@pytest.fixture(scope="module")
def clip():
    from featurizers import build_featurizer
    return build_featurizer("clip")


@pytest.mark.slow
class TestClipText:

    def test_text_embed_shape(self, clip, sample_texts):
        out = clip.encode_text(clip.tokenize(sample_texts))
        assert out.embeds.shape == (len(sample_texts), clip.text_dim)

    def test_text_dim_is_projection_dim(self, clip):
        # CLIP's joint space is post-projection: 768, not the vision
        # tower's 1024 summary.
        assert clip.text_dim == 768
        assert clip.text_dim != clip.summary_dim

    def test_text_no_gradients(self, clip, sample_texts):
        out = clip.encode_text(clip.tokenize(sample_texts))
        assert not out.embeds.requires_grad

    def test_text_model_eval_mode(self, clip):
        assert not clip._text_model.training

    def test_tokenize_determinism(self, clip, sample_texts):
        t1 = clip.tokenize(sample_texts)
        t2 = clip.tokenize(sample_texts)
        assert t1.keys() == t2.keys()
        assert all(torch.equal(t1[k], t2[k]) for k in t1)

    def test_similarity_shape(self, clip, sample_images, sample_texts):
        summary = clip.encode(
            clip.preprocess(sample_images), output="summary"
        ).summary
        text = clip.encode_text(clip.tokenize(sample_texts)).embeds
        logits = clip.similarity(summary, text)
        assert logits.shape == (len(sample_images), len(sample_texts))

    def test_similarity_matches_hf_reference(self, clip, sample_images, sample_texts):
        from transformers import CLIPModel
        summary = clip.encode(
            clip.preprocess(sample_images), output="summary"
        ).summary
        text = clip.encode_text(clip.tokenize(sample_texts)).embeds
        ours = clip.similarity(summary, text)

        full = CLIPModel.from_pretrained(clip.model_id).eval()
        inputs = clip._processor(
            text=sample_texts, images=sample_images,
            padding=True, truncation=True, return_tensors="pt",
        )
        with torch.no_grad():
            ref = full(**inputs).logits_per_image
        assert torch.allclose(ours.cpu(), ref, atol=1e-4)
