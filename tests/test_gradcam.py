import numpy as np
import pytest
import tensorflow as tf
from tensorflow import keras

from backend.gradcam import GradCAM
from backend.model_artifacts import verified_paths
from server import load_models


def synthetic_model(nested=False, activation="softmax"):
    pixels = keras.Input((8, 8, 1))
    features = keras.layers.Conv2D(2, 1, kernel_initializer="ones", use_bias=False)(pixels)
    if nested:
        backbone = keras.Model(pixels, features)
        pixels = keras.Input((8, 8, 1))
        features = backbone(keras.layers.Rescaling(0.5)(pixels))
    summary = keras.layers.GlobalAveragePooling2D()(features)
    scores = keras.layers.Dense(
        4, activation=activation, use_bias=False,
        kernel_initializer=keras.initializers.Constant([[1, -1, 2, 3], [1, -1, 2, 3]]),
    )(summary)
    return keras.Model(pixels, scores)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("activation,kind", [("softmax", "softmax"), ("sigmoid", "sigmoid"), ("linear", "raw")])
def test_explanation_parity_reproducibility_and_class_selection(nested, activation, kind):
    image = np.zeros((1, 8, 8, 1), np.float32)
    image[0, 1:3, 5:7, 0] = 120
    original = synthetic_model(nested, activation)
    service = GradCAM(original, tf, image)
    assert service.kind == kind
    result = service.explain(image, target=0)
    np.testing.assert_allclose(result.scores, original(image, training=False)[0], atol=1e-6)
    assert result.target == 0
    assert result.heatmap.shape == (8, 8)
    assert np.isfinite(result.heatmap).all()
    expected = (image[0, ..., 0] > 0).astype(np.float32)
    np.testing.assert_allclose(result.heatmap, expected)
    np.testing.assert_allclose(service.explain(image, 0).heatmap, result.heatmap)
    assert service.explain(image, 1).heatmap is None
    assert service.explain(image).target == int(np.argmax(result.scores))


def test_explicit_softmax_head_uses_pre_activation():
    flat_logits = synthetic_model(activation="linear")
    model = keras.Model(flat_logits.inputs, keras.layers.Softmax()(flat_logits.output))
    image = np.ones((1, 8, 8, 1), np.float32) * 1000
    result = GradCAM(model, tf, image).explain(image, target=0)
    assert result.scores[0] == 0
    np.testing.assert_array_equal(result.heatmap, np.ones((8, 8)))


def test_unsupported_non_spatial_network_still_predicts():
    pixels = keras.Input((8, 8, 1))
    scores = keras.layers.Dense(4)(keras.layers.Flatten()(pixels))
    model = keras.Model(pixels, scores)
    image = np.ones((1, 8, 8, 1), np.float32)
    result = GradCAM(model, tf, image).explain(image)
    np.testing.assert_allclose(result.scores, model(image)[0])
    assert result.heatmap is None
    assert "No compatible" in result.reason


def real_fixture():
    yy, xx = np.mgrid[-1:1:224j, -1:1:224j]
    gray = np.uint8(25 + 170 * np.exp(-3 * (xx**2 + yy**2)) - 20 * np.exp(-40 * ((xx - .3)**2 + yy**2)))
    return np.repeat(gray[..., None], 3, axis=-1).astype(np.float32)[None, ...]


def test_trained_models_match_saved_inference():
    verified_paths(full=True)
    fixture = real_fixture()
    baselines = {
        "Custom CNN": [0.36800009, 0.30964711, 0.19410944, 0.12824328],
        "MobileNetV2": [0.38587722, 0.55990231, 0.05382365, 0.00039683],
        "EfficientNetB0": [0.38391876, 0.18584341, 0.15633360, 0.27390420],
    }
    for name, service in load_models().items():
        result = service.explain(fixture)
        reference = np.asarray(service.model(fixture, training=False))[0]
        assert service.kind == "softmax"
        assert reference.shape == (4,) and service.model.input_shape == (None, 224, 224, 3)
        np.testing.assert_allclose(result.scores, reference, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(reference, baselines[name], rtol=2e-3, atol=2e-4)
        assert np.isclose(result.scores.sum(), 1)
        assert result.heatmap is not None, (name, result.reason)
        assert service.layer_name
        assert np.isfinite(result.heatmap).all()
        assert 0 <= result.heatmap.min() < result.heatmap.max() == 1
        assert result.target == int(np.argmax(reference))
        repeated = service.explain(fixture)
        np.testing.assert_allclose(repeated.heatmap, result.heatmap, rtol=1e-5, atol=1e-6)
