import pytest

tf = pytest.importorskip("tensorflow")

from src.models import build_cnn, build_mlp


def test_mlp_output_shape_and_probabilities():
    model = build_mlp()
    predictions = model(tf.zeros((2, 28, 28)), training=False).numpy()
    assert predictions.shape == (2, 10)
    assert abs(float(predictions[0].sum()) - 1.0) < 1e-5


def test_cnn_output_shape_and_probabilities():
    model = build_cnn()
    predictions = model(tf.zeros((2, 28, 28, 1)), training=False).numpy()
    assert predictions.shape == (2, 10)
    assert abs(float(predictions[0].sum()) - 1.0) < 1e-5
