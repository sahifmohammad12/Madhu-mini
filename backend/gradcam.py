"""Grad-CAM over a split of the original, trained Keras inference graph."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Explanation:
    scores: np.ndarray
    target: int
    heatmap: np.ndarray | None
    reason: str | None = None


def score_type(model, keras):
    head = model.layers[-1]
    activation = getattr(head, "activation", None)
    if isinstance(head, keras.layers.Softmax) or activation is keras.activations.softmax:
        return "softmax"
    if activation is keras.activations.sigmoid:
        return "sigmoid"
    return "raw"


def spatial_layer(model, keras):
    convolution = (keras.layers.Conv2D, keras.layers.SeparableConv2D, keras.layers.DepthwiseConv2D)
    for layer in reversed(model.layers):
        output = layer.output
        if isinstance(output, (tuple, list)) or len(output.shape) != 4:
            continue
        if isinstance(layer, convolution):
            return layer
        if isinstance(layer, keras.Model) and spatial_layer(layer, keras) is not None:
            # The nested model's activated spatial output is already connected
            # to the outer classifier, including layers before the backbone.
            return layer
    return None


def graph_split(model, tf):
    """Build two views of the same weights. Return the original score and its logit."""
    keras = tf.keras
    if len(model.inputs) != 1 or len(model.outputs) != 1:
        raise ValueError('Expected a single image input and score output')
    layer = spatial_layer(model, keras)
    if layer is None:
        raise ValueError("No compatible convolutional feature map")
    feature = layer.output
    if isinstance(layer, keras.Model):
        # A Functional model's .output refers to its internal graph. Use the
        # outer invocation's symbolic output, resolved from its consumer graph.
        feature = connected_nested_output(model.outputs[0], layer)
    head = model.layers[-1]
    kind = score_type(model, keras)
    dense = head if isinstance(head, keras.layers.Dense) else None
    if dense is not None and kind in {"softmax", "sigmoid"}:
        outputs = [model.outputs[0], head.input]
    elif isinstance(head, (keras.layers.Activation, keras.layers.Softmax)) and kind != "raw":
        outputs = [model.outputs[0], head.input]
    else:
        outputs = [model.outputs[0]]
    return keras.Model(model.inputs[0], feature), keras.Model(feature, outputs), layer.name, dense


def connected_nested_output(output, nested):
    """Walk Keras 3 symbolic nodes to find a nested model's outer invocation."""
    stack = [output]
    visited = set()
    matches = []
    while stack:
        tensor = stack.pop()
        if id(tensor) in visited:
            continue
        visited.add(id(tensor))
        history = tensor._keras_history
        if history.operation is nested:
            matches.append(tensor)
        stack.extend(history.operation._inbound_nodes[history.node_index].input_tensors)
    if len(matches) != 1:
        raise ValueError("Expected a single connected invocation of the nested model")
    return matches[0]


class GradCAM:
    def __init__(self, model, tf, probe):
        self.model = model
        self.tf = tf
        self.kind = score_type(model, tf.keras)
        self.layer_name = None
        self.split = None
        try:
            feature_model, tail, name, dense = graph_split(model, tf)
            split_outputs = tail(feature_model(probe, training=False), training=False)
            split_scores = split_outputs[0] if isinstance(split_outputs, (list, tuple)) else split_outputs
            np.testing.assert_allclose(split_scores, model(probe, training=False), rtol=1e-5, atol=1e-6)
            self.split = (feature_model, tail, dense)
            self.layer_name = name
        except (AssertionError, ValueError, TypeError, AttributeError, KeyError, IndexError, tf.errors.OpError):
            # Unsupported graphs keep their original prediction path.
            pass

    def explain(self, image, target=None, enabled=True):
        if self.split is None or not enabled:
            scores = np.asarray(self.model(image, training=False))[0]
            selected = int(np.argmax(scores)) if target is None else target
            reason = "No compatible spatial feature layer." if enabled else "Grad-CAM was disabled."
            return Explanation(scores, selected, None, reason)

        tf = self.tf
        feature_model, tail, dense = self.split
        feature = feature_model(image, training=False)
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(feature)
            outputs = tail(feature, training=False)
            outputs = outputs if isinstance(outputs, (list, tuple)) else [outputs]
            scores = outputs[0][0]
            selected = int(tf.argmax(scores)) if target is None else target
            evidence = outputs[1] if len(outputs) > 1 else outputs[0]
            if dense is not None and len(outputs) > 1:
                evidence = tf.linalg.matmul(evidence, tf.cast(dense.kernel, evidence.dtype))
                if dense.use_bias:
                    evidence = evidence + tf.cast(dense.bias, evidence.dtype)
            evidence = evidence[0, selected]

        gradient = tape.gradient(evidence, feature)
        if gradient is None:
            return Explanation(np.asarray(scores), selected, None, "No gradient connects the class and feature layer.")
        weights = tf.reduce_mean(tf.cast(gradient, tf.float32), axis=(1, 2), keepdims=True)
        heatmap = np.asarray(tf.nn.relu(tf.reduce_sum(tf.cast(feature, tf.float32) * weights, axis=-1))[0])
        maximum = float(np.max(heatmap))
        if not np.isfinite(heatmap).all() or maximum <= 0:
            return Explanation(np.asarray(scores), selected, None, "No finite positive class influence was found.")
        return Explanation(np.asarray(scores), selected, heatmap / maximum)
