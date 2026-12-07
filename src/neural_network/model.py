"""Multiclass MLP implemented with NumPy matrix operations.

This module contains layers, activation functions, a loss function, synthetic
data generation, a training routine, and a diagnostic function. It is an
educational exercise and has not been trained or validated on real telemetry.
"""
from __future__ import annotations

import numpy as np


# Ten simulated attributes representing readings from industrial sensors.
SENSOR_FEATURES = [
    "vibration_rms",
    "kurtosis",
    "crest_factor",
    "acceleration_x",
    "acceleration_y",
    "acceleration_z",
    "bearing_temperature_c",
    "motor_temperature_c",
    "gearbox_temperature_c",
    "ambient_temperature_c",
]

# Output classes used by the multiclass classifier.
EQUIPMENT_STATES = [
    "Normal operation",
    "Wear warning",
    "Imminent failure",
]


class DenseLayer:
    """Fully connected layer with weights, biases, and backpropagation."""

    def __init__(self, input_count, neuron_count, weight_scale=None, seed=7):
        # A local generator makes initialization reproducible without changing
        # the global random state used by other parts of the project.
        rng = np.random.default_rng(seed)
        scale = (
            weight_scale
            if weight_scale is not None
            else np.sqrt(2.0 / input_count)
        )
        self.weights = rng.normal(0.0, scale, (input_count, neuron_count))
        self.biases = np.zeros((1, neuron_count))

    def forward(self, inputs):
        """Calculate the linear combination: inputs × weights + biases."""
        self.inputs = np.asarray(inputs, dtype=float)
        self.output = self.inputs @ self.weights + self.biases

    def backward(self, gradient_values):
        """Propagate gradients to weights, biases, and the previous layer."""
        self.weight_gradients = self.inputs.T @ gradient_values
        self.bias_gradients = np.sum(gradient_values, axis=0, keepdims=True)
        self.input_gradients = gradient_values @ self.weights.T

    def update(self, learning_rate):
        """Apply one gradient-descent update."""
        self.weights -= learning_rate * self.weight_gradients
        self.biases -= learning_rate * self.bias_gradients


class ReLU:
    """ReLU activation, which sets negative values to zero."""

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, gradient_values):
        self.input_gradients = gradient_values.copy()
        self.input_gradients[self.inputs <= 0] = 0


class Softmax:
    """Convert the final layer's scores into class probabilities."""

    def forward(self, inputs):
        # Subtracting the row maximum improves numerical stability
        # before calculating exponentials.
        shifted = inputs - np.max(inputs, axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        self.output = exponentials / np.sum(exponentials, axis=1, keepdims=True)

    def backward(self, gradient_values):
        """Calculate the gradient using the Softmax Jacobian matrix."""
        self.input_gradients = np.empty_like(gradient_values)
        for index, (single_output, single_gradient) in enumerate(
            zip(self.output, gradient_values)
        ):
            jacobian = (
                np.diag(single_output)
                - np.outer(single_output, single_output)
            )
            self.input_gradients[index] = jacobian @ single_gradient


class CategoricalCrossEntropy:
    """Calculate cross-entropy loss for multiclass classification."""

    def forward(self, predicted, actual):
        sample_count = len(predicted)
        clipped = np.clip(predicted, 1e-7, 1.0 - 1e-7)

        if np.asarray(actual).ndim == 1:
            correct_confidence = clipped[
                range(sample_count),
                np.asarray(actual, dtype=int),
            ]
        else:
            correct_confidence = np.sum(clipped * actual, axis=1)

        return float(np.mean(-np.log(correct_confidence)))

    def backward(self, predicted, actual):
        """Calculate the loss gradient, supporting one-hot class labels."""
        sample_count = len(predicted)
        labels = np.asarray(actual)
        if labels.ndim == 1:
            labels = np.eye(predicted.shape[1])[labels.astype(int)]

        self.input_gradients = (
            -labels
            / np.clip(predicted, 1e-7, 1.0 - 1e-7)
            / sample_count
        )


def generate_synthetic_data(seed=19, samples_per_class=300):
    """Generate an artificial dataset to test the classification workflow.

    Each class has its own means and standard deviations for the ten features.
    These distributions are only for a controlled demonstration and do not
    correspond to measurements from real equipment.
    """
    rng = np.random.default_rng(seed)
    means = np.array([
        [0.12, 0.15, 1.3, 0.05, 0.05, 0.05, 55, 52, 50, 25],
        [0.36, 0.35, 2.8, 0.18, 0.16, 0.19, 75, 72, 68, 31],
        [0.73, 0.70, 4.7, 0.42, 0.40, 0.44, 96, 92, 88, 38],
    ])
    standard_deviations = np.array([
        [0.04, 0.05, 0.18, 0.025, 0.025, 0.025, 5, 5, 5, 3],
        [0.08, 0.08, 0.35, 0.05, 0.05, 0.05, 7, 7, 7, 4],
        [0.10, 0.10, 0.45, 0.07, 0.07, 0.07, 8, 8, 8, 4],
    ])

    feature_rows, labels = [], []
    for class_index in range(3):
        feature_rows.append(
            rng.normal(
                means[class_index],
                standard_deviations[class_index],
                (samples_per_class, 10),
            )
        )
        labels.extend([class_index] * samples_per_class)

    features = np.vstack(feature_rows)
    labels = np.asarray(labels, dtype=int)
    shuffled_indices = rng.permutation(len(labels))
    return features[shuffled_indices], labels[shuffled_indices]


def train_mlp(epochs=180, learning_rate=0.035, seed=7):
    """Train the MLP and measure accuracy on a synthetic test split.

    The workflow includes a train/test split, standardization based only
    on the training set, mini-batches, backpropagation, and weight updates.
    """
    features, labels = generate_synthetic_data(seed=19)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(labels))
    split_index = int(0.8 * len(labels))
    training_indices, test_indices = indices[:split_index], indices[split_index:]

    # Normalization parameters are calculated only from the training data.
    feature_mean = features[training_indices].mean(axis=0)
    feature_std = features[training_indices].std(axis=0)
    feature_std[feature_std == 0] = 1.0
    standardized_features = (features - feature_mean) / feature_std

    # Architecture: 10 inputs -> 16 ReLU neurons -> 3 Softmax outputs.
    dense_1 = DenseLayer(10, 16, seed=seed)
    relu = ReLU()
    dense_2 = DenseLayer(16, 3, seed=seed + 1)
    softmax = Softmax()
    loss = CategoricalCrossEntropy()
    loss_history = []

    for _ in range(epochs):
        shuffled_training = rng.permutation(len(training_indices))
        for batch_start in range(0, len(training_indices), 64):
            batch_indices = training_indices[
                shuffled_training[batch_start:batch_start + 64]
            ]

            dense_1.forward(standardized_features[batch_indices])
            relu.forward(dense_1.output)
            dense_2.forward(relu.output)
            softmax.forward(dense_2.output)

            gradient = (
                softmax.output - np.eye(3)[labels[batch_indices]]
            ) / len(batch_indices)

            dense_2.backward(gradient)
            relu.backward(dense_2.input_gradients)
            dense_1.backward(relu.input_gradients)
            dense_1.update(learning_rate)
            dense_2.update(learning_rate)

        dense_1.forward(standardized_features[training_indices])
        relu.forward(dense_1.output)
        dense_2.forward(relu.output)
        softmax.forward(dense_2.output)
        loss_history.append(loss.forward(softmax.output, labels[training_indices]))

    dense_1.forward(standardized_features[test_indices])
    relu.forward(dense_1.output)
    dense_2.forward(relu.output)
    softmax.forward(dense_2.output)
    accuracy = float(
        np.mean(np.argmax(softmax.output, axis=1) == labels[test_indices])
    )

    return {
        "layers": (dense_1, relu, dense_2, softmax),
        "mean": feature_mean,
        "std": feature_std,
        "accuracy": accuracy,
        "loss_history": loss_history,
        "test_size": len(test_indices),
    }


def sample_test_batch(seed=2026, sample_count=10):
    """Generate synthetic samples to demonstrate the diagnostic function."""
    features, labels = generate_synthetic_data(
        seed=seed,
        samples_per_class=sample_count,
    )
    return features[:sample_count], labels[:sample_count]


def diagnose(features, model):
    """Classify each input row and return probabilities for every state."""
    dense_1, relu, dense_2, softmax = model["layers"]
    normalized = (
        np.asarray(features, dtype=float) - model["mean"]
    ) / model["std"]

    dense_1.forward(normalized)
    relu.forward(dense_1.output)
    dense_2.forward(relu.output)
    softmax.forward(dense_2.output)

    predicted_classes = np.argmax(softmax.output, axis=1)
    return [
        {
            "equipment": index + 1,
            "state": EQUIPMENT_STATES[int(class_index)],
            "probabilities": {
                EQUIPMENT_STATES[class_number]: float(
                    softmax.output[index, class_number]
                )
                for class_number in range(3)
            },
        }
        for index, class_index in enumerate(predicted_classes)
    ]
