"""Tests for the network core: learning, gradients, optimizers."""

import unittest

import numpy as np

from neural_net_visualizer.data import (
    digit_data,
    noisy_xor,
    one_hot,
    train_test_split,
    xor_data,
)
from neural_net_visualizer.network import MLP


class TestXOR(unittest.TestCase):
    def test_xor_is_learned(self):
        X, y = noisy_xor(n=320, seed=42)
        X_train, X_test, y_train, y_test = train_test_split(X, y, seed=42)
        model = MLP([2, 8, 1], seed=42)
        history = model.fit(X_train, y_train, epochs=300, lr=0.05)
        clean_X, clean_y = xor_data()
        self.assertEqual(model.accuracy(clean_X, clean_y), 1.0)
        self.assertGreaterEqual(model.accuracy(X_test, y_test), 0.95)
        self.assertLess(history["loss"][-1], history["loss"][0])
        self.assertLess(history["loss"][-1], 0.05)

    def test_sgd_also_learns_xor(self):
        X, y = xor_data()
        # Repeat the 4 points so full-batch SGD gets a steadier signal.
        X_big, y_big = np.tile(X, (25, 1)), np.tile(y, (25, 1))
        model = MLP([2, 8, 1], seed=42)
        model.fit(X_big, y_big, epochs=800, lr=0.2, optimizer="sgd")
        self.assertEqual(model.accuracy(X, y), 1.0)


class TestGradients(unittest.TestCase):
    def _gradient_check(self, model, X, y):
        """Compare backprop gradients against numerical differentiation."""
        _, analytic = model.loss_and_grads(X, y)
        eps = 1e-5
        max_rel_error = 0.0
        for param, grad in zip(model.params, analytic):
            it = np.nditer(param, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                original = param[idx]
                param[idx] = original + eps
                loss_plus, _ = model.loss_and_grads(X, y)
                param[idx] = original - eps
                loss_minus, _ = model.loss_and_grads(X, y)
                param[idx] = original
                numeric = (loss_plus - loss_minus) / (2 * eps)
                denom = max(abs(numeric), abs(grad[idx]), 1e-8)
                max_rel_error = max(max_rel_error, abs(numeric - grad[idx]) / denom)
                it.iternext()
        return max_rel_error

    def test_gradient_check_binary(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(6, 2))
        y = (rng.random((6, 1)) > 0.5).astype(float)
        model = MLP([2, 3, 1], hidden_activation="tanh",
                    output_activation="sigmoid", seed=1)
        self.assertLess(self._gradient_check(model, X, y), 1e-4)

    def test_gradient_check_multiclass(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(5, 4))
        y = one_hot(rng.integers(0, 3, size=5), n_classes=3)
        model = MLP([4, 5, 3], hidden_activation="relu",
                    output_activation="softmax", seed=1)
        self.assertLess(self._gradient_check(model, X, y), 1e-4)


class TestDigitsAndShapes(unittest.TestCase):
    def test_digit_classifier_generalises(self):
        X, labels = digit_data(n_per_class=300, seed=42)
        X_train, X_test, y_train, y_test = train_test_split(X, labels, seed=42)
        model = MLP([25, 32, 10], hidden_activation="relu",
                    output_activation="softmax", seed=42)
        model.fit(X_train, one_hot(y_train), epochs=50, lr=0.05,
                  batch_size=64, seed=42)
        self.assertGreaterEqual(model.accuracy(X_test, one_hot(y_test)), 0.90)

    def test_softmax_rows_sum_to_one(self):
        model = MLP([25, 8, 10], output_activation="softmax", seed=3)
        proba = model.predict_proba(np.random.default_rng(0).random((4, 25)))
        np.testing.assert_allclose(proba.sum(axis=1), np.ones(4), atol=1e-9)

    def test_reproducible_with_seed(self):
        a = MLP([2, 4, 1], seed=7)
        b = MLP([2, 4, 1], seed=7)
        for pa, pb in zip(a.params, b.params):
            np.testing.assert_array_equal(pa, pb)

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            MLP([2], seed=1)
        with self.assertRaises(ValueError):
            MLP([2, 1], hidden_activation="gelu", seed=1)
        with self.assertRaises(ValueError):
            MLP([2, 1], seed=1).fit(np.zeros((2, 2)), np.zeros((2, 1)),
                                     epochs=1, optimizer="rmsprop")


if __name__ == "__main__":
    unittest.main()
