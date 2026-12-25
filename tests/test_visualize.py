"""Tests for the ASCII visualisations and dataset helpers."""

import unittest

import numpy as np

from neural_net_visualizer.data import (
    digit_data,
    noisy_xor,
    template_vector,
    train_test_split,
)
from neural_net_visualizer.network import MLP
from neural_net_visualizer.visualize import (
    confusion_matrix,
    dashboard,
    decision_boundary,
    loss_curve,
    render_pixels,
    sparkline,
)


class TestSparklineAndCurve(unittest.TestCase):
    def test_sparkline_shape_and_direction(self):
        line = sparkline([10.0, 5.0, 2.0, 1.0, 0.5])
        self.assertEqual(len(line), 5)
        self.assertEqual(line[0], "█")  # highest value first
        self.assertEqual(line[-1], "▁")  # lowest value last

    def test_sparkline_downsamples_and_handles_constant(self):
        self.assertEqual(len(sparkline(list(range(500)), width=40)), 40)
        self.assertEqual(len(sparkline([1.0, 1.0, 1.0])), 3)
        self.assertEqual(sparkline([]), "")

    def test_loss_curve_renders(self):
        curve = loss_curve([1.0, 0.6, 0.3, 0.1, 0.05], width=20, height=6)
        self.assertIn("*", curve)
        self.assertIn("epoch 5", curve)
        self.assertEqual(len(curve.splitlines()), 8)  # 6 rows + axis + labels


class TestDecisionBoundary(unittest.TestCase):
    def test_boundary_render_dimensions_and_points(self):
        X, y = noisy_xor(n=160, seed=42)
        model = MLP([2, 8, 1], seed=42)
        model.fit(X, y, epochs=200, lr=0.05)
        art = decision_boundary(model, X, y, width=31, height=11)
        lines = art.splitlines()
        # border + 11 grid rows + border + legend
        self.assertEqual(len(lines), 14)
        for row in lines[1:12]:
            self.assertEqual(len(row), 33)  # 31 cells + 2 border chars
        self.assertIn("0", art)
        self.assertIn("1", art)
        self.assertIn("P(class 1)", art)


class TestOtherRenderers(unittest.TestCase):
    def test_render_pixels(self):
        art = render_pixels(template_vector(1))
        self.assertEqual(len(art.splitlines()), 5)
        self.assertIn("██", art)

    def test_dashboard_contains_metrics(self):
        art = dashboard(
            "Test",
            {"loss": [0.7, 0.2, 0.01], "accuracy": [0.5, 0.9, 1.0]},
            extra={"test acc": "97.0%"},
        )
        self.assertIn("0.7000 -> 0.0100", art)
        self.assertIn("97.0%", art)
        widths = {len(line) for line in art.splitlines()}
        self.assertEqual(len(widths), 1)  # box edges line up

    def test_confusion_matrix_diagonal(self):
        art = confusion_matrix(np.array([0, 1, 1]), np.array([0, 1, 0]),
                               n_classes=2)
        self.assertIn("true\\pred", art)


class TestData(unittest.TestCase):
    def test_digit_data_shapes_and_range(self):
        X, labels = digit_data(n_per_class=20, seed=1)
        self.assertEqual(X.shape, (200, 25))
        self.assertEqual(labels.shape, (200,))
        self.assertTrue(np.all((X >= 0) & (X <= 1)))
        self.assertEqual(set(labels.tolist()), set(range(10)))

    def test_templates_are_distinct(self):
        vectors = [template_vector(d) for d in range(10)]
        for i in range(10):
            for j in range(i + 1, 10):
                self.assertFalse(np.array_equal(vectors[i], vectors[j]))

    def test_split_sizes(self):
        X = np.arange(100).reshape(100, 1).astype(float)
        y = np.arange(100)
        X_train, X_test, y_train, y_test = train_test_split(X, y)
        self.assertEqual((len(X_train), len(X_test)), (75, 25))
        self.assertEqual(len(set(y_train) & set(y_test)), 0)


if __name__ == "__main__":
    unittest.main()
