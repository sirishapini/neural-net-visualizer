"""Synthetic datasets: XOR and 5x5 pixel digits. No downloads needed."""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# XOR: the classic problem a single straight line can never solve.
# Output is 1 when the two inputs differ, 0 when they match.
# ---------------------------------------------------------------------------

XOR_X = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
XOR_Y = np.array([[0.0], [1.0], [1.0], [0.0]])


def xor_data() -> tuple[np.ndarray, np.ndarray]:
    """The four exact XOR points."""
    return XOR_X.copy(), XOR_Y.copy()


def noisy_xor(
    n: int = 240, noise: float = 0.16, seed: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """``n`` points clustered (Gaussian) around the four XOR corners.

    Training on clusters instead of 4 lone points gives the decision
    boundary something interesting to draw, and a held-out split gives an
    honest accuracy number.
    """
    rng = np.random.default_rng(seed)
    corners = rng.integers(0, 4, size=n)
    X = XOR_X[corners] + rng.normal(0.0, noise, size=(n, 2))
    y = XOR_Y[corners]
    return X, y


# ---------------------------------------------------------------------------
# 5x5 pixel digits: hand-drawn templates for 0-9, corrupted with random
# pixel flips so the classifier has to generalise, not memorise.
# '#' = ink (1.0), '.' = blank (0.0). Read them sideways-squinting and
# you can see the digits.
# ---------------------------------------------------------------------------

DIGIT_TEMPLATES: dict[int, list[str]] = {
    0: [".###.", "#...#", "#...#", "#...#", ".###."],
    1: ["..#..", ".##..", "..#..", "..#..", ".###."],
    2: [".###.", "#...#", "..##.", ".#...", "#####"],
    3: ["#####", "...#.", "..##.", "...#.", "#####"],
    4: ["...#.", "..##.", ".#.#.", "#####", "...#."],
    5: ["#####", "#....", "####.", "....#", "####."],
    6: [".###.", "#....", "####.", "#...#", ".###."],
    7: ["#####", "....#", "...#.", "..#..", "..#.."],
    8: [".###.", "#...#", ".###.", "#...#", ".###."],
    9: [".###.", "#...#", ".####", "....#", ".###."],
}

IMAGE_SIZE = 5
N_CLASSES = 10


def template_vector(digit: int) -> np.ndarray:
    """Flatten one 5x5 template into a 25-vector of 0.0 / 1.0."""
    rows = DIGIT_TEMPLATES[digit]
    return np.array(
        [1.0 if ch == "#" else 0.0 for row in rows for ch in row], dtype=float
    )


def one_hot(labels: np.ndarray, n_classes: int = N_CLASSES) -> np.ndarray:
    out = np.zeros((len(labels), n_classes))
    out[np.arange(len(labels)), labels] = 1.0
    return out


def digit_data(
    n_per_class: int = 120,
    flip_prob: float = 0.08,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Noisy copies of the templates.

    Each pixel is flipped with probability ``flip_prob`` (about 2 pixels
    per image at the default), then clipped to [0, 1]. Returns
    ``(X, labels)`` with X of shape ``(10 * n_per_class, 25)``.
    """
    rng = np.random.default_rng(seed)
    templates = np.stack([template_vector(d) for d in range(N_CLASSES)])
    labels = np.repeat(np.arange(N_CLASSES), n_per_class)
    X = templates[labels].copy()
    flips = rng.random(X.shape) < flip_prob
    X[flips] = 1.0 - X[flips]
    order = rng.permutation(len(labels))
    return X[order], labels[order]


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    test_fraction: float = 0.25,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shuffle once (seeded) and split into train / test."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_test = int(round(len(X) * test_fraction))
    test_idx, train_idx = order[:n_test], order[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
