"""ASCII / Unicode terminal visualisations -- no plotting library needed.

Everything here returns a string, so it is easy to test and easy to reuse
in your own scripts.
"""

from __future__ import annotations

import numpy as np

from .network import MLP

_SPARK_BLOCKS = "▁▂▃▄▅▆▇█"


def sparkline(values: list[float] | np.ndarray, width: int = 48) -> str:
    """Compress a series into one line of block characters.

    Long series are down-sampled by averaging into ``width`` buckets.
    """
    vals = np.asarray(values, dtype=float)
    if vals.size == 0:
        return ""
    if vals.size > width:
        buckets = np.array_split(vals, width)
        vals = np.array([b.mean() for b in buckets])
    lo, hi = vals.min(), vals.max()
    if hi - lo < 1e-12:
        return _SPARK_BLOCKS[3] * len(vals)
    scaled = (vals - lo) / (hi - lo)
    idx = np.minimum((scaled * len(_SPARK_BLOCKS)).astype(int), len(_SPARK_BLOCKS) - 1)
    return "".join(_SPARK_BLOCKS[i] for i in idx)


def loss_curve(history: list[float], width: int = 56, height: int = 10) -> str:
    """A small ASCII line chart of loss vs epoch."""
    if not history:
        return "(no history)"
    vals = np.asarray(history, dtype=float)
    if vals.size > width:
        buckets = np.array_split(vals, width)
        vals = np.array([b.mean() for b in buckets])
    lo, hi = float(vals.min()), float(vals.max())
    span = (hi - lo) or 1.0
    # One star per column, at the row matching its scaled value.
    grid = [[" "] * len(vals) for _ in range(height)]
    for c, v in enumerate(vals):
        r = int(round((hi - v) / span * (height - 1)))
        grid[r][c] = "*"
    out = []
    for r in range(height):
        label = hi - span * r / max(height - 1, 1)
        out.append(f"{label:7.3f} |" + "".join(grid[r]))
    out.append("        +" + "-" * len(vals))
    out.append(f"         epoch 1{' ' * max(len(vals) - 14, 1)}epoch {len(history)}")
    return "\n".join(out)


def decision_boundary(
    model: MLP,
    X: np.ndarray,
    y: np.ndarray,
    width: int = 49,
    height: int = 21,
    padding: float = 0.45,
) -> str:
    """Render a 2-D binary classifier's decision boundary as a character grid.

    Background shading shows the model's predicted probability of class 1
    (``.`` low -> ``#`` high); training points are stamped on top as
    ``0`` / ``1`` so you can see what the boundary had to separate.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).reshape(-1).astype(int)
    x_lo, x_hi = X[:, 0].min() - padding, X[:, 0].max() + padding
    y_lo, y_hi = X[:, 1].min() - padding, X[:, 1].max() + padding

    xs = np.linspace(x_lo, x_hi, width)
    ys = np.linspace(y_hi, y_lo, height)  # top row = largest y
    grid_x, grid_y = np.meshgrid(xs, ys)
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    proba = model.predict_proba(points)[:, 0].reshape(height, width)

    # Probability -> shading character. The jump at 0.5 is the boundary.
    shades = " .:-=+*#%@"
    chars = [
        [shades[min(int(p * len(shades)), len(shades) - 1)] for p in row]
        for row in proba
    ]
    # Stamp data points (sampled, so the grid stays readable).
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), size=min(len(X), 90), replace=False)
    for i in idx:
        col = int(round((X[i, 0] - x_lo) / (x_hi - x_lo) * (width - 1)))
        row = int(round((y_hi - X[i, 1]) / (y_hi - y_lo) * (height - 1)))
        if 0 <= row < height and 0 <= col < width:
            chars[row][col] = str(y[i])

    border = "+" + "-" * width + "+"
    lines = [border] + ["|" + "".join(row) + "|" for row in chars] + [border]
    lines.append("  shading = P(class 1):  ' ' low ... '@' high;  0/1 = data points")
    return "\n".join(lines)


def render_pixels(vector: np.ndarray, size: int = 5) -> str:
    """Render a flattened ``size`` x ``size`` image as block characters."""
    img = np.asarray(vector, dtype=float).reshape(size, size)
    return "\n".join(
        "".join("██" if px >= 0.5 else "··" for px in row) for row in img
    )


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 10) -> str:
    """ASCII confusion matrix: rows = true label, columns = predicted."""
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[int(t), int(p)] += 1
    header = "true\\pred " + " ".join(f"{c:>3}" for c in range(n_classes))
    lines = [header]
    for t in range(n_classes):
        cells = " ".join(f"{matrix[t, p]:>3}" for p in range(n_classes))
        lines.append(f"     {t}    {cells}")
    return "\n".join(lines)


def dashboard(
    title: str,
    history: dict[str, list[float]],
    extra: dict[str, str] | None = None,
) -> str:
    """A boxed training summary: sparkline + first/final loss & accuracy."""
    loss = history.get("loss", [])
    acc = history.get("accuracy", [])
    lines = [f"╭─ {title} " + "─" * max(0, 53 - len(title)) + "╮"]
    if loss:
        lines.append(f"│ loss      {sparkline(loss, width=44):<44} │")
        lines.append(
            f"│           {loss[0]:.4f} -> {loss[-1]:.4f}   ({len(loss)} epochs)"
            + " " * max(0, 44 - len(f"{loss[0]:.4f} -> {loss[-1]:.4f}   ({len(loss)} epochs)"))
            + " │"
        )
    if acc:
        lines.append(f"│ accuracy  {sparkline(acc, width=44):<44} │")
        lines.append(
            f"│           {acc[0]:.1%} -> {acc[-1]:.1%} (train)"
            + " " * max(0, 44 - len(f"{acc[0]:.1%} -> {acc[-1]:.1%} (train)"))
            + " │"
        )
    for key, value in (extra or {}).items():
        text = f"{key:<11}{value}"
        lines.append(f"│ {text:<54} │")
    lines.append("╰" + "─" * 56 + "╯")
    return "\n".join(lines)
