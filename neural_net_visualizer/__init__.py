"""Neural Net Visualizer: a tiny neural network from scratch (NumPy only),
with ASCII training dashboards you can watch in your terminal."""

from .data import digit_data, noisy_xor, one_hot, xor_data
from .network import MLP, Adam, Dense, SGD
from .visualize import dashboard, decision_boundary, loss_curve, sparkline

__version__ = "0.1.0"

__all__ = [
    "MLP",
    "Adam",
    "Dense",
    "SGD",
    "dashboard",
    "decision_boundary",
    "digit_data",
    "loss_curve",
    "noisy_xor",
    "one_hot",
    "sparkline",
    "xor_data",
]
