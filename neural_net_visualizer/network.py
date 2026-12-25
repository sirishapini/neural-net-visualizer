"""A tiny neural network built from scratch with NumPy.

No PyTorch, no TensorFlow, no autograd. Every gradient below is derived
by hand and pushed backwards through the layers (backpropagation), so you
can read the whole learning algorithm in one file.

Vocabulary used throughout:

* **Dense layer** -- every input connects to every output: ``y = x @ W + b``.
* **Activation** -- a non-linear function (tanh / relu / sigmoid) applied
  after a dense layer. Without it, stacked layers collapse into one line
  and could never solve XOR.
* **Loss** -- one number saying how wrong the predictions are.
* **Backprop** -- the chain rule, applied layer by layer from the loss
  back to the first weights, giving a gradient for every parameter.
* **Optimizer** -- the rule that turns gradients into weight updates
  (plain SGD, or Adam which adapts the step size per parameter).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Activations: each returns (value, derivative-with-respect-to-input).
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Clip to avoid overflow in exp() for very negative inputs.
    z = np.clip(z, -60.0, 60.0)
    a = 1.0 / (1.0 + np.exp(-z))
    return a, a * (1.0 - a)


def _tanh(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.tanh(z)
    return a, 1.0 - a**2


def _relu(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.maximum(0.0, z), (z > 0).astype(float)


def _linear(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return z, np.ones_like(z)


def _softmax(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise softmax. The derivative slot is unused: softmax is only
    supported as the output layer, where it is paired with cross-entropy
    loss and the combined gradient simplifies to ``prediction - target``.
    """
    shifted = z - z.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True), np.ones_like(z)


ACTIVATIONS = {
    "sigmoid": _sigmoid,
    "tanh": _tanh,
    "relu": _relu,
    "linear": _linear,
    "softmax": _softmax,
}


# ---------------------------------------------------------------------------
# Optimizers
# ---------------------------------------------------------------------------


class SGD:
    """Stochastic gradient descent, optionally with momentum.

    ``velocity = momentum * velocity - lr * gradient``
    ``parameter += velocity``
    """

    def __init__(self, lr: float = 0.1, momentum: float = 0.9) -> None:
        self.lr = lr
        self.momentum = momentum
        self._velocity: dict[int, np.ndarray] = {}

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        for param, grad in zip(params, grads):
            key = id(param)
            velocity = self._velocity.get(key)
            if velocity is None:
                velocity = np.zeros_like(param)
            velocity = self.momentum * velocity - self.lr * grad
            self._velocity[key] = velocity
            param += velocity


class Adam:
    """Adam: keeps a running average of each gradient and its square, so
    every parameter gets its own effective learning rate. Usually converges
    much faster than SGD on small problems like these.
    """

    def __init__(
        self,
        lr: float = 0.01,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._m: dict[int, np.ndarray] = {}
        self._v: dict[int, np.ndarray] = {}
        self._t = 0

    def step(self, params: list[np.ndarray], grads: list[np.ndarray]) -> None:
        self._t += 1
        for param, grad in zip(params, grads):
            key = id(param)
            m = self._m.get(key, np.zeros_like(param))
            v = self._v.get(key, np.zeros_like(param))
            m = self.beta1 * m + (1 - self.beta1) * grad
            v = self.beta2 * v + (1 - self.beta2) * grad**2
            self._m[key], self._v[key] = m, v
            # Bias correction: early averages start at zero, so rescale.
            m_hat = m / (1 - self.beta1**self._t)
            v_hat = v / (1 - self.beta2**self._t)
            param -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def make_optimizer(name: str, lr: float) -> SGD | Adam:
    if name == "adam":
        return Adam(lr=lr)
    if name == "sgd":
        return SGD(lr=lr)
    raise ValueError(f"unknown optimizer {name!r}; choose 'adam' or 'sgd'")


# ---------------------------------------------------------------------------
# Layers and network
# ---------------------------------------------------------------------------


@dataclass
class Dense:
    """One fully-connected layer: ``activation(x @ W + b)``."""

    weights: np.ndarray  # shape (n_in, n_out)
    biases: np.ndarray  # shape (n_out,)
    activation: str = "tanh"
    # Caches filled by forward(), read by backward().
    _input: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]
    _deriv: np.ndarray = field(default=None, repr=False)  # type: ignore[assignment]

    @classmethod
    def init(cls, n_in: int, n_out: int, activation: str, rng: np.random.Generator) -> "Dense":
        # Xavier/Glorot scaling keeps signal sizes stable across layers;
        # He scaling (sqrt(2/n_in)) suits ReLU. Random weights matter:
        # identical neurons would learn identical things forever.
        scale = np.sqrt(2.0 / n_in) if activation == "relu" else np.sqrt(1.0 / n_in)
        return cls(
            weights=rng.normal(0.0, scale, size=(n_in, n_out)),
            biases=np.zeros(n_out),
            activation=activation,
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input = x
        z = x @ self.weights + self.biases
        a, self._deriv = ACTIVATIONS[self.activation](z)
        return a

    def backward(self, grad_output: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Given dLoss/d(output), return (dLoss/dW, dLoss/db, dLoss/dinput)."""
        grad_z = grad_output * self._deriv
        grad_w = self._input.T @ grad_z
        grad_b = grad_z.sum(axis=0)
        grad_x = grad_z @ self.weights.T
        return grad_w, grad_b, grad_x

    @property
    def params(self) -> list[np.ndarray]:
        return [self.weights, self.biases]


class MLP:
    """A multi-layer perceptron: a stack of Dense layers.

    Parameters
    ----------
    layer_sizes:
        e.g. ``[2, 8, 1]`` = 2 inputs, one hidden layer of 8, 1 output.
    hidden_activation:
        ``"tanh"`` (default), ``"relu"`` or ``"sigmoid"``.
    output_activation:
        ``"sigmoid"`` for binary problems (paired with binary
        cross-entropy), ``"softmax"`` for multi-class problems (paired
        with cross-entropy), or ``"linear"`` for regression (MSE).
    seed:
        Makes weight initialisation reproducible.
    """

    def __init__(
        self,
        layer_sizes: list[int],
        hidden_activation: str = "tanh",
        output_activation: str = "sigmoid",
        seed: int = 42,
    ) -> None:
        if len(layer_sizes) < 2:
            raise ValueError("layer_sizes needs at least [n_in, n_out]")
        if hidden_activation not in ("tanh", "relu", "sigmoid"):
            raise ValueError("hidden_activation must be tanh, relu or sigmoid")
        if output_activation not in ("sigmoid", "softmax", "linear"):
            raise ValueError("output_activation must be sigmoid, softmax or linear")
        rng = np.random.default_rng(seed)
        self.layer_sizes = list(layer_sizes)
        self.output_activation = output_activation
        self.layers: list[Dense] = []
        for i in range(len(layer_sizes) - 1):
            is_last = i == len(layer_sizes) - 2
            act = output_activation if is_last else hidden_activation
            self.layers.append(Dense.init(layer_sizes[i], layer_sizes[i + 1], act, rng))
        self.history: dict[str, list[float]] = {"loss": [], "accuracy": []}

    # -- forward / loss -----------------------------------------------------

    def forward(self, X: np.ndarray) -> np.ndarray:
        a = np.asarray(X, dtype=float)
        for layer in self.layers:
            a = layer.forward(a)
        return a

    def _loss(self, pred: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-12
        if self.output_activation == "sigmoid":
            p = np.clip(pred, eps, 1 - eps)
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        if self.output_activation == "softmax":
            p = np.clip(pred, eps, 1.0)
            return float(-np.mean(np.sum(y * np.log(p), axis=1)))
        return float(np.mean((pred - y) ** 2))

    def loss_and_grads(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[float, list[np.ndarray]]:
        """One forward pass + one backward pass. Returns (loss, grads),
        where grads line up with :attr:`params`."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        pred = self.forward(X)
        loss = self._loss(pred, y)
        n = X.shape[0]

        # Gradient of the loss w.r.t. the output layer's pre-activation.
        # For sigmoid+BCE and softmax+CE this famously simplifies to
        # (prediction - target) / n. For linear+MSE it is 2(pred-y)/n
        # (the linear derivative is 1, so backward() leaves it as-is).
        if self.output_activation in ("sigmoid", "softmax"):
            grad = (pred - y) / n
            # Bypass the output activation derivative: it is already
            # folded into the expression above.
            last = self.layers[-1]
            saved_deriv = last._deriv
            last._deriv = np.ones_like(saved_deriv)
            try:
                grad_w, grad_b, grad = last.backward(grad)
            finally:
                last._deriv = saved_deriv
            grads: list[np.ndarray] = [grad_b, grad_w]  # reversed, fixed below
            for layer in reversed(self.layers[:-1]):
                grad_w, grad_b, grad = layer.backward(grad)
                grads.extend([grad_b, grad_w])
        else:
            grad = 2.0 * (pred - y) / (n * pred.shape[1])
            grads = []
            for layer in reversed(self.layers):
                grad_w, grad_b, grad = layer.backward(grad)
                grads.extend([grad_b, grad_w])
        grads.reverse()
        return loss, grads

    @property
    def params(self) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for layer in self.layers:
            out.extend(layer.params)
        return out

    def num_parameters(self) -> int:
        return int(sum(p.size for p in self.params))

    # -- training ------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 500,
        lr: float = 0.05,
        optimizer: str = "adam",
        batch_size: int | None = None,
        seed: int = 42,
        verbose_every: int = 0,
    ) -> dict[str, list[float]]:
        """Train for ``epochs`` passes over the data.

        ``batch_size=None`` means full-batch gradient descent (every
        sample, every step) -- simple and fine at this scale. Pass a
        number for mini-batch training with shuffling each epoch.
        History (loss + accuracy per epoch) is stored on the model and
        returned, ready for the ASCII dashboard.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        opt = make_optimizer(optimizer, lr)
        rng = np.random.default_rng(seed)
        self.history = {"loss": [], "accuracy": []}

        for epoch in range(1, epochs + 1):
            if batch_size is None or batch_size >= X.shape[0]:
                _, grads = self.loss_and_grads(X, y)
                opt.step(self.params, grads)
            else:
                order = rng.permutation(X.shape[0])
                for start in range(0, X.shape[0], batch_size):
                    idx = order[start : start + batch_size]
                    _, grads = self.loss_and_grads(X[idx], y[idx])
                    opt.step(self.params, grads)

            loss, _ = self.loss_and_grads(X, y)
            acc = self.accuracy(X, y)
            self.history["loss"].append(loss)
            self.history["accuracy"].append(acc)
            if verbose_every and (epoch % verbose_every == 0 or epoch == 1):
                print(f"  epoch {epoch:>5}/{epochs}  loss {loss:.4f}  accuracy {acc:.1%}")
        return self.history

    # -- inference -----------------------------------------------------------

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        if proba.shape[1] == 1:
            return (proba[:, 0] >= 0.5).astype(int)
        return np.argmax(proba, axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        """Accuracy against one-hot (multi-class) or 0/1 column targets."""
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] > 1:
            truth = np.argmax(y, axis=1)
        else:
            truth = y.reshape(-1).astype(int)
        return float(np.mean(self.predict(X) == truth))
