# Neural Net Visualizer 🧠

A tiny neural network **built from scratch in Python + NumPy** — no PyTorch,
no TensorFlow, no autograd — with an ASCII training dashboard so you can
*watch it learn* right in your terminal: loss sparklines, loss curves, a
decision-boundary map, and a confusion matrix.

It solves two classic problems:

1. **XOR** — the problem a single straight line can never solve, which is
   exactly why hidden layers exist.
2. **5×5 pixel digits (0–9)** — a small image classifier trained on noisy
   synthetic digits, evaluated on held-out images it never trained on.

Everything (layers, activations, backpropagation, SGD, Adam) is hand-derived
and readable in one core file: [`neural_net_visualizer/network.py`](neural_net_visualizer/network.py).

## Quick start

Requires Python 3.10+ and NumPy — that's the only dependency.

```bash
git clone <this-repo>
cd neural-net-visualizer
pip install numpy          # or: pip install -e .

python -m neural_net_visualizer demo     # both demos (~2 seconds)
python -m neural_net_visualizer xor      # just XOR + decision boundary
python -m neural_net_visualizer digits   # just the digit classifier
```

If you ran `pip install -e .`, the same demos are available as
`neural-net-visualizer demo|xor|digits`.

## What it actually does (measured, seed 42)

These numbers are from a real run of `python -m neural_net_visualizer demo`
on this code — rerun it and you'll get the same output, because every
random draw is seeded.

| Demo | Network | Parameters | Train accuracy | Held-out test accuracy |
|---|---|---|---|---|
| XOR (noisy clusters) | 2 → 8 (tanh) → 1 (sigmoid) | 33 | 100.0% | **100.0%** (80 points) |
| 5×5 digits | 25 → 32 (ReLU) → 10 (softmax) | 1,162 | 98.8% | **96.0%** (750 images) |

XOR training dashboard from that run:

```text
╭─ XOR training ─────────────────────────────────────────╮
│ loss      ██▆▄▂▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁▁ │
│           0.6837 -> 0.0014   (300 epochs)              │
│ accuracy  ▁▃▇█████████████████████████████████████████ │
│           72.9% -> 100.0% (train)                      │
│ test acc   100.0% (80 held-out points)                 │
│ clean XOR  100% (the 4 exact corners)                  │
╰────────────────────────────────────────────────────────╯
```

And the decision boundary it learned — shading is P(class 1), the `0`/`1`
characters are data points. Notice the two diagonal bands: that's the
non-linear boundary XOR needs, carved out by the hidden layer.

```text
+-------------------------------------------------+
|@@@@@@@@@@@@@@%%%##****++++++===--:.             |
|@@@@@@@@@@@@@@@@@%%###***+++==-::.               |
|@@@@@@@@@@@@@@@@@@@@%%##*++=-:..                 |
|@@@@@@@@@@@@@@@@@@@@@@%##+=-..                   |
|@@@@@@@@@@@@@@@@@@@@@@@%#+-.    00               |
|@@@@@@@@@@11@1@@1@@@@@@@#=.  0 00                |
|%%@@@@@@@@1@@1@1111@@@@@#:     00000   0         |
|##%%@@@@@@@111@1@1@@@11%+.    000 00             |
|####%%%@@@@@1@@@@@@@@@@#=.   0   000          ...|
|*######%%%@@@@@@@@@@@%#*=-..       0    ......:::|
|*********++++++++++++++++==++++***###**++==---:::|
|****++=-:..     00  .:-=*#%@@@@1@@@@@@@@@%#*++=--|
|*++=-:..   0    0     .=#@@@@@@@@1@@@@@@@@@@%#*++|
|==-:.      00   00 0  .+%@@@1@@1111@@1@@@@@@@@@%#|
|:.             0  0   .=%@@@@@@@1@111@@1@@@@@@@@@%#|
|            0 000     .=#@@@@@@@@1@@@@1@@@@@@@@@@|
|                  0  .:-+#%@@@@1@@@1@@@@@@@@@@@@@|
|                  ..::-=+*#%@@@@@@@@@@@@@@@@@@@@@|
|                ...:::---==+*#%@@@@@@@@@@@@@@@@@@|
|             ...:::::------==+*#%@@@@@@@@@@@@@@@@|
|          ...::::::----------==+*#%@@@@@@@@@@@@@@|
+-------------------------------------------------+
  shading = P(class 1):  ' ' low ... '@' high;  0/1 = data points
```

The digit demo prints its own dashboard, loss curve, a confusion matrix
(the interesting mistakes are 6↔8↔9 — at 5×5 with flipped pixels they
genuinely look alike), and a few held-out examples rendered as pixels:

```text
╭─ Digit training ───────────────────────────────────────╮
│ loss      █▅▄▆▄▄▂▄▂▄▂▃▃▃▄▅▂▁▁▂▃▃▂▁▁▂▁▂▂▁▂▄▃▃▂▂▁▃▁▃▂▆▁▁ │
│           0.1313 -> 0.0362   (50 epochs)               │
│ accuracy  ▁▄▅▃▄▄▆▅▇▅▇▆▆▆▄▄▇██▇▆▆▆▇▇▇█▇▆▇▆▅▆▆▇▆▇▆█▅▇▄██ │
│           95.4% -> 98.8% (train)                       │
│ test acc   96.0% (750 held-out images)                 │
│ train/test 2250 / 750 images                           │
╰────────────────────────────────────────────────────────╯
```

## How it works

```mermaid
flowchart LR
    X["inputs X"] --> L1["Dense layer<br/>x @ W + b"]
    L1 --> A1["activation<br/>tanh / ReLU / sigmoid"]
    A1 --> L2["Dense layer"]
    L2 --> A2["output<br/>sigmoid / softmax"]
    A2 --> Loss["loss<br/>cross-entropy"]
    Loss -. "backprop: chain rule,<br/>layer by layer" .-> L2
    Loss -. "gradients" .-> L1
    L1 -. "optimizer step<br/>SGD / Adam" .-> L1
```

The training loop, in plain words:

1. **Forward pass** — push the data through the layers to get predictions.
2. **Loss** — one number for "how wrong are we?" (binary cross-entropy for
   XOR, categorical cross-entropy for digits, MSE available for regression).
3. **Backpropagation** — apply the chain rule backwards through the layers
   to get a gradient for every weight and bias. For sigmoid/softmax paired
   with cross-entropy, the output-layer gradient simplifies beautifully to
   `prediction − target`.
4. **Optimizer step** — nudge every parameter against its gradient.
   **SGD** (with momentum) uses one learning rate for everything; **Adam**
   keeps running averages of each gradient and its square, giving every
   parameter its own effective step size.
5. Repeat for a few hundred **epochs** (full passes over the data), recording
   loss and accuracy each epoch for the dashboard.

```text
   XOR network (2 -> 8 -> 1)          Digit network (25 -> 32 -> 10)

   x1 ──┬──●──┐                        25 pixels ──●──┐
        │  ●  │                                     ●  │
   x2 ──┼──●──┼──● P(class 1)                       ●  ├──● 10 digit
        │  ●  │        (8 hidden                    ⋮  │    probabilities
        └──●──┘         tanh units)                 ●──┘    (softmax)
```

## Use it as a library

```python
from neural_net_visualizer import MLP, noisy_xor, dashboard, decision_boundary

X, y = noisy_xor(n=320, seed=42)
model = MLP([2, 8, 1], hidden_activation="tanh",
            output_activation="sigmoid", seed=42)
history = model.fit(X, y, epochs=300, lr=0.05, optimizer="adam")

print(dashboard("XOR", history))
print(decision_boundary(model, X, y))
print("accuracy:", model.accuracy(X, y))
```

`MLP` options: any layer sizes (e.g. `[25, 64, 32, 10]`), hidden activation
`tanh` / `relu` / `sigmoid`, output `sigmoid` (binary) / `softmax`
(multi-class) / `linear` (regression, MSE loss), full-batch or mini-batch
training (`batch_size=64`), and `optimizer="adam"` or `"sgd"`.

## Experiments to try

```bash
# SGD instead of Adam — watch it need more epochs to get there
python -m neural_net_visualizer xor --optimizer sgd --lr 0.2 --epochs 800

# A hidden layer that's too small, and one that's oversized
python -m neural_net_visualizer xor --hidden 2
python -m neural_net_visualizer xor --hidden 32

# Different random seed / learning rate
python -m neural_net_visualizer digits --seed 7 --lr 0.01
```

(For reference, the SGD command above also reaches 100% test accuracy on
XOR in this setup — it just takes the longer run to get its loss down.)

## Project structure

```text
neural-net-visualizer/
├── neural_net_visualizer/
│   ├── network.py     # Dense layers, activations, backprop, SGD + Adam, MLP
│   ├── data.py        # XOR clusters + 5x5 digit templates with pixel noise
│   ├── visualize.py   # sparkline, loss curve, decision boundary, dashboard
│   └── cli.py         # demo / xor / digits commands
├── tests/             # unittest suite (see below)
├── pyproject.toml
└── README.md
```

## Tests

```bash
python -m unittest discover -s tests -v
```

18 tests, ~3 seconds. They cover the things that matter:

- **XOR is actually learned** (100% on the clean corners, ≥95% held out),
  with both Adam and SGD.
- **Gradient checking** — backprop gradients are compared against numerical
  differentiation for both the binary and multi-class setups, so the
  hand-derived maths is verified, not just plausible.
- **Digit classifier generalises** (≥90% on held-out noisy images).
- **Visualisations render correctly** — sparkline direction, loss-curve
  shape, decision-boundary grid dimensions, dashboard box alignment.
- Dataset shapes/ranges, template distinctness, seed reproducibility, and
  invalid-config rejection.

## Honest limitations

- The digits are **synthetic** (hand-drawn 5×5 templates + pixel flips), not
  MNIST — the point is a self-contained demo with no downloads, and the
  held-out split keeps the accuracy number honest for that task.
- It's a teaching-scale MLP: dense layers only, no convolutions, no GPU,
  no model saving/loading. For real work you'd use PyTorch — but now you'd
  know what it's doing under the hood.

## License

MIT — see [LICENSE](LICENSE).
