"""Command-line demos.

    python -m neural_net_visualizer demo     # both demos, back to back
    python -m neural_net_visualizer xor      # XOR + decision boundary
    python -m neural_net_visualizer digits   # 5x5 pixel digit classifier

Add ``--optimizer sgd`` to feel the difference Adam makes, or
``--hidden 4`` to watch a too-small network struggle.
"""

from __future__ import annotations

import argparse

import numpy as np

from .data import (
    digit_data,
    one_hot,
    template_vector,
    train_test_split,
    noisy_xor,
    xor_data,
)
from .network import MLP
from .visualize import (
    confusion_matrix,
    dashboard,
    decision_boundary,
    loss_curve,
    render_pixels,
)


def run_xor(args: argparse.Namespace) -> MLP:
    print("=" * 64)
    print("DEMO 1: XOR -- the problem one straight line cannot solve")
    print("=" * 64)
    print("Output is 1 when the two inputs differ, 0 when they match.")
    print("Training on noisy clusters around the four corners, so the")
    print("decision boundary below has something real to separate.\n")

    X, y = noisy_xor(n=320, seed=args.seed)
    X_train, X_test, y_train, y_test = train_test_split(X, y, seed=args.seed)

    model = MLP([2, args.hidden, 1], hidden_activation="tanh",
                output_activation="sigmoid", seed=args.seed)
    print(f"network 2 -> {args.hidden} (tanh) -> 1 (sigmoid), "
          f"{model.num_parameters()} parameters, optimizer={args.optimizer}")
    history = model.fit(X_train, y_train, epochs=args.epochs, lr=args.lr,
                        optimizer=args.optimizer, seed=args.seed,
                        verbose_every=max(args.epochs // 5, 1))

    clean_X, clean_y = xor_data()
    print()
    print(dashboard("XOR training", history, extra={
        "test acc": f"{model.accuracy(X_test, y_test):.1%} "
                    f"({len(X_test)} held-out points)",
        "clean XOR": f"{model.accuracy(clean_X, clean_y):.0%} (the 4 exact corners)",
    }))
    print("\nLoss curve:")
    print(loss_curve(history["loss"]))
    print("\nDecision boundary (what the network learned):")
    print(decision_boundary(model, X, y))
    print("\nThe four exact corners:")
    for (a, b), target, proba in zip(clean_X, clean_y[:, 0],
                                     model.predict_proba(clean_X)[:, 0]):
        print(f"  XOR({a:.0f}, {b:.0f}) = {target:.0f}   "
              f"model says P(1) = {proba:.3f}")
    return model


def run_digits(args: argparse.Namespace) -> MLP:
    print("=" * 64)
    print("DEMO 2: 5x5 pixel digits (0-9), learned from noisy examples")
    print("=" * 64)
    print("Each training image is a hand-drawn 5x5 template with ~8% of")
    print("its pixels randomly flipped. Held-out images are never trained")
    print("on, so the test accuracy below is an honest generalisation")
    print("measure.\n")
    print("Clean template for '3':")
    print(render_pixels(template_vector(3)))

    X, labels = digit_data(n_per_class=300, flip_prob=0.08, seed=args.seed)
    X_train, X_test, y_train, y_test = train_test_split(X, labels, seed=args.seed)

    model = MLP([25, args.digits_hidden, 10], hidden_activation="relu",
                output_activation="softmax", seed=args.seed)
    print(f"\nnetwork 25 -> {args.digits_hidden} (relu) -> 10 (softmax), "
          f"{model.num_parameters()} parameters, optimizer={args.optimizer}")
    history = model.fit(
        X_train, one_hot(y_train), epochs=args.digits_epochs, lr=args.lr,
        optimizer=args.optimizer, batch_size=64, seed=args.seed,
        verbose_every=max(args.digits_epochs // 5, 1),
    )

    test_acc = model.accuracy(X_test, one_hot(y_test))
    print()
    print(dashboard("Digit training", history, extra={
        "test acc": f"{test_acc:.1%} ({len(X_test)} held-out images)",
        "train/test": f"{len(X_train)} / {len(X_test)} images",
    }))
    print("\nLoss curve:")
    print(loss_curve(history["loss"]))
    print("\nConfusion matrix on the test set (diagonal = correct):")
    print(confusion_matrix(y_test, model.predict(X_test)))

    print("\nA few held-out examples:")
    rng = np.random.default_rng(args.seed)
    for i in rng.choice(len(X_test), size=3, replace=False):
        proba = model.predict_proba(X_test[i : i + 1])[0]
        guess = int(np.argmax(proba))
        print(f"\n  true={y_test[i]}  predicted={guess}  "
              f"confidence={proba[guess]:.1%}")
        for line in render_pixels(X_test[i]).splitlines():
            print(f"    {line}")
    return model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neural-net-visualizer",
        description="Train a tiny neural network from scratch and watch "
                    "it learn, right in your terminal.",
    )
    sub = parser.add_subparsers(dest="command")

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--seed", type=int, default=42,
                       help="random seed (default: 42)")
        p.add_argument("--optimizer", choices=["adam", "sgd"], default="adam",
                       help="optimizer (default: adam)")
        p.add_argument("--lr", type=float, default=0.05,
                       help="learning rate (default: 0.05)")

    p_demo = sub.add_parser("demo", help="run both demos")
    common(p_demo)
    p_xor = sub.add_parser("xor", help="XOR demo with decision boundary")
    common(p_xor)
    p_digits = sub.add_parser("digits", help="5x5 pixel digit classifier")
    common(p_digits)

    for p in (p_demo, p_xor, p_digits):
        p.add_argument("--epochs", type=int, default=300,
                       help="XOR training epochs (default: 300)")
        p.add_argument("--hidden", type=int, default=8,
                       help="XOR hidden units (default: 8)")
        p.add_argument("--digits-epochs", type=int, default=50,
                       help="digit training epochs (default: 50)")
        p.add_argument("--digits-hidden", type=int, default=32,
                       help="digit hidden units (default: 32)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:  # bare invocation = full demo with defaults
        args = parser.parse_args(["demo"])
    command = args.command
    if command in ("demo", "xor"):
        run_xor(args)
    if command == "demo":
        print()
    if command in ("demo", "digits"):
        run_digits(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
