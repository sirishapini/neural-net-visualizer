"""Allow ``python -m neural_net_visualizer [demo|xor|digits]``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
