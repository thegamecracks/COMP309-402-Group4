"""Run the ``comp309-predictor`` entry point as ``python -m comp309.predictor``."""

import sys

from comp309.predictor.cli import main

if __name__ == "__main__":
    sys.exit(main())
