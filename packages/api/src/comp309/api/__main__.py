"""Run the ``comp309-api`` entry point as ``python -m comp309.api``."""

import sys

from comp309.api.cli import main

if __name__ == "__main__":
    sys.exit(main())
