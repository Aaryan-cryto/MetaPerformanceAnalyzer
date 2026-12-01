"""Original entry point, kept for compatibility: runs the meta-learning demo pipeline.

Equivalent to ``mpa demo``. Works from any working directory.
"""

import logging
from pathlib import Path

from mpa.legacy_demo import main

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    main(Path(__file__).resolve().parent)
