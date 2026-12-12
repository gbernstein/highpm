"""Put the repo root on sys.path so tests can import highpm and scripts."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
