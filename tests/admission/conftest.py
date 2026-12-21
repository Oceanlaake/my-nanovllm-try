import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from cachebench.cpu_engine import install_stubs  # noqa: E402
install_stubs()
