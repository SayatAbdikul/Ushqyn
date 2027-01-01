"""Compiler for the frozen Phase 14 Tang Nano image."""
import sys
from pathlib import Path

# Existing compiler modules use absolute imports from the compiler directory.
_COMPILER = str(Path(__file__).resolve().parents[1])
if _COMPILER not in sys.path:
    sys.path.insert(0, _COMPILER)
