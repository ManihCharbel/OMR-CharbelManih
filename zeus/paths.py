"""Resolve pinned local upstream sources without installing or changing them."""
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
for path in (BASE/'upstream/src', BASE/'upstream-lmx/src', ROOT/'common'):
    sys.path.insert(0, str(path))
