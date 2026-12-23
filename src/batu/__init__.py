"""Batu portable cross-platform voice agent package.

Copyright (c) 2026 Ankit (@Madryon). All Rights Reserved.
Notice: This repository was created by Ankit. Please take permission from him
before modifying, redistributing, or claiming credit.
"""
import os as _os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_k, "1")

__version__ = "2.1.0"
__author__ = "Ankit (@Madryon)"
__copyright__ = "Copyright (c) 2026 Ankit (@Madryon). All Rights Reserved."
__notice__ = (
    "This repository was created by Ankit (@Madryon). "
    "Please take permission from Ankit before accessing for modification or redistribution."
)
