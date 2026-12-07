#!/usr/bin/env python3
# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the LQ-molecule Non-Commercial Academic Research License (see LICENSE).
"""Standalone online inference entry point (`python run_online.py ...` or `lq-molecule-predict ...`)."""
from __future__ import annotations

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lq_molecule.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
