#!/usr/bin/env python3
# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the LQ-molecule Non-Commercial Academic Research License (see LICENSE).
"""Minimal Python SDK example for LQ-molecule."""
from __future__ import annotations

import argparse
from pathlib import Path

from lq_molecule import LQMoleculePredictor


def main() -> None:
    ap = argparse.ArgumentParser(description="LQ-Molecule Python SDK Quickstart")
    ap.add_argument("--input-pt", required=True, help="Path to input.pt")
    ap.add_argument("--out-dir", default="outputs/sdk_demo", help="Output directory")
    ap.add_argument("--model-dir", default=None, help="Local model directory or Hugging Face repo ID")
    ap.add_argument("--future-frames", type=int, default=20)
    ap.add_argument("--dt-ns", type=float, default=1.0)
    args = ap.parse_args()

    predictor = LQMoleculePredictor.from_pretrained(args.model_dir, device="cuda:0")
    result = predictor.predict_rollout(
        features_or_path=Path(args.input_pt),
        out_dir=Path(args.out_dir),
        future_frames=args.future_frames,
        dt_ns=args.dt_ns,
        seed=101,
    )
    print("Rollout completed:", result)


if __name__ == "__main__":
    main()
