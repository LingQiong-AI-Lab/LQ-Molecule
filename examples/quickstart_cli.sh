#!/usr/bin/env bash
# Copyright (c) 2026 LingQiong AI Lab. All rights reserved.
# Licensed under the LQ-molecule Non-Commercial Academic Research License (see LICENSE).
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: bash examples/quickstart_cli.sh INPUT_PT OUT_DIR [CLI_ARGS...]" >&2
    exit 2
fi
input_pt=$1
out_dir=$2
shift 2
lq-molecule-predict --neural-only --input-pt "$input_pt" --out-dir "$out_dir" --future-frames 20 "$@"
