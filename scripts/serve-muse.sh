#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ENGINE_KV_Q8="${ENGINE_KV_Q8:-1}"
exec .venv/bin/python serve.py \
  --model models/muse-glimmer/Muse-Glimmer-1.5-30B-SHI4.gguf \
  --draft models/muse-glimmer/Muse-Glimmer-1.5-30B-DFlash2-SHI4.gguf \
  --spec-k 15 --mtp-vocab 0 \
  --temperature 1.0 --top-p 0.95 --top-k 64 \
  "$@"
