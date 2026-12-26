#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export ENGINE_KV_Q4="${ENGINE_KV_Q4:-1}"
exec .venv/bin/python serve.py \
  --model models/muse-glimmer/Muse-Glimmer-1.5-30B-FQ4.gguf \
  --draft models/muse-glimmer/Muse-Glimmer-1.5-30B-DFlash2-FQ4.gguf \
  --spec-k 15 --mtp-vocab 0 \
  --temperature 1.0 --top-p 0.95 --top-k 64 \
  --capacity 262144 \
  --session-slots 2 --session-max-tokens 131072 --kv-budget 524288 \
  "$@"
