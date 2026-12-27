#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Optional ENGINE_* knobs (commented = inactive by default; override via env):
# export ENGINE_KV_Q8=1                # 1=Q8 global KV (default in this script), 0=FP16
# export ENGINE_KV_Q4=1                # 1=Q4-g32 global KV (overrides Q8)
# export ENGINE_TREE_NODES=16          # DFlash-2 tree verify nodes (max 32)
# export ENGINE_TREE_MAX_BRANCH=3      # DFlash-2 tree max branch
# export ENGINE_NO_FA16=1              # 1=disable fa16 long-context attention
# export ENGINE_EAGER_KV=1             # 1=disable sparse KV

export ENGINE_KV_Q8="${ENGINE_KV_Q8:-1}"

cat >&2 <<EOF
[serve-muse] ENGINE_* env vars:
  ENGINE_KV_Q8=${ENGINE_KV_Q8:-unset}
  ENGINE_KV_Q4=${ENGINE_KV_Q4:-unset}              (1=Q4 global KV)
  ENGINE_TREE_NODES=${ENGINE_TREE_NODES:-unset}         (default 16, max 32)
  ENGINE_TREE_MAX_BRANCH=${ENGINE_TREE_MAX_BRANCH:-unset}    (default 3)
  ENGINE_NO_FA16=${ENGINE_NO_FA16:-unset}            (1=disable fa16)
  ENGINE_EAGER_KV=${ENGINE_EAGER_KV:-unset}           (1=disable sparse KV)
EOF

exec .venv/bin/python serve.py \
  --model models/muse-glimmer/Muse-Glimmer-1.5-30B-SHI4.gguf \
  --draft models/muse-glimmer/Muse-Glimmer-1.5-30B-DFlash2-SHI4.gguf \
  --spec-k 15 --mtp-vocab 0 \
  --temperature 1.0 --top-p 0.95 --top-k 64 \
  "$@"
