#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Optional ENGINE_* knobs (commented = inactive by default; override via env):
# export ENGINE_KV_Q4=1                # 1=Q4-g32 global KV (default in this script), 0=disable
# export ENGINE_KV_Q8=1                # 1=Q8 global KV (when ENGINE_KV_Q4=0)
# export ENGINE_MUSE_W4A4=64           # 32|64|128|256 HSA W4A4 FFN prefill group size
# export ENGINE_MUSE_W4A4_DN=64        # 0|32|64|128|256 down_proj group (0=FP16)
# export ENGINE_MUSE_W4A4_CLIP=1.0     # 0.1-1.0 activation clip
# export ENGINE_MUSE_W4A4_LAYERS=1-54
# export ENGINE_MUSE_W4A4_MIN_T=17
# export ENGINE_TREE_NODES=16          # DFlash-2 tree verify nodes (max 32)
# export ENGINE_TREE_MAX_BRANCH=3      # DFlash-2 tree max branch
# export ENGINE_NO_FA16=1              # 1=disable fa16 long-context attention
# export ENGINE_EAGER_KV=1             # 1=disable sparse KV

export ENGINE_KV_Q4="${ENGINE_KV_Q4:-1}"

cat >&2 <<EOF
[serve-muse-int4-multi] ENGINE_* env vars:
  ENGINE_KV_Q4=${ENGINE_KV_Q4:-unset}
  ENGINE_KV_Q8=${ENGINE_KV_Q8:-unset}              (1=Q8 KV when ENGINE_KV_Q4=0)
  ENGINE_MUSE_W4A4=${ENGINE_MUSE_W4A4:-unset}          (32|64|128|256 HSA W4A4 prefill)
  ENGINE_MUSE_W4A4_DN=${ENGINE_MUSE_W4A4_DN:-unset}       (0|32|64|128|256 down_proj, 0=FP16)
  ENGINE_MUSE_W4A4_CLIP=${ENGINE_MUSE_W4A4_CLIP:-unset}     (0.1-1.0 clip)
  ENGINE_MUSE_W4A4_LAYERS=${ENGINE_MUSE_W4A4_LAYERS:-unset}   (e.g. 1-54)
  ENGINE_MUSE_W4A4_MIN_T=${ENGINE_MUSE_W4A4_MIN_T:-unset}    (>=17)
  ENGINE_TREE_NODES=${ENGINE_TREE_NODES:-unset}         (default 16, max 32)
  ENGINE_TREE_MAX_BRANCH=${ENGINE_TREE_MAX_BRANCH:-unset}    (default 3)
  ENGINE_NO_FA16=${ENGINE_NO_FA16:-unset}            (1=disable fa16)
  ENGINE_EAGER_KV=${ENGINE_EAGER_KV:-unset}           (1=disable sparse KV)
EOF

exec .venv/bin/python serve.py \
  --model models/muse-glimmer/Muse-Glimmer-1.5-30B-FQ4.gguf \
  --draft models/muse-glimmer/Muse-Glimmer-1.5-30B-DFlash2-FQ4.gguf \
  --spec-k 15 --mtp-vocab 0 \
  --temperature 1.0 --top-p 0.95 --top-k 64 \
  --capacity 262144 \
  --session-slots 2 --session-max-tokens 131072 --kv-budget 524288 \
  "$@"
