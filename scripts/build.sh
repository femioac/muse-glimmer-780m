#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

clean=0
targets=()
for arg in "$@"; do
  if [[ "$arg" == "--clean" || "$arg" == "-c" ]]; then
    clean=1
  else
    targets+=("$arg")
  fi
done
if [[ ${#targets[@]} -eq 0 ]]; then
  targets=(build/engine build/spv/.stamp)
fi

cur_branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
ref_file="build/.built_branch"
if [[ "$clean" -eq 1 ]] || { [[ -f "$ref_file" ]] && [[ "$(cat "$ref_file")" != "$cur_branch" ]]; }; then
  rm -f build/*.o build/engine build/spv/.stamp
fi

make -j"$(nproc)" WITH_HSA="${WITH_HSA:-1}" "${targets[@]}"
mkdir -p build
printf '%s\n' "$cur_branch" > "$ref_file"
