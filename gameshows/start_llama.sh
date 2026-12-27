#!/usr/bin/env bash
# Start one verified Qwen instance in a transient user service on Linux.
set -euo pipefail
cd "${1:?Specify a directory with llama.cpp and Qwen3-8B-Q4_K_M.gguf}"
model=Qwen3-8B-Q4_K_M.gguf
digest=d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785
echo "$digest  $model" | sha256sum -c -
exec systemd-run --user --unit=jeopardy-llama --collect --working-directory="$PWD" \
    "$PWD/llama.cpp/build/bin/llama-server" -m "$PWD/$model" \
    -ngl 99 -c 4096 -np 1 -t 6 --host 127.0.0.1 --port 18789 \
    --alias "Qwen3-8B-Q4_K_M-${digest:0:12}" --no-webui
