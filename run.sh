#!/usr/bin/env bash
# Start the server: OpenAI-compatible API and web UI on http://127.0.0.1:8080
# env: PRESET=ud|int4 (default: ud)  CTX=327680  PORT=8080  HOST=127.0.0.1
#      MODELS=<folder>  MMPROJ_DIR=<folder>  LORA=<path>  TREE=1 (0 = plain chain drafts)
# Further llama-server flags can be added on the command line, e.g. ./run.sh --host 0.0.0.0 --api-key secret
set -euo pipefail
ROOT=$(dirname "$(readlink -f "$0")"); . "$ROOT/versions.env"
PRESET=${PRESET:-ud}
MODELS=${MODELS:-$ROOT/models}
MMPROJ_DIR=${MMPROJ_DIR:-$ROOT/mmproj}
BIN=${LLAMA_BIN:-$ROOT/llama.cpp/build/bin/llama-server}

if [[ $PRESET == int4 ]]; then
  MODEL_FILE="$MODELS/$TARGET"
  DRAFT_FILE="$MODELS/$DRAFT"
  MMPROJ_FILE="${MMPROJ:-$MMPROJ_DIR/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
  ALIAS="muse-glimmer-1.5-30b"
elif [[ $PRESET == ud ]]; then
  MODEL_FILE="$MODELS/$TARGET_UD"
  DRAFT_FILE="$MODELS/$DRAFT_UD"
  MMPROJ_FILE="${MMPROJ:-$MMPROJ_DIR/$MMPROJ_UD}"
  ALIAS="muse-glimmer-1.5-turbo-ud"
else
  echo "error: unknown PRESET '$PRESET' (expected 'ud' or 'int4')" >&2; exit 1
fi

[[ -x $BIN && -f $MODEL_FILE && -f $DRAFT_FILE ]] || { echo "not installed yet, run PRESET=$PRESET ./install.sh first" >&2; exit 1; }

# Adaptive draft tree (16..32 tokens) + Q4_U/Q4_US prefetch tuning
if [[ ${TREE:-1} != 0 ]]; then
  export SPEC_TREE_N=${SPEC_TREE_N:-32}
  export SPEC_TREE_GROW=${SPEC_TREE_GROW:-0.01,0.25,0.5}
fi
export GGML_CUDA_U4_PREFETCH=${GGML_CUDA_U4_PREFETCH:-2048}
export LLAMA_ARG_BATCH=${LLAMA_ARG_BATCH:-1024}
export LLAMA_ARG_UBATCH=${LLAMA_ARG_UBATCH:-256}

EXTRA_ARGS=()
if [[ -f $MMPROJ_FILE ]]; then
  EXTRA_ARGS+=(--mmproj "$MMPROJ_FILE" --image-max-tokens "${IMAGE_MAX_TOKENS:-4096}")
fi
if [[ -n ${LORA:-} && -f ${LORA:-} ]]; then
  EXTRA_ARGS+=(--lora "$LORA")
fi

exec "$BIN" \
  -m "$MODEL_FILE" \
  --model-draft "$DRAFT_FILE" \
  "${EXTRA_ARGS[@]}" \
  -ngl 999 -ngld 999 -fa on -np 1 \
  -c "${CTX:-327680}" -b "$LLAMA_ARG_BATCH" -ub "$LLAMA_ARG_UBATCH" \
  -ctk q8_0 -ctv q8_0 \
  -n -1 --no-context-shift --ctx-checkpoints 32 --cache-idle-slots \
  --spec-type draft-dflash --spec-draft-n-max "${DMAX:-15}" \
  --reasoning-budget "${REASONING_BUDGET:-16384}" \
  --reasoning-budget-message "I have enough information; answer now." \
  --jinja --temp 1.0 --top-p 0.95 --top-k 64 \
  --alias "$ALIAS" \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" "$@"
