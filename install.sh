#!/usr/bin/env bash
# Build the patched llama.cpp (glimmer-turbo + Q4_US layered patch) and optionally download model files.
# Safe to run again: finished steps are skipped.
#   ./install.sh                  build + download default preset (PRESET=ud or int4)
#   ./install.sh --build-only     build llama-server only, skip model downloads
# env: PRESET=ud|int4 (default: ud)  MODELS=<folder>  MMPROJ_DIR=<folder>  JOBS=<build jobs>  NVCC=<path to nvcc>
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"; . ./versions.env
PRESET=${PRESET:-ud}
MODELS=${MODELS:-$PWD/models}
MMPROJ_DIR=${MMPROJ_DIR:-$PWD/mmproj}
JOBS=${JOBS:-$(( $(nproc) > 8 ? 8 : $(nproc) ))}
die() { echo "error: $*" >&2; exit 1; }

for c in git cmake curl sha256sum c++ nvidia-smi; do command -v "$c" >/dev/null || die "'$c' is missing, install it first"; done
NVCC=${NVCC:-$(command -v nvcc || ls /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null | head -1 || true)}
[[ -x $NVCC ]] || die "nvcc not found: install the CUDA toolkit, or set NVCC=/path/to/nvcc"
IFS=', ' read -r cap mem < <(nvidia-smi --query-gpu=compute_cap,memory.total --format=csv,noheader,nounits | head -1)
arch=${cap/./}
(( arch >= 80 )) || die "this GPU is compute capability $cap; the kernels need 8.0 or newer (RTX 30 series and up)"
(( arch == 86 )) || echo "note: only tested on compute capability 8.6 (RTX 3090), yours is $cap"
(( mem >= 23000 )) || echo "warning: the GPU has $mem MiB, the model needs about 19 to 22.5 GB. It will probably not fit."

if [[ ! -d llama.cpp/.git ]]; then
  echo "== fetching llama.cpp ${LLAMA_COMMIT:0:9}"
  rm -rf llama.cpp.tmp; git init -q llama.cpp.tmp
  git -C llama.cpp.tmp fetch -q --depth 1 "$LLAMA_REPO" "$LLAMA_COMMIT"
  git -C llama.cpp.tmp -c advice.detachedHead=false -c core.autocrlf=false checkout -q FETCH_HEAD
  mv llama.cpp.tmp llama.cpp
fi

sum=$(cat patches/glimmer-turbo.patch patches/glimmer-w8-attn.patch patches/q4-us.patch | sha256sum | cut -d' ' -f1)
if [[ $(cat llama.cpp/.glimmer-turbo 2>/dev/null || true) != "$sum" ]]; then
  echo "== applying layered patches (glimmer-turbo.patch + glimmer-w8-attn.patch + q4-us.patch)"
  git -C llama.cpp reset -q --hard "$LLAMA_COMMIT"
  git -C llama.cpp clean -fdq -e build
  git -C llama.cpp apply --whitespace=nowarn ../patches/glimmer-turbo.patch
  git -C llama.cpp apply --whitespace=nowarn ../patches/glimmer-w8-attn.patch
  git -C llama.cpp apply --whitespace=nowarn ../patches/q4-us.patch
  echo "$sum" > llama.cpp/.glimmer-turbo
fi

echo "== building with $JOBS jobs (the CUDA kernels take 5 to 20 minutes the first time)"
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" -DCMAKE_CUDA_COMPILER="$NVCC" > build.log 2>&1 || { tail -20 build.log; die "configure failed, see build.log"; }
cmake --build llama.cpp/build -j "$JOBS" --target llama-server >> build.log 2>&1 || { grep -iE 'error' build.log | tail -20; die "build failed, see build.log"; }

get_verified() { # <url> <dest> <sha256>
  if [[ ! -f $2 ]]; then
    echo "== downloading $(basename "$2")"
    curl -fL --retry 5 -C - -o "$2.part" "$1"
    echo "== checking $(basename "$2")"
    echo "$3  $2.part" | sha256sum -c --quiet || die "$2.part is damaged, delete it and run this again"
    mv "$2.part" "$2"
  fi
}

if [[ ${1:-} != --build-only ]]; then
  mkdir -p "$MODELS"
  if [[ $PRESET == int4 ]]; then
    echo "== downloading Meta INT4 preset to $MODELS"
    get_verified "$HF_BASE/$TARGET" "$MODELS/$TARGET" "$TARGET_SHA"
    get_verified "$HF_BASE/$DRAFT" "$MODELS/$DRAFT" "$DRAFT_SHA"
  elif [[ $PRESET == ud ]]; then
    mkdir -p "$MMPROJ_DIR"
    HF_CLI=$(command -v hf || command -v huggingface-cli || true)
    [[ -n $HF_CLI ]] || die "install huggingface_hub ('pip install -U huggingface_hub') or place $TARGET_UD, $DRAFT_UD, $MMPROJ_UD in $MODELS / $MMPROJ_DIR and run with --build-only"
    echo "== downloading Unsloth UD-Q4_K_XL + Q4_K_M preset from $UNSLOTH_HF_REPO"
    [[ -f $MODELS/$TARGET_UD ]] || "$HF_CLI" download "$UNSLOTH_HF_REPO" "$TARGET_UD" --local-dir "$MODELS"
    [[ -f $MODELS/$DRAFT_UD ]] || "$HF_CLI" download "$UNSLOTH_HF_REPO" "$DRAFT_UD" --local-dir "$MODELS"
    [[ -f $MMPROJ_DIR/$MMPROJ_UD ]] || "$HF_CLI" download "$UNSLOTH_HF_REPO" "$MMPROJ_UD" --local-dir "$MMPROJ_DIR"
  else
    die "unknown PRESET '$PRESET' (expected 'ud' or 'int4')"
  fi
fi
echo "done. Start it with PRESET=$PRESET ./run.sh"
