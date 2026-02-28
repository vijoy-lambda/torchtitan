#!/usr/bin/env bash
set -e
ROOT="${TORCHTITAN_ROOT:-/workspace}"
EXTRA_ARGS=()
[ "${DISABLE_TORCH_COMPILE:-}" = "1" ] && EXTRA_ARGS+=(--job.disable_torch_compile)

# If repo not present, clone LambdaLabsML/torchtitan (main) into ROOT (clone to temp then copy so ROOT can be non-empty, e.g. NGC /workspace)
if ! [ -f "$ROOT/requirements.txt" ]; then
  echo "Cloning https://github.com/LambdaLabsML/torchtitan (main) into $ROOT ..."
  apt-get update -qq && apt-get install -y --no-install-recommends ca-certificates git
  CLONE_DIR=$(mktemp -d)
  git clone --depth 1 --branch main https://github.com/LambdaLabsML/torchtitan.git "$CLONE_DIR"
  cp -a "$CLONE_DIR"/. "$ROOT"/
  rm -rf "$CLONE_DIR"
fi
cd "$ROOT"

# Use a venv when possible (avoids PEP 668 on distros that restrict system pip). NGC images often lack ensurepip; then use system Python.
if python3 -m venv .venv 2>/dev/null; then
  echo "Using virtual environment .venv"
  # shellcheck source=/dev/null
  source .venv/bin/activate
else
  echo "Using system Python (venv creation skipped)"
fi

# Dependencies: use image's torch when present (NGC), else install torch cu128; then requirements, torchao, editable install
if ! python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
  pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
fi
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir torchao
pip install --no-cache-dir -e .

# Optional: download HuggingFace tokenizer if HF_TOKEN and HF_REPO_ID are set (e.g. for Llama: meta-llama/Llama-3.1-8B)
if [ -n "${HF_TOKEN:-}" ] && [ -n "${HF_REPO_ID:-}" ]; then
  MODEL_NAME="${HF_REPO_ID##*/}"
  ASSETS_DIR="assets/hf/${MODEL_NAME}"
  if ! [ -d "$ASSETS_DIR" ] || ! [ -f "$ASSETS_DIR/tokenizer.json" ] && ! [ -f "$ASSETS_DIR/tokenizer.model" ]; then
    echo "Downloading tokenizer from ${HF_REPO_ID} to ${ASSETS_DIR} ..."
    mkdir -p assets/hf
    python scripts/download_hf_assets.py --repo_id "$HF_REPO_ID" --assets tokenizer --hf_token "$HF_TOKEN" --local_dir assets/hf/
  fi
fi

exec torchrun --nproc-per-node=gpu -m torchtitan.train --job.config-file /config/config.toml "${EXTRA_ARGS[@]}" "$@"
