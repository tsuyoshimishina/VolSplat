#!/usr/bin/env bash
# VolSplat Environment Setup Script
# Sets up a conda environment for zero-shot 3DGS generation:
#   volsplat (Python 3.10, PyTorch 2.4, CUDA 12.1, MinkowskiEngine)
#
# Prerequisites:
#   - mamba or conda
#
# Usage:
#   ./setup.sh          # full setup
#   ./setup.sh --check  # verify installation

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ──────────────────────────────────────────────
# 1. Utility functions
# ──────────────────────────────────────────────

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info()  { echo -e "${BLUE}[INFO]${NC}  $*"; }
log_ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
log_warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
log_error() { echo -e "${RED}[ERROR]${NC} $*"; }

ENV_NAME="volsplat"
MODEL_URL="https://huggingface.co/lhmd/VolSplat/resolve/main/volsplat-re10k-256x256.ckpt"
MODEL_DIR="${SCRIPT_DIR}/models"
MODEL_FILE="${MODEL_DIR}/volsplat-re10k-256x256.ckpt"
BUILD_LOG="${SCRIPT_DIR}/build.log"

CONDA_CMD=""
CONDA_ENVS_DIR=""

detect_conda() {
    if command -v mamba &>/dev/null; then
        CONDA_CMD="mamba"
    elif command -v conda &>/dev/null; then
        CONDA_CMD="conda"
    else
        log_error "Neither mamba nor conda found. Please install miniforge or miniconda."
        exit 1
    fi
    CONDA_ENVS_DIR="$(conda info --base 2>/dev/null | tr -d '[:space:]')/envs"
    log_info "Using $CONDA_CMD (envs: $CONDA_ENVS_DIR)"
}

env_exists() {
    local name="$1"
    [ -d "${CONDA_ENVS_DIR}/${name}" ]
}

create_env() {
    local name="$1"
    local python_version="$2"
    if env_exists "$name"; then
        log_warn "Environment '$name' already exists — skipping creation"
    else
        log_info "Creating environment '$name' (Python $python_version)..."
        $CONDA_CMD create -y -n "$name" python="$python_version" --quiet
        log_ok "Created '$name'"
    fi
}

pip_in_env() {
    local env="$1"; shift
    (cd "$SCRIPT_DIR" && "${CONDA_ENVS_DIR}/${env}/bin/pip" "$@")
}

python_in_env() {
    local env="$1"; shift
    "${CONDA_ENVS_DIR}/${env}/bin/python" "$@"
}

conda_install() {
    local env="$1"; shift
    $CONDA_CMD install -y -n "$env" "$@"
}

# ──────────────────────────────────────────────
# 2. Prerequisite checks
# ──────────────────────────────────────────────

check_prerequisites() {
    log_info "Checking prerequisites..."

    if [ ! -f "${SCRIPT_DIR}/requirements.txt" ] || [ ! -d "${SCRIPT_DIR}/MinkowskiEngine" ]; then
        log_error "requirements.txt or MinkowskiEngine/ not found — is this the VolSplat root?"
        exit 1
    fi

    if ! command -v nvidia-smi &>/dev/null; then
        log_warn "nvidia-smi not found — GPU-dependent builds may fail"
    fi

    detect_conda
    log_ok "Prerequisites OK"
}

# ──────────────────────────────────────────────
# 3. Environment setup
# ──────────────────────────────────────────────

setup_volsplat() {
    local ENV="$ENV_NAME"
    log_info "Setting up $ENV..."
    create_env "$ENV" 3.10 || return 1

    # 1. PyTorch + xformers (cu121)
    log_info "[$ENV] Installing PyTorch (cu121)..."
    pip_in_env "$ENV" install \
        torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 xformers==0.0.27.post2 \
        --index-url https://download.pytorch.org/whl/cu121 || return 1

    # 2. CUDA toolkit + C++ toolchain + build dependencies (install together to resolve dependencies at once)
    log_info "[$ENV] Installing CUDA toolkit 12.1.1, GCC toolchain, openblas..."
    conda_install "$ENV" \
        -c "nvidia/label/cuda-12.1.1" -c conda-forge \
        cuda-toolkit cuda-version=12.1 \
        gxx_linux-64=11 sysroot_linux-64=2.17 \
        openblas || return 1
    pip_in_env "$ENV" install ninja || return 1
    log_ok "[$ENV] CUDA toolkit, GCC, openblas, ninja installed"

    # 3. Python dependencies
    log_info "[$ENV] Installing requirements.txt..."
    pip_in_env "$ENV" install -r "${SCRIPT_DIR}/requirements.txt" || return 1

    # 4. Prepare environment for building native CUDA extensions
    : > "$BUILD_LOG"  # truncate log file
    local ENV_PREFIX="${CONDA_ENVS_DIR}/${ENV}"
    export CUDA_HOME="${ENV_PREFIX}"
    export PATH="${ENV_PREFIX}/bin:${PATH}"
    # conda cuda-toolkit puts headers under targets/x86_64-linux/include/ instead of include/
    # CPATH makes them visible to the C++ compiler (nvcc finds them on its own)
    export CPATH="${ENV_PREFIX}/include:${ENV_PREFIX}/targets/x86_64-linux/include:${CPATH:-}"

    # nvtx3/nvToolsExt.h is needed by MinkowskiEngine but not shipped in conda's include/
    # Symlink from pip's nvidia-nvtx package (only the C header, not nvtx3.hpp which conflicts)
    local NVTX_SRC="${ENV_PREFIX}/lib/python3.10/site-packages/nvidia/nvtx/include/nvtx3"
    local NVTX_DST="${ENV_PREFIX}/include/nvtx3"
    if [ -d "$NVTX_SRC" ] && [ ! -e "$NVTX_DST" ]; then
        ln -s "$NVTX_SRC" "$NVTX_DST"
        log_info "[$ENV] Symlinked nvtx3 headers into include/"
    fi
    export LIBRARY_PATH="${ENV_PREFIX}/lib:${LIBRARY_PATH:-}"

    # Suppress C++ warnings (-w for gcc, -Xcompiler -w for nvcc)
    export CFLAGS="-w ${CFLAGS:-}"
    export CXXFLAGS="-w ${CXXFLAGS:-}"
    export NVCC_PREPEND_FLAGS="-Xcompiler -w"

    # 5. Native CUDA extensions
    #    --no-build-isolation is required so that the build process can link against the installed torch
    log_info "[$ENV] Building diff-gaussian-rasterization... (log: $BUILD_LOG)"
    pip_in_env "$ENV" install --no-build-isolation \
        "git+https://github.com/dcharatan/diff-gaussian-rasterization-modified" \
        >> "$BUILD_LOG" 2>&1 || { log_error "Build failed — see $BUILD_LOG"; return 1; }

    # 6. MinkowskiEngine
    log_info "[$ENV] Building MinkowskiEngine... (log: $BUILD_LOG)"
    (
        cd "${SCRIPT_DIR}/MinkowskiEngine"
        python_in_env "$ENV" setup.py install \
            --force_cuda --cuda_home="${ENV_PREFIX}" --blas=openblas
    ) >> "$BUILD_LOG" 2>&1 || { log_error "Build failed — see $BUILD_LOG"; return 1; }

    # 7. Model download
    if [ -f "$MODEL_FILE" ]; then
        log_info "[$ENV] Model checkpoint already present — skipping download"
    else
        log_info "[$ENV] Downloading VolSplat model checkpoint..."
        mkdir -p "$MODEL_DIR"
        wget -q --show-progress -O "$MODEL_FILE" "$MODEL_URL" || return 1
        log_ok "[$ENV] Model downloaded"
    fi

    log_ok "$ENV setup complete"
}

# ──────────────────────────────────────────────
# 4. Environment check (--check)
# ──────────────────────────────────────────────

try_import() {
    local env="$1"; shift
    "${CONDA_ENVS_DIR}/${env}/bin/python" -c "$*" 2>/dev/null
}

check_volsplat() {
    local ENV="$ENV_NAME"
    try_import "$ENV" "
import torch
assert torch.cuda.is_available(), 'CUDA not available'
import MinkowskiEngine as ME
import e3nn, einops
print(f'OK (torch {torch.__version__}, CUDA {torch.version.cuda}, ME {ME.__version__})')
"
}

run_checks() {
    echo ""
    echo "╔══════════════════════════════════════╗"
    echo "║      VolSplat Environment Check      ║"
    echo "╚══════════════════════════════════════╝"
    echo ""

    if ! env_exists "$ENV_NAME"; then
        log_error "$ENV_NAME — not found"
        return 1
    fi

    local result
    result=$( check_volsplat 2>&1 ) && {
        log_ok "$ENV_NAME — $result"
    } || {
        log_error "$ENV_NAME — FAIL"
        if [ -n "$result" ]; then
            echo "       $result"
        fi
        return 1
    }

    # Model checkpoint
    if [ -f "$MODEL_FILE" ]; then
        log_ok "Model checkpoint — present"
    else
        log_warn "Model checkpoint — not found ($MODEL_FILE)"
    fi

    echo ""
    log_ok "All checks passed"
}

# ──────────────────────────────────────────────
# 5. Main
# ──────────────────────────────────────────────

main() {
    echo ""
    echo "╔══════════════════════════════════════╗"
    echo "║       VolSplat Environment Setup     ║"
    echo "╚══════════════════════════════════════╝"
    echo ""

    check_prerequisites

    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

    if setup_volsplat; then
        echo ""
        echo "╔══════════════════════════════════════╗"
        echo "║           Setup Summary              ║"
        echo "╚══════════════════════════════════════╝"
        echo ""
        log_ok "Succeeded: $ENV_NAME"
        echo ""
        echo "Next steps:"
        echo "  1. Activate the environment:"
        echo "       conda activate $ENV_NAME"
        echo "  2. Verify the installation:"
        echo "       ./setup.sh --check"
        echo "  3. Run inference:"
        echo "       python -m src.main +experiment=volsplat ..."
        echo ""
    else
        echo ""
        echo "╔══════════════════════════════════════╗"
        echo "║           Setup Summary              ║"
        echo "╚══════════════════════════════════════╝"
        echo ""
        log_error "Failed: $ENV_NAME"
        echo ""
        return 1
    fi
}

# Entry point: dispatch --check or run main setup
if [ "${1:-}" = "--check" ]; then
    detect_conda
    run_checks
else
    main "$@"
fi
