#!/usr/bin/env bash
# =============================================================================
#  Memory Gates — Environment Setup Script
#  Usage: bash scripts/setup_env.sh [--update]
#
#  Creates (or updates) the 'memory-gates' conda environment from
#  environment.yml, ensuring bit-for-bit reproducibility across machines.
# =============================================================================

set -euo pipefail

ENV_NAME="memory-gates"
ENV_FILE="environment.yml"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ── Colour helpers ───────────────────────────────────────────────────────────
GREEN='\033[0;32m'; YELLOW='\033[1;33m'; RED='\033[0;31m'; NC='\033[0m'
info()  { echo -e "${GREEN}[INFO]${NC}  $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error() { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ── Sanity checks ────────────────────────────────────────────────────────────
command -v conda &>/dev/null || error "conda not found. Install Miniconda/Anaconda first."
cd "${REPO_ROOT}"
[[ -f "${ENV_FILE}" ]] || error "${ENV_FILE} not found in repo root."

# ── Create or update environment ─────────────────────────────────────────────
UPDATE=false
[[ "${1:-}" == "--update" ]] && UPDATE=true

if conda env list | grep -qE "^${ENV_NAME}\s"; then
    if $UPDATE; then
        info "Updating existing '${ENV_NAME}' environment..."
        conda env update --name "${ENV_NAME}" --file "${ENV_FILE}" --prune
    else
        warn "Environment '${ENV_NAME}' already exists. Run with --update to refresh."
    fi
else
    info "Creating conda environment '${ENV_NAME}' from ${ENV_FILE}..."
    conda env create --file "${ENV_FILE}"
fi

# ── Activate hint ────────────────────────────────────────────────────────────
info "Done. Activate with:"
echo ""
echo "    conda activate ${ENV_NAME}"
echo ""
info "Then install the project in editable mode (if not already):"
echo ""
echo "    pip install -e ."
echo ""
