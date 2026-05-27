#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_DIR="${ROOT_DIR}/third_party"
APPWORLD_DIR="${APPWORLD_DIR:-${THIRD_PARTY_DIR}/appworld}"
ENV_NAME="${ENV_NAME:-preping-appworld}"
APPWORLD_REPO_URL="${APPWORLD_REPO_URL:-https://github.com/StonyBrookNLP/appworld.git}"
APPWORLD_DATA_MODE="${APPWORLD_DATA_MODE:-minimal}"
DOWNLOAD_APPWORLD_DATA="${DOWNLOAD_APPWORLD_DATA:-1}"

export APPWORLD_ROOT="${APPWORLD_DIR}"
export APPWORLD_API_DOCS_DIR="${APPWORLD_ROOT}/data/api_docs/standard"

mkdir -p "${THIRD_PARTY_DIR}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required but was not found on PATH." >&2
  exit 1
fi

if [ ! -d "${APPWORLD_DIR}/.git" ]; then
  git clone "${APPWORLD_REPO_URL}" "${APPWORLD_DIR}"
  if command -v git-lfs >/dev/null 2>&1; then
    git -C "${APPWORLD_DIR}" lfs pull
  fi
fi

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -n "${ENV_NAME}" python=3.11 -y
fi

CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d"
cat > "${CONDA_PREFIX}/etc/conda/activate.d/preping_appworld.sh" <<EOF
export APPWORLD_ROOT="${APPWORLD_ROOT}"
export APPWORLD_API_DOCS_DIR="${APPWORLD_API_DOCS_DIR}"
EOF

python -m pip install --upgrade pip
python -m pip install -e "${ROOT_DIR}"
python -m pip install -e "${APPWORLD_DIR}"

(
  cd "${APPWORLD_DIR}"
  appworld install --repo
)

if [ "${DOWNLOAD_APPWORLD_DATA}" = "1" ]; then
  appworld download data --root "${APPWORLD_ROOT}" --mode "${APPWORLD_DATA_MODE}" --with-setup
fi

python - <<'PY'
from appworld import path_store
import appworld
import preping

print("preping:", preping.__file__)
print("appworld:", appworld.__file__)
print("appworld data:", path_store.data)
PY

cat <<EOF

Setup complete.

Activate with:
  conda activate ${ENV_NAME}

Optional AppWorld docs override:
  export APPWORLD_API_DOCS_DIR=${APPWORLD_API_DOCS_DIR}
EOF
