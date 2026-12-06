#!/usr/bin/env bash
# Prepare a fresh container for this repository: Python venv with pinned packages and the pinned open data.
# Idempotent. Run from the repository root:  bash tools/setup_session.sh [--models] [--big-models]
#   --models      also fetch the small pinned models (Qwen3-0.6B, SmolLM2-135M, Qwen2.5-1.5B; ~4.6 GB)
#   --big-models  also fetch Qwen3-4B, Qwen3-4B-Base, Qwen3-Embedding-0.6B (~16 GB)
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-session.txt

# Brockbank archive (Twin BFI keys) comes from codeload.github.com; cloud proxies may refuse it (403).
# The IPIP line does not need it, so a failed input is reported but does not stop the setup.
.venv/bin/python tools/fetch_inputs.py data || echo "WARNING: some data inputs failed (see above); Twin analyses need work/adapter-evidence/brockbank-pinned.zip"
for arg in "$@"; do
  case "$arg" in
    --models) .venv/bin/python tools/fetch_inputs.py models || echo "WARNING: some models failed" ;;
    --big-models) .venv/bin/python tools/fetch_hf_models.py ;;
  esac
done

.venv/bin/python tools/verify_handoff.py
echo "Session ready. Keys: put ADAPTION_API_KEY_1..3 into .env (never commit), then: set -a && . ./.env && set +a"
