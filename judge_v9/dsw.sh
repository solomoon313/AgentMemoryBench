#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
repo=${AMB_REPO_DIR:-/mnt/workspace/AMB-E9-4}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export PYTHONPATH="$PWD:$repo"
export PATH="$repo/.venv/node_modules/.bin:$PATH"
export ANTHROPIC_BASE_URL=${ANTHROPIC_BASE_URL:-http://127.0.0.1:18080}
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
if [[ -f V9SUMS ]]; then sha256sum --quiet -c V9SUMS; fi
case "${1:-}" in
    run|smoke)
        if [[ "${ANTHROPIC_BASE_URL%/}" == http://127.0.0.1:18080 ]]; then
            export ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY:-local}
        fi
        : "${ANTHROPIC_API_KEY:?Set the gateway key before running Judge}"
        claude --version
        curl -fsS --max-time 5 "$ANTHROPIC_BASE_URL/health" >/dev/null
        ;;
esac
exec "$repo/.venv/bin/python" -u -m judge_v9 "$@"
