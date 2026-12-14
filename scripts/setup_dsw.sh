#!/usr/bin/env bash
# This script can also run from persistent storage after DSW clears the checkout.
set -euo pipefail

repo="${AMB_REPO_DIR:-/mnt/workspace/AgentMemoryBench}"
if [[ ! -d "$repo/.git" ]]; then
    origin=https://github.com/solomoon313/AgentMemoryBench.git
    bundle="$(dirname "$0")/AgentMemoryBench-rewrite.bundle"
    if [[ -f "$bundle" ]]; then
        git clone --branch rewrite "$bundle" "$repo"
        git -C "$repo" remote set-url origin "$origin"
    else
        git clone --depth 1 --branch rewrite "$origin" "$repo"
    fi
fi
cd "$repo"
git log -1 --oneline

if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install -e '.[claude,retrieval]' --retries 1 \
    -i https://mirrors.aliyun.com/pypi/simple/ ||
    .venv/bin/python -m pip install -e '.[claude,retrieval]' -i https://pypi.org/simple

version=2.1.143
cli=.venv/node_modules/.bin/claude
if [[ ! -x "$cli" || "$("$cli" --version)" != "$version "* ]]; then
    npm install --prefix "$PWD/.venv" "@anthropic-ai/claude-code@$version" \
        --registry=https://registry.npmjs.org --no-audit --no-fund
fi
if [[ ! -e .venv/bin/claude ]]; then
    ln -s ../node_modules/.bin/claude .venv/bin/claude
fi
.venv/bin/claude --version
.venv/bin/python -m agentmemorybench.agents.claude_code --help >/dev/null
echo "Ready. In your shell run: cd '$PWD' && source .venv/bin/activate"
