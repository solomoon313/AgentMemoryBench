#!/usr/bin/env bash
set -euo pipefail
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
