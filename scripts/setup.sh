#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
method=${1:-base}
case "$method" in
    base|none|streamicl|chunk-rag|recent-context|awm)
        bash scripts/setup_base.sh
        source .venv/bin/activate
        exec bash scripts/setup_judge.sh
        ;;
    mem0)
        py=.venv-mem0/bin/python
        [[ -x $py ]] || python3 -m venv .venv-mem0
        "$py" -m pip install -e '.[claude,mem0]'
        exec "$py" -m pip check
        ;;
    everos|ace) extras="claude,$method" ;;
    reme|xskill) extras=$method ;;
    *) echo "Usage: bash scripts/setup.sh base|METHOD" >&2; exit 2 ;;
esac

uv=${AMB_UV:-uv}
py=".venv-$method/bin/python"
[[ -x $py ]] || "$uv" venv --python 3.13 ".venv-$method"
"$uv" pip install --python "$py" -e ".[$extras]"
"$uv" pip check --python "$py"
if [[ $method == ace ]]; then exec "$py" -m scripts.setup_ace; fi
