#!/usr/bin/env bash
# DSW A. Invoke from the unpacked E9 code directory.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
repo=${AMB_REPO_DIR:-/mnt/workspace/AgentMemoryBench}
data=${E9_DATA:-"$PWD/data/transfer"}
base=${E9_BASE:-/mnt/data/AgentMemoryBench/outputs/qwen38-27b}
root=${E9_OUT:-"$base/transfer/e9"}
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY" PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
if [[ -S /var/docker/proxy/docker-proxy.sock ]]; then
    export DOCKER_HOST=${DOCKER_HOST:-unix:///var/docker/proxy/docker-proxy.sock}
fi
mode=${1:-check}
if (($#)); then shift; fi
if [[ "$mode" == queue ]]; then
    exec .venv/bin/python -u -m scripts.queue_e9 "$@"
fi
if [[ "$mode" == check ]]; then
    if [[ -f SHA256SUMS ]]; then sha256sum -c SHA256SUMS --quiet; fi
    for v in .venv .venv-ace .venv-mem0 .venv-everos .venv-reme .venv-xskill; do
        if [[ ! -e $v && ! -L $v && -d "$repo/$v" ]]; then ln -s "$repo/$v" "$v"; fi
        if [[ -x "$v/bin/python" ]]; then echo "$v"; "$v/bin/python" -V; else echo "Missing $v"; fi
    done
    .venv/node_modules/.bin/claude --version
    wc -l "$data/targets.jsonl"
    df -h /mnt/workspace /mnt/data
    docker image ls --format '{{.Repository}}:{{.Tag}} {{.ID}}' | grep -E 'agentmemorybench|mysql|python' || true
    exit
fi
if [[ "$mode" == verify ]]; then
    exec .venv/bin/python -u -m scripts.verify_transfer "$data" "$root/verified" "$@"
fi
if [[ "$mode" == compare ]]; then
    exec .venv/bin/python -u -m scripts.compare_transfer "$@"
fi
method=${1:?Specify a memory method}
shift
online="$base/online/fixed"
case "$method" in
    oracle|none|streamicl|chunk-rag) src="$online/b012";;
    recent-context) src="$online/baselines/recent-context";;
    xskill) src="$online/memory-Qwen3.5-9B/xskill-v12";;
    *) src="$online/memory-Qwen3.5-9B/$method";;
esac
case "$mode" in
    plan) set -- --plan-only "$@";;
    report) set -- --report-only "$@";;
    run)
        if [[ -z ${AMB_JUDGE_API_KEY:-} && ( " $* " != *" --environment "* || " $* " == *" --environment locomo "* ) ]]; then
            read -rsp "Judge API key: " AMB_JUDGE_API_KEY
            echo
            export AMB_JUDGE_API_KEY
        fi
        case "$method" in
            ace|xskill|mem0|everos|reme)
                if [[ -z ${AMB_MEMORY_API_KEY:-} ]]; then
                    read -rsp "Memory API key: " AMB_MEMORY_API_KEY
                    echo
                    export AMB_MEMORY_API_KEY
                fi;;
        esac;;
    *) echo 'Usage: bash scripts/e9.sh check | verify | plan METHOD | run METHOD | report METHOD | compare METHOD_DIR CONTROL_DIR FILE'; exit 2;;
esac
exec bash scripts/run.sh transfer --memory "$method" --source "${E9_SOURCE:-$src/stage2}" \
    --data "$data" --output "$root/runs" --verified "$root/verified" "$@"
