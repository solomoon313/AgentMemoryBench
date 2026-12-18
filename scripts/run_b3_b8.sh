#!/usr/bin/env bash
# DSW: validate B012, run fresh B3-B8 probes, then optionally queue B3-B5.
set -euo pipefail
cd "$(dirname "$0")/.."
case ${1:-} in
    smoke|all) mode=$1 ;;
    *) echo "Usage: bash scripts/run_b3_b8.sh smoke [METHOD ...] | all"; exit 2 ;;
esac
shift
methods=(mem0 everos awm xskill ace reme)
if (( $# )); then
    [[ $mode == smoke ]] || { echo "Method selection requires smoke"; exit 2; }
    for m in "$@"; do
        case "$m" in
            mem0|everos|awm|xskill|ace|reme) ;;
            *) echo "Unknown method: $m"; exit 2 ;;
        esac
    done
    methods=("$@")
fi
source scripts/common.sh
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}"
export no_proxy=$NO_PROXY
qa="$root/validation/$(git rev-parse --short HEAD)"
mkdir -p "$qa"
echo "Validation results: $qa"
phase=preflight
trap 'echo "Stopped at $phase. Fix the error and repeat the command." >&2' ERR

# Keep secrets in this shell only. Pass each key just to the relevant launcher.
declare -A keys
read_key() {
    local name=$1 key
    if [[ -z ${keys[$name]:-} ]]; then
        key=${!name:-}
        if [[ -z $key ]]; then
            read -rs -p "$name (hidden): " key
            echo
        fi
        if [[ $name == *_VLLM_API_KEY && -z $key ]]; then key=local; fi
        [[ -n $key ]] || { echo "Missing $name"; return 1; }
        keys[$name]=$key
    fi
}

verify() {
    local path=$1 count=$2 targets=$3
    .venv/bin/python - "$path" "$count" "$targets" <<'PY'
import csv, sys
from pathlib import Path
from scripts.snapshots import process

root = Path(sys.argv[1])
with (root / "summary.csv").open(encoding="utf8") as f:
    rows = list(csv.DictReader(f))
if len(rows) != int(sys.argv[2]) or len({r["stream"] for r in rows}) != len(rows):
    sys.exit(f"Unexpected stream list at {root}")
if any(r["status"] != "complete" for r in rows):
    sys.exit(f"Incomplete streams at {root}")
if any(sum(int(r[k]) for r in rows) != int(sys.argv[3]) // 2 for k in ("qa", "execution")):
    sys.exit(f"Unexpected target counts at {root}")
for i,row in enumerate(rows,1):
    run = root / "runs" / row["stream"]
    if process(run, False) != 5:
        sys.exit(f"Missing snapshots at {run}")
    if i % 10 == 0:
        print(f"Verified {i}/{len(rows)} streams",flush=True)
print(f"PASS {root}: {len(rows)} streams, {5*len(rows)} snapshot points")
PY
}

for stage in stage1 stage2; do
    phase="B012 $stage snapshots"
    if [[ ! -s $qa/$stage.ok ]]; then
        echo "Checking $phase"
        targets=17910
        if [[ $stage == stage2 ]]; then targets=15390; fi
        verify "$root/b012/$stage" 90 "$targets"
        date -Is > "$qa/$stage.ok"
    fi
done

phase="model and worker checks"
.venv/node_modules/.bin/claude --version
bash /mnt/data/llm-serving/qwen38.sh check
start_if_down() {
    local service=$1 port=$2 device=$3 log="/mnt/workspace/amb-$1.log"
    if curl -s --max-time 3 "http://127.0.0.1:$port/openapi.json" >/dev/null; then return; fi
    echo "Starting $service on $device. Log: $log"
    nohup bash "scripts/$service.sh" serve "$device" >"$log" 2>&1 </dev/null &
    local pid=$!
    until curl -fs --max-time 3 "http://127.0.0.1:$port/openapi.json" >/dev/null; do
        kill -0 "$pid" 2>/dev/null || { tail -20 "$log"; return 1; }
        sleep 5
    done
}
start_if_down bge_m3 18081 cuda:0
bash scripts/bge_m3.sh check
.venv/bin/python - <<'PY'
from agentmemorybench.environments import Controller, TASKS
from urllib.request import Request, urlopen
import base64, json
c=Controller()
if c.list_sessions():
    raise SystemExit("Active sessions detected. Check for another running experiment.")
workers=c.list_workers()
for task in TASKS.values():
    if not any(w["status"]=="ALIVE" and not w.get("stale") and not w.get("locked") for w in workers.get(task,{}).get("workers",{}).values()):
        raise SystemExit(f"Worker not ready: {task}")
body=dict(model="BAAI/bge-m3",input=["test"],encoding_format="base64")
req=Request("http://127.0.0.1:18081/v1/embeddings",json.dumps(body).encode(),{"Content-Type":"application/json"})
with urlopen(req,timeout=30) as resp:
    if len(base64.b64decode(json.load(resp)["data"][0]["embedding"])) != 4096:
        raise SystemExit("BGE base64 check failed")
print("PASS workers and BGE base64")
PY
start_if_down bge_reranker 18082 cuda:1
bash scripts/bge_reranker.sh check

destinations=(b3-dated b4-local-profile b5)
for m in "${methods[@]}"; do
    phase="$m setup"
    launcher="scripts/run_$m.sh"
    mkdir -p "$qa/$m"
    if [[ $m != awm && ( ! -x .venv-$m/bin/python || ! -s $qa/$m/setup.ok ) ]]; then
        echo "=== $phase ==="
        bash "$launcher" setup
        date -Is > "$qa/$m/setup.ok"
    fi
    if [[ -s $qa/$m/smoke.ok && -s $qa/$m/smoke/summary.csv ]]; then
        echo "Already validated: $m"
        continue
    fi
    phase="$m check"
    echo "=== $phase ==="
    key="${m^^}_SILICONFLOW_API_KEY"
    if [[ $m == reme || $m == xskill ]]; then key="${m^^}_VLLM_API_KEY"; fi
    read_key "$key"
    if [[ ! -s $qa/$m/check.ok ]]; then
        export "$key=${keys[$key]}"
        bash "$launcher" check
        unset "$key"
        date -Is > "$qa/$m/check.ok"
    fi
    phase="$m smoke"
    read_key SILICONFLOW_API_KEY
    export "$key=${keys[$key]}"
    SILICONFLOW_API_KEY="${keys[SILICONFLOW_API_KEY]}" bash "$launcher" smoke \
        --jobs 1 --judge-jobs 1 --memory-jobs 1 --output "$qa/$m"
    unset "$key"
    verify "$qa/$m/smoke" 2 8
    date -Is > "$qa/$m/smoke.ok"
done
echo "PASS smoke: ${methods[*]}"
if [[ $mode == smoke ]]; then exit 0; fi

for i in 0 1 2; do
    m=${methods[$i]}
    key="${m^^}_SILICONFLOW_API_KEY"
    for stage in stage1 stage2; do
        phase="$m $stage"
        if [[ -s $qa/$m/$stage.ok && -s $root/${destinations[$i]}/$stage/summary.csv ]]; then continue; fi
        echo "=== $phase ==="
        read_key SILICONFLOW_API_KEY
        read_key "$key"
        export "$key=${keys[$key]}"
        SILICONFLOW_API_KEY="${keys[SILICONFLOW_API_KEY]}" bash "scripts/run_$m.sh" "$stage" \
            --jobs 6 --judge-jobs 3 --memory-jobs 1 --seeds 1 2 3
        unset "$key"
        targets=5970
        if [[ $stage == stage2 ]]; then targets=5130; fi
        verify "$root/${destinations[$i]}/$stage" 30 "$targets"
        date -Is > "$qa/$m/$stage.ok"
    done
done
echo "PASS B3-B5 stage1 + stage2"
