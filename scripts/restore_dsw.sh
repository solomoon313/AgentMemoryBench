#!/usr/bin/env bash
# Restore the DSW runtime without changing any experiment files.
set -euo pipefail
root=/mnt/data/AgentMemoryBench
models=/mnt/data/models
serve=/mnt/data/llm-serving
repo=/mnt/workspace/AgentMemoryBench
logs=/mnt/workspace/amb-restore
cache=$(cd "$(dirname "$0")" && pwd)
stage=$root/outputs/qwen38-27b/online/fixed/b012/stage1
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy=$NO_PROXY
echo "[1/5] Check persistent storage and DSW services"
df --output=source /mnt/data | grep -qi ossfs || { echo "Missing OSS at /mnt/data"; exit 1; }
for file in "$root"/{start.sh,compose.yml,assets/freebase/virtuoso_db.zip} \
    "$models/Qwen3.8-27B/config.json" "$serve/qwen38.sh"; do
    [[ -s "$file" ]] || { echo "Missing $file. Check the OSS prefix mzh/."; exit 1; }
done
if [[ -s "$stage/batch.json" ]]; then
    echo "Found Stage 1 batch on OSS"
    if [[ -s "$stage/status.md" ]]; then head -n 9 "$stage/status.md"; fi
else
    echo "No saved Stage 1 batch at $stage. No experiment will be launched."
fi
if ! docker info >/dev/null 2>&1 && [[ -S /var/docker/proxy/docker-proxy.sock ]]; then
    export DOCKER_HOST=unix:///var/docker/proxy/docker-proxy.sock
fi
docker info --format 'Docker {{.ServerVersion}}'
nvidia-smi --query-gpu=index,name,memory.free --format=csv
mkdir -p "$logs" /opt/agentmemorybench/freebase
echo "Local logs: $logs"
if [[ ${1:-} != --check ]]; then
echo "[2/5] Restore rewrite checkout"
bundle=$cache/AgentMemoryBench-rewrite.bundle
if [[ ! -d "$repo/.git" ]]; then
    origin=https://github.com/solomoon313/AgentMemoryBench.git
    if [[ -s "$bundle" ]]; then
        git clone -b rewrite "$bundle" "$repo"
        git -C "$repo" remote set-url origin "$origin"
    else
        git -c http.version=HTTP/1.1 clone --depth 1 -b rewrite "$origin" "$repo"
    fi
elif [[ -s "$bundle" ]]; then
    [[ $(git -C "$repo" branch --show-current) == rewrite ]] || { echo "Expected rewrite branch"; exit 1; }
    git -C "$repo" pull --ff-only "$bundle" rewrite
fi
cd "$repo"
echo "[3/5] Restore Docker workers and model runtime in parallel"
(
    bash "$root/start.sh" > "$logs/docker.log" 2>&1 || { tail -25 "$logs/docker.log"; exit 1; }
    echo "Docker startup complete"
) &
backend=$!

wait_server() {
    local pid=$1 url=$2 log=$3
    for ((i=0; i<360; i++)); do
        if curl -fs --max-time 3 "$url" >/dev/null; then return; fi
        kill -0 "$pid" 2>/dev/null || break
        sleep 5
    done
    echo "Service did not become ready: $url"
    tail -25 "$log"
    return 1
}
(
    prefix=/opt/llm-serving/qwen38-cu129
    if [[ ! -x "$prefix/bin/vllm" || ! -f /opt/llm-serving/nvidia/usr/local/cuda-12.9/compat/libcuda.so.1 ]]; then
        bash "$serve/qwen38.sh" setup > "$logs/setup.log" 2>&1 || { tail -25 "$logs/setup.log"; exit 1; }
    fi
    if ! curl -fs --max-time 3 http://127.0.0.1:18080/health >/dev/null; then
        nohup bash "$serve/qwen38.sh" serve > "$logs/qwen.log" 2>&1 </dev/null &
        wait_server "$!" http://127.0.0.1:18080/health "$logs/qwen.log"
    fi
    bash "$serve/qwen38.sh" check
    if ! curl -fs --max-time 3 http://127.0.0.1:18081/openapi.json >/dev/null; then
        nohup bash "$repo/scripts/bge_m3.sh" serve cuda:0 > "$logs/bge.log" 2>&1 </dev/null &
        wait_server "$!" http://127.0.0.1:18081/openapi.json "$logs/bge.log"
    fi
    bash "$repo/scripts/bge_m3.sh" check
) &
inference=$!

bash scripts/setup_dsw.sh
source .venv/bin/activate
if [[ ! -f .venv/locomo-refined/src/evaluate.py ]] || ! python -c 'import openai,tenacity'; then
    AMB_JUDGE_ARCHIVE="$cache/locomo-refined.tar.gz" bash scripts/setup_judge.sh
fi
python -c 'import rich, mcp, openai, tokenizers, tenacity; print("Benchmark dependencies OK")'
echo "[4/5] Wait for model and Docker checks (Freebase can take 15+ minutes)"
failed=0
wait "$inference" || failed=1
wait "$backend" || failed=1
if ((failed)); then echo "Restore incomplete. Check $logs"; exit 1; fi
else
    cd "$repo"
    source .venv/bin/activate
    bash "$serve/qwen38.sh" check
    bash "$repo/scripts/bge_m3.sh" check
fi
echo "[5/5] Check all five workers, OS task order and Stage 1 checkpoint compatibility"
python - "$stage" "$cache/os-order.txt" <<'PY'
import hashlib,json,sys,time
from pathlib import Path
from agentmemorybench.environments import Controller,TASKS
from scripts.fix_os_shell import task_order
from scripts.fix_os55 import WORKER
stage=Path(sys.argv[1])
controller=Controller()
for _ in range(120):
    workers=controller.list_workers()
    missing=[task for task in TASKS.values() if not any(w['status']=='ALIVE' and not w.get('stale')
             for w in workers.get(task,{}).get('workers',{}).values())]
    if not missing:
        break
    time.sleep(5)
else:
    sys.exit(f"Workers unavailable: {missing}")
print({task:len(workers[task]['indices']) for task in TASKS.values()})
print('Active sessions:',len(controller.list_sessions()))
order=task_order(WORKER)
frozen=Path('/mnt/data/AgentMemoryBench/images/os-1.2.order.json')
if frozen.exists() and order!=json.loads(frozen.read_text()):
    sys.exit("OS mapping differs from the recorded 1.2 deployment. Do not resume.")
print('N4 index:',order.index(['/app/data/os_interaction/data/4/N4.json',0]))
if (stage/'batch.json').exists():
    # Group 4 contains multiple files whose glob order can change across hosts.
    previous=Path(sys.argv[2])
    if previous.exists() and [Path(f).stem for f,_ in order[18:37]]!=previous.read_text().split():
        sys.exit("OS sample mapping changed. Do not resume this batch.")
    tok=Path('/opt/llm-serving/models/Qwen3.8-27B/tokenizer.json')
    old=stage/'runs/streamicl/os/seed-1/locomo-2'
    if (old/'manifest.json').is_file():
        spec=json.loads((old/'manifest.json').read_text())
        if hashlib.sha256(tok.read_bytes()).hexdigest()!=spec['retrieval']['tokenizer_sha256']:
            sys.exit("Tokenizer changed. Do not resume.")
        print('StreamICL OS seed 1 LoCoMo 2 saved events:',len(list((old/'checkpoints').glob('*.done.json'))))
PY
docker inspect -f 'OS worker: {{.Config.Image}}' agentmemorybench-os-interaction-std-1
echo "PASS DSW runtime restored. No benchmark launched."
