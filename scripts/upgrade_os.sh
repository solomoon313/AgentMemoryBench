#!/usr/bin/env bash
# Run from a paused DSW batch. Do not restart Redis, controller or the other workers.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$PWD
root=/mnt/data/AgentMemoryBench
base=agentmemorybench/os:1.0
tag=agentmemorybench/os:1.1
service=os-interaction-std
worker=agentmemorybench-os-interaction-std-1
saved="$root/before-os-1.1"
tmp=$(mktemp -d /mnt/workspace/amb-os.XXXXXXXX)
trap 'rm -rf -- "$tmp"' EXIT
export PYTHONPATH="$repo"
py="$repo/.venv/bin/python"
endpoint="${DOCKER_HOST:-$(docker context inspect --format '{{.Endpoints.docker.Host}}')}"
export AGENTMEMORYBENCH_DOCKER_SOCKET="${endpoint#unix://}"
cd "$root"
df --output=source . | grep -qi ossfs || { echo "Missing OSS mount"; exit 1; }
compose=(docker compose -f compose.yml)
files=(compose.yml start.sh backup.sh)
idle() {
    "$py" -c 'from agentmemorybench.environments import Controller
if Controller().list_sessions(): raise SystemExit("Active sessions. Pause the batch first.")'
}
switch_os() {
    "${compose[@]}" up -d --no-build --pull never --no-deps --force-recreate "$service"
}
restore_os() {
    cp "$saved"/{compose.yml,start.sh,backup.sh} .
    switch_os
}
idle
if [[ ${1:-} == rollback ]]; then
    restore_os
    echo "Restored OS 1.0. Apply the standalone #55 fix again before using 1.0."
    exit
fi
if [[ $(docker inspect -f '{{.Config.Image}}' "$worker") == "$tag" ]]; then
    "$py" -m scripts.fix_os_shell check
    exit
fi
echo "[1/4] Prepare deployment files and preserve OS 1.0"
grep -qF "image: $base" compose.yml
grep -qF 'for part in core webshop alfworld; do' start.sh
grep -qF 'for part in core alfworld webshop; do' backup.sh
grep -qF 'case "$part" in' backup.sh
mkdir -p "$saved"
cp -n "${files[@]}" "$saved/"
sed 's|image: agentmemorybench/os:1\.0$|image: agentmemorybench/os:1.1|' compose.yml > "$tmp/compose.yml"
grep -qF "image: $tag" "$tmp/compose.yml"
sed 's/for part in core webshop alfworld;/for part in core os-1.1 webshop alfworld;/' start.sh > "$tmp/start.sh"
sed -e 's/for part in core alfworld webshop;/for part in core os-1.1 alfworld webshop;/' \
    -e '/case "$part" in/a\        os-1.1) tags=(agentmemorybench/os:1.1) ;;' backup.sh > "$tmp/backup.sh"
bash -n "$tmp/start.sh"
bash -n "$tmp/backup.sh"
docker compose --project-directory "$root" -f "$tmp/compose.yml" config --quiet

if [[ ${1:-} == --reuse ]]; then
    echo "[2/4] Reuse the verified OS 1.1 archive"
    test -s images/os-1.1.tar.gz
    grep -Fxq "$tag" images/os-1.1.txt
    echo "[3/4] Check local image, loading from OSS only if missing"
    docker image inspect "$tag" >/dev/null 2>&1 || docker load -i images/os-1.1.tar.gz
else
    echo "[2/4] Build from the local OS 1.0 image"
    "$py" -m scripts.fix_os_shell build
    echo "[3/4] Save, verify and load only the OS 1.1 archive"
    docker save "$tag" | gzip -1 > "$tmp/os-1.1.tar.gz"
    cp "$tmp/os-1.1.tar.gz" images/
    cmp "$tmp/os-1.1.tar.gz" images/os-1.1.tar.gz
    docker load -i images/os-1.1.tar.gz
    printf '%s\n' "$tag" > images/os-1.1.txt
fi
id=$(docker image inspect -f '{{.Id}}' "$tag")
echo "[4/4] Switch only the OS worker and test through the controller"
idle
cp "$tmp"/{compose.yml,start.sh,backup.sh} .
if switch_os && [[ $(docker inspect -f '{{.Image}}' "$worker") == "$id" ]] &&
   "$py" -m scripts.fix_os_shell check; then
    echo "PASS $tag $id | backup $root/images/os-1.1.tar.gz"
else
    log="$saved/failed-$(date +%Y%m%d-%H%M%S).log"
    {
        docker logs --tail 80 "$worker" || true
        docker logs --tail 60 agentmemorybench-controller-1 || true
    } > "$log" 2>&1 || true
    echo "Diagnostic log: $log"
    echo "OS 1.1 verification failed. Restoring OS 1.0 and previous scripts."
    restore_os
    exit 1
fi
