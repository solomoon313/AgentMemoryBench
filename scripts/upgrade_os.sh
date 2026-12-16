#!/usr/bin/env bash
# Run from a paused DSW batch. Do not restart Redis, controller or the other workers.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=$PWD
root=/mnt/data/AgentMemoryBench
base=agentmemorybench/os:1.0
version=1.1
build_args=()
check_args=()
if [[ ${1:-} == --login ]]; then
    shift
    base=agentmemorybench/os:1.1
    version=1.2
    build_args=(--login)
    check_args=(--login)
elif [[ ${1:-} == --stdin-eof ]]; then
    shift
    base=agentmemorybench/os:1.2
    version=1.3
    build_args=(--stdin-eof)
    check_args=(--stdin-eof --order "$root/images/os-1.2.order.json")
fi
tag=agentmemorybench/os:$version
part=os-$version
service=os-interaction-std
worker=agentmemorybench-os-interaction-std-1
saved="$root/before-$part"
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
    echo "Restored $base. OS 1.0 requires the standalone #55 fix."
    exit
fi
if [[ $(docker inspect -f '{{.Config.Image}}' "$worker") == "$tag" ]]; then
    "$py" -m scripts.fix_os_shell check "${check_args[@]}"
    exit
fi
echo "[1/4] Prepare deployment files and preserve $base"
grep -qF "image: $base" compose.yml
mkdir -p "$saved"
cp -n "${files[@]}" "$saved/"
sed "s|image: $base$|image: $tag|" compose.yml > "$tmp/compose.yml"
grep -qF "image: $tag" "$tmp/compose.yml"
if [[ $version == 1.3 ]]; then
    test -s images/os-1.2.order.json
    grep -qF 'core os-1.2 webshop' start.sh
    grep -qF 'os-1.2) tags=(agentmemorybench/os:1.2)' backup.sh
    sed 's/os-1\.2/os-1.3/g' start.sh > "$tmp/start.sh"
    sed 's/os-1\.2/os-1.3/g;s|agentmemorybench/os:1\.2|agentmemorybench/os:1.3|g' backup.sh > "$tmp/backup.sh"
elif [[ $version == 1.2 ]]; then
    "$py" -m scripts.fix_os_shell order > "$saved/current-order.json"
    if [[ -s "$root/recovery/os-order.txt" ]]; then
        "$py" -m scripts.fix_os_shell order --reference "$root/recovery/os-order.txt" > "$tmp/order.json"
    elif [[ -f "$root/outputs/qwen38-27b/online/fixed/b012/stage1/batch.json" ]]; then
        echo "Missing recovery/os-order.txt for the saved Stage 1 batch"; exit 1
    else
        cp "$saved/current-order.json" "$tmp/order.json"
    fi
    build_args+=(--order "$tmp/order.json")
    check_args+=(--order "$tmp/order.json")
    grep -qF 'core os-1.1 webshop' start.sh
    grep -qF 'os-1.1) tags=(agentmemorybench/os:1.1)' backup.sh
    sed 's/os-1\.1/os-1.2/g' start.sh > "$tmp/start.sh"
    sed 's/os-1\.1/os-1.2/g;s|agentmemorybench/os:1\.1|agentmemorybench/os:1.2|g' backup.sh > "$tmp/backup.sh"
else
    grep -qF 'for part in core webshop alfworld; do' start.sh
    grep -qF 'for part in core alfworld webshop; do' backup.sh
    grep -qF 'case "$part" in' backup.sh
    sed 's/for part in core webshop alfworld;/for part in core os-1.1 webshop alfworld;/' start.sh > "$tmp/start.sh"
    sed -e 's/for part in core alfworld webshop;/for part in core os-1.1 alfworld webshop;/' \
        -e '/case "$part" in/a\        os-1.1) tags=(agentmemorybench/os:1.1) ;;' backup.sh > "$tmp/backup.sh"
fi
bash -n "$tmp/start.sh"
bash -n "$tmp/backup.sh"
docker compose --project-directory "$root" -f "$tmp/compose.yml" config --quiet

if [[ ${1:-} == --reuse ]]; then
    echo "[2/4] Reuse the verified $part archive"
    test -s "images/$part.tar.gz"
    grep -Fxq "$tag" "images/$part.txt"
    echo "[3/4] Check local image, loading from OSS only if missing"
    docker image inspect "$tag" >/dev/null 2>&1 || docker load -i "images/$part.tar.gz"
else
    echo "[2/4] Build from $base"
    "$py" -m scripts.fix_os_shell build --base "$base" --tag "$tag" "${build_args[@]}"
    echo "[3/4] Save, verify and load only the $part archive"
    docker save "$tag" | gzip -1 > "$tmp/$part.tar.gz"
    cp "$tmp/$part.tar.gz" images/
    cmp "$tmp/$part.tar.gz" "images/$part.tar.gz"
    docker load -i "images/$part.tar.gz"
    printf '%s\n' "$tag" > "images/$part.txt"
fi
id=$(docker image inspect -f '{{.Id}}' "$tag")
echo "[4/4] Switch only the OS worker and test through the controller"
idle
cp "$tmp"/{compose.yml,start.sh,backup.sh} .
if switch_os && [[ $(docker inspect -f '{{.Image}}' "$worker") == "$id" ]] &&
   "$py" -m scripts.fix_os_shell check "${check_args[@]}"; then
    if [[ $version == 1.2 ]]; then
        cp "$tmp/order.json" "$root/images/os-1.2.order.json"
    fi
    if [[ $version != 1.1 ]]; then
        cache="$root/recovery"
        if [[ -s "$cache/AgentMemoryBench-rewrite.bundle" ]]; then
            echo "Refresh the persistent recovery bundle for the next DSW restart"
            git -C "$repo" bundle create "$tmp/AgentMemoryBench-rewrite.bundle" refs/heads/rewrite
            git -C "$repo" bundle verify "$tmp/AgentMemoryBench-rewrite.bundle"
            cp -n "$cache"/{AgentMemoryBench-rewrite.bundle,restore_dsw.sh} "$saved/"
            cp "$tmp/AgentMemoryBench-rewrite.bundle" "$repo/scripts/restore_dsw.sh" "$cache/"
        fi
    fi
    echo "PASS $tag $id | backup $root/images/$part.tar.gz"
else
    log="$saved/failed-$(date +%Y%m%d-%H%M%S).log"
    {
        docker logs --tail 80 "$worker" || true
        docker logs --tail 60 agentmemorybench-controller-1 || true
    } > "$log" 2>&1 || true
    echo "Diagnostic log: $log"
    echo "$part verification failed. Restoring $base and previous scripts."
    restore_os
    exit 1
fi
