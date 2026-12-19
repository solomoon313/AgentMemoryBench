#!/usr/bin/env bash
# Same DSW base image and absolute paths. No experiment state or API keys needed.
set -euo pipefail
umask 077
root=/mnt/data/AgentMemoryBench
repo=/mnt/workspace/AgentMemoryBench
runtime=/opt/llm-serving
prefix=$runtime/qwen38-cu129
df --output=source /mnt/data | grep -qi ossfs || { echo "Missing OSS mount"; exit 1; }

case ${1:-} in
save)
    script=$(realpath "$0")
    cd "$repo"
    git diff --quiet HEAD || { echo "Commit tracked changes first"; exit 1; }
    test "$(git branch --show-current)" = rewrite
    for file in "$prefix/bin/vllm" "$runtime/nvidia/usr/local/cuda-12.9/compat/libcuda.so.1" \
        .venv/node_modules/.bin/claude .venv/locomo-refined/src/evaluate.py; do
        [[ -s "$file" ]] || { echo "Missing $file"; exit 1; }
    done
    paths=("$prefix" "$runtime/nvidia")
    for v in .venv .venv-mem0 .venv-everos .venv-reme; do
        test -x "$v/bin/python" || { echo "Missing $v/bin/python"; exit 1; }
    done
    for v in .venv .venv-*/; do
        v=${v%/}
        [[ -x "$v/bin/python" ]] || continue
        base=$("$v/bin/python" -I -B -c 'import sys;print(sys.base_prefix)')
        echo "$v -> $base"
        paths+=("$repo/$v")
        case "$base" in
            /usr|/usr/local|"$prefix") ;;
            */uv/python/*) paths+=("$base") ;;
            *) echo "Check external Python installation: $base"; exit 1 ;;
        esac
    done
    tmp=$(mktemp -d /tmp/amb-snapshot.XXXXXXXX)
    trap 'rm -rf -- "$tmp"' EXIT
    printf '%s\n' "${paths[@]#/}" | sort -u > "$tmp/paths.txt"
    git bundle create "$tmp/AgentMemoryBench-rewrite.bundle" rewrite
    git bundle verify "$tmp/AgentMemoryBench-rewrite.bundle"
    git rev-parse HEAD > "$tmp/commit"
    cp scripts/restore_dsw.sh "$tmp/"
    cp "$script" "$tmp/snapshot_dsw.sh"
    for f in os-order.txt locomo-refined.tar.gz; do
        if [[ -s "$root/recovery/$f" ]]; then cp "$root/recovery/$f" "$tmp/"; fi
    done
    cd "$tmp"
    echo "Packing environments on local disk"
    df -h .
    nice -n 15 tar -C / --exclude=__pycache__ --exclude=.git --exclude=.env \
        --exclude=.npmrc --exclude=.netrc -cf - -T "$tmp/paths.txt" | nice -n 15 gzip -1 > runtime.tar.gz
    echo "Checking local archive"
    tar -tzf runtime.tar.gz >/dev/null
    sha256sum -- * > SHA256SUMS
    dest=$root/runtime-snapshots/$(date +%Y%m%d-%H%M%S)
    echo "Uploading to $dest"
    mkdir -p "$root/runtime-snapshots"
    mkdir "$dest"
    cp -- * "$dest/"
    echo "Verifying uploaded files"
    (cd "$dest" && sha256sum -c "$tmp/SHA256SUMS" && cmp SHA256SUMS "$tmp/SHA256SUMS")
    cp commit "$dest/VERIFIED"
    echo "PASS $dest"
    ;;
restore)
    cd "$(dirname "$0")"
    cmp VERIFIED commit
    sha256sum -c SHA256SUMS
    while read -r path; do
        if [[ -e /$path || -L /$path ]]; then
            echo "Refusing to overwrite /$path. Restore only on a fresh instance."
            exit 1
        fi
    done < paths.txt
    if [[ -d $repo/.git ]]; then
        test "$(git -C "$repo" rev-parse HEAD)" = "$(cat commit)" || { echo "Checkout differs"; exit 1; }
    else
        git clone -b rewrite AgentMemoryBench-rewrite.bundle "$repo"
        git -C "$repo" remote set-url origin https://github.com/solomoon313/AgentMemoryBench.git
    fi
    tar -C / -xzf runtime.tar.gz
    for v in "$repo"/.venv "$repo"/.venv-* "$prefix"; do
        "$v/bin/python" -I -B -V
    done
    "$repo/.venv/node_modules/.bin/claude" --version
    echo "PASS environments restored. Services have not been started."
    ;;
*) echo "Usage: bash $0 save | restore"; exit 2 ;;
esac
