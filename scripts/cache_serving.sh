#!/usr/bin/env bash
# Save the installed Python prefix and CUDA compatibility libraries at their original paths.
set -euo pipefail
runtime=/opt/llm-serving
store=/mnt/data/llm-serving/environments
prefix=qwen38-cu129
compat=nvidia/usr/local/cuda-12.9/compat
df --output=source /mnt/data | grep -qi ossfs || { echo "Missing OSS mount"; exit 1; }
case "${1:-}" in
backup)
    script=$(realpath "$0")
    cd "$runtime"
    test -x "$prefix/bin/vllm" && test -f "$compat/libcuda.so.1" || { echo "Incomplete runtime"; exit 1; }
    curl -fsS --max-time 10 http://127.0.0.1:18080/health >/dev/null
    curl -fsS --max-time 10 http://127.0.0.1:18081/openapi.json >/dev/null
    dest="$store/$(date +%Y%m%d-%H%M%S)"
    mkdir -p "$dest"
    tmp=$(mktemp -d /mnt/workspace/amb-serving.XXXXXXXX)
    trap 'rm -f "$tmp/runtime.tar.gz" "$tmp/SHA256SUMS"; rmdir "$tmp"' EXIT
    echo "Packing runtime without model weights"
    tar --exclude='__pycache__' -cf - "$prefix" "$compat" | gzip -1 > "$tmp/runtime.tar.gz"
    (cd "$tmp" && sha256sum runtime.tar.gz > SHA256SUMS)
    echo "Copying to $dest and verifying OSS copy"
    cp "$tmp/runtime.tar.gz" "$dest/"
    (cd "$dest" && sha256sum -c "$tmp/SHA256SUMS")
    cp "$tmp/SHA256SUMS" "$dest/"
    if [[ "$script" != "$store/cache_serving.sh" ]]; then
        cp "$script" "$store/cache_serving.sh"
    fi
    echo "PASS runtime backup $dest"
    ;;
restore)
    if [[ -x "$runtime/$prefix/bin/vllm" && -f "$runtime/$compat/libcuda.so.1" ]]; then
        echo "Serving runtime already present"
        exit 0
    fi
    archives=("$store"/20*/SHA256SUMS)
    latest=${archives[-1]}
    [[ -s "$latest" ]] || { echo "No verified runtime archive"; exit 1; }
    cd "$(dirname "$latest")"
    echo "Verifying $PWD"
    sha256sum -c SHA256SUMS
    mkdir -p "$runtime"
    tar --keep-old-files -xzf runtime.tar.gz -C "$runtime"
    export LD_LIBRARY_PATH="$runtime/$compat:$runtime/$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "$runtime/$prefix/bin/python" -I -c 'import torch, torchcodec, vllm; print(torch.__version__, vllm.__version__); assert torch.cuda.device_count() == 2'
    echo "PASS serving runtime restored"
    ;;
*) echo "Usage: bash $0 backup|restore"; exit 2 ;;
esac
