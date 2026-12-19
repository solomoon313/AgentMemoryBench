#!/usr/bin/env bash
# Standalone service. Reuse the existing Python stack without changing its packages.
set -euo pipefail
runtime=${AMB_SERVING_ROOT:-/opt/llm-serving}
prefix=${AMB_SERVING_PREFIX:-$runtime/qwen38-cu129}
weights=${AMB_MODEL_CACHE:-/mnt/data/models}/bge-reranker-v2-m3
local_model=$runtime/models/bge-reranker-v2-m3
base=https://www.modelscope.cn/models/BAAI/bge-reranker-v2-m3/resolve/master
unset VIRTUAL_ENV PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1
export LD_LIBRARY_PATH="$runtime/nvidia/usr/local/cuda-12.9/compat:$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

case "${1:-}" in
serve)
    [[ -x "$prefix/bin/python" ]] || { echo "Set AMB_SERVING_PREFIX to a Python environment with the serving dependencies"; exit 1; }
    mkdir -p "$weights" "$local_model"
    while read -r sha name; do
        file="$local_model/$name"
        if [[ ! -f "$file" ]]; then
            if [[ -f "$weights/$name" ]]; then
                cp "$weights/$name" "$file.part"
            else
                curl -fL --retry 4 --connect-timeout 20 -C - "$base/$name" -o "$file.part"
            fi
            echo "$sha  $file.part" | sha256sum -c -
            mv "$file.part" "$file"
        else
            echo "$sha  $file" | sha256sum -c -
        fi
        if [[ ! -f "$weights/$name" ]]; then
            cp "$file" "$weights/$name"
        fi
    done <<'FILES'
13dcd6c31d9fec9d1d8e158702072f62d7fa7d312a64b9fe057bec9a08cfe41a config.json
69564b696052886ed0ac63fa393e928384e0f8caada38c1f4864a9bfbf379c15 tokenizer.json
7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4 tokenizer_config.json
8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835 special_tokens_map.json
cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865 sentencepiece.bpe.model
d9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286 model.safetensors
FILES
    exec "$prefix/bin/python" "$(dirname "$0")/serve_reranker.py" "$local_model" --device "${2:-cuda:1}"
    ;;
check)
    python3 - <<'PY'
import json, urllib.request
body = dict(model="BAAI/bge-reranker-v2-m3", query="What sport does James play?",
            documents=["A table has three columns.", "James plays tennis on Saturday."])
req = urllib.request.Request("http://127.0.0.1:18082/v1/rerank", data=json.dumps(body).encode(),
                             headers={"Content-Type":"application/json"})
with urllib.request.urlopen(req, timeout=60) as res:
    result = json.load(res)
assert [r["index"] for r in result["results"]] == [1, 0] and result["usage"]["total_tokens"] > 0
print("PASS BGE reranker", result)
PY
    ;;
*) echo "Usage: bash $0 serve [cuda:0|cuda:1|cpu] | check"; exit 2 ;;
esac
