#!/usr/bin/env bash
# Standalone service. Reuse the existing Python stack without changing its packages.
set -euo pipefail
runtime=${AMB_SERVING_ROOT:-/opt/llm-serving}
prefix=${AMB_SERVING_PREFIX:-$runtime/qwen38-cu129}
weights=${AMB_MODEL_CACHE:-/mnt/data/models}/bge-m3
local_model=$runtime/models/bge-m3
base=https://www.modelscope.cn/models/BAAI/bge-m3/resolve/master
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
26159e7ad065073448460117eb24b7a4572f6f4e78eadff65dc0a11c052449fa config.json
21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08 tokenizer.json
a62b2b6784f990259fddef5f16388693a8043be4f69179e6a5257eeb3f9abac4 tokenizer_config.json
8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835 special_tokens_map.json
cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865 sentencepiece.bpe.model
b5e0ce3470abf5ef3831aa1bd5553b486803e83251590ab7ff35a117cf6aad38 pytorch_model.bin
FILES
    exec "$prefix/bin/python" "$(dirname "$0")/serve_bge.py" "$local_model" --device "${2:-cuda:0}"
    ;;
check)
    python3 - <<'PY'
import json, math, urllib.request
texts = ["What sport does James play?", "James plays tennis on Saturday.", "A table has three columns."]
req = urllib.request.Request("http://127.0.0.1:18081/v1/embeddings",
    data=json.dumps(dict(model="BAAI/bge-m3",input=texts,encoding_format="float")).encode(),
    headers={"Content-Type":"application/json"})
with urllib.request.urlopen(req, timeout=60) as res:
    body = json.load(res)
vectors = [r["embedding"] for r in body["data"]]
assert len(vectors)==3 and all(len(v)==1024 and abs(math.hypot(*v)-1)<1e-4 for v in vectors)
related, unrelated = [sum(x*y for x,y in zip(vectors[0], v)) for v in vectors[1:]]
assert related > unrelated and body["usage"]["prompt_tokens"]>0
print("PASS BGE-M3 dense", len(vectors[0]), "cosines", round(related,4), round(unrelated,4), body["usage"])
PY
    ;;
*) echo "Usage: bash $0 serve [cuda:0|cuda:1|cpu] | check"; exit 2 ;;
esac
