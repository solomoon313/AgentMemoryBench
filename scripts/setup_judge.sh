#!/usr/bin/env bash
# Run from the AgentMemoryBench checkout with its virtual environment active.
set -euo pipefail

revision=887091190789e8d6760e70b9edd696539923dc4f
dest=.venv/locomo-refined
mkdir -p "$dest"
if [[ -s ${AMB_JUDGE_ARCHIVE:-} ]]; then
    cp "$AMB_JUDGE_ARCHIVE" "$dest/upstream.tar.gz"
else
    curl -fsSL --retry 3 "https://codeload.github.com/mem-eval-suite/LoCoMo_refined/tar.gz/$revision" \
        -o "$dest/upstream.tar.gz"
fi
tar -xzf "$dest/upstream.tar.gz" --strip-components=1 -C "$dest" \
    "LoCoMo_refined-$revision"/{src,LICENSE.txt,NOTICE,data/public}

python -m pip install openai tenacity --retries 1 -i https://mirrors.aliyun.com/pypi/simple/ ||
    python -m pip install openai tenacity -i https://pypi.org/simple
echo "LoCoMo-Refined $revision ready. Run python -m scripts.check_judge"
