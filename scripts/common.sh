#!/usr/bin/env bash
# Sourced by DSW launchers after selecting their Python environment.
export PATH="$PWD/.venv/node_modules/.bin:$PATH"
export ANTHROPIC_BASE_URL=http://127.0.0.1:18080 ANTHROPIC_API_KEY=local
root=/mnt/data/AgentMemoryBench/outputs/qwen38-27b/online/fixed
tokenizer=/opt/llm-serving/models/Qwen3.8-27B/tokenizer.json

run_matched_batch() {
    local memory=$1 destination=$2
    shift 2
    local plans=()
    case "$mode" in
        smoke) ;;
        stage1|stage2)
            if [[ ! -s "$root/$destination/$mode/batch.json" ]]; then
                local source_dir="$root/b012/$mode"
                test -s "$source_dir/batch.json" || { echo "Freeze B012 plans in $source_dir first"; exit 1; }
                plans=(--plans-from "$source_dir")
            fi ;;
        *) echo "Expected smoke, stage1 or stage2"; exit 2 ;;
    esac
    exec "$py" -u -m agentmemorybench.batch "$mode" --memory "$memory" \
        --tokenizer "$tokenizer" --output "$root/$destination" "${plans[@]}" "$@"
}
