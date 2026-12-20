#!/usr/bin/env bash
# Machine A. Reuse the verified Dec 19 runtime snapshot's scripts, not its old checkout.
set -euo pipefail
umask 077
export TMPDIR=/tmp GIT_OPTIONAL_LOCKS=0
old=/mnt/data/AgentMemoryBench/runtime-snapshots/20261219-112359
work=$(mktemp -d /tmp/amb-stage1.XXXXXXXX)
echo "Working in $work"
cd "$old"
cmp VERIFIED commit
grep -E '  (snapshot_dsw|restore_dsw)\.sh$' SHA256SUMS > "$work/scripts.sha256"
test "$(wc -l < "$work/scripts.sha256")" -eq 2
sha256sum -c "$work/scripts.sha256"
cp restore_dsw.sh "$work/"
python3 - "$work/snapshot_dsw.sh" <<'PY'
from pathlib import Path
import sys

s = Path("snapshot_dsw.sh").read_text()
s = s.replace('cp scripts/restore_dsw.sh "$tmp/"', 'cp "$(dirname "$script")/restore_dsw.sh" "$tmp/"')
assert 'cp "$(dirname "$script")/restore_dsw.sh" "$tmp/"' in s
marker = '    cd "$tmp"\n    echo "Packing environments on local disk"'
assert s.count(marker) == 1
s = s.replace(marker, r'''    cd /mnt/workspace
    for v in .venv-ace .venv-xskill; do
        test -x "$repo/$v/bin/python"
        grep -Fxq "mnt/workspace/AgentMemoryBench/$v" "$tmp/paths.txt"
    done
    copies=(AMB-128k AMB-XSkill-v9/repo AMB-EverOS-1eb5dfe/repo)
    for d in AMB-plan-b/repo AMB-ACE-942944b amb-b67; do
        if [[ -d $d ]]; then copies+=("$d"); fi
    done
    for d in "${copies[@]}"; do
        test -d "$d"
        if [[ -d $d/.git ]]; then
            printf '%s %s\n' "$d" "$(git -C "$d" rev-parse HEAD)" >> "$tmp/checkouts.txt"
        fi
    done
    tar --exclude=__pycache__ --exclude='.env*' --exclude=.npmrc --exclude=.netrc \
        --exclude='*/.git/config' --exclude='*/.git/logs' --exclude='*/.git/FETCH_HEAD' \
        -czf "$tmp/stage1-code.tar.gz" "${copies[@]}"
    tar -tzf "$tmp/stage1-code.tar.gz" >/dev/null
    cat "$tmp/checkouts.txt"
''' + marker)
restore = '    tar -C / -xzf runtime.tar.gz'
assert s.count(restore) == 1
s = s.replace(restore, restore + r'''
    tar -C /mnt/workspace --keep-old-files -xzf stage1-code.tar.gz
    while read -r d expected; do
        test "$(git -C "/mnt/workspace/$d" rev-parse HEAD)" = "$expected"
    done < checkouts.txt''')
Path(sys.argv[1]).write_text(s)
PY
bash -n "$work/snapshot_dsw.sh"
exec bash "$work/snapshot_dsw.sh" save
