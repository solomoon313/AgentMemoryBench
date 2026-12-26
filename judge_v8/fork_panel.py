"""Fork a frozen V8 panel from an offline recheck. No model calls."""

import argparse
import csv
import json
import os
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from judge_v8.judge import Judge


def build(source, audit, out):
    with (audit / "audit.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    checks = {r["id"]: r for r in rows}
    if not checks or len(checks) != len(rows):
        raise ValueError("Missing or duplicate recheck rows")
    total = Counter()
    for index in sorted(source.glob("*/panel.json")):
        m = index.parent.name
        dest = out / m
        (dest / "results").mkdir(parents=True)
        manifest = json.loads(index.read_bytes())
        stats = Counter()
        for entry in manifest["items"]:
            cid = entry["id"]
            file = cid + ".json"
            data = (index.parent / file).read_bytes()
            if sha256(data).hexdigest() != entry["digest"]:
                raise ValueError(f"Frozen input changed: {cid}")
            result = index.parent / "results" / file
            if cid in checks:
                check = checks.pop(cid)
                if (
                    not entry["review"]
                    or entry["review"] != check["original"]
                    or check["method"] != m
                    or result.exists()
                ):
                    raise ValueError(f"Unexpected original state: {cid}")
                old = json.loads(data)
                data = (audit / file).read_bytes()
                new = json.loads(data)
                if new["id"] != cid or any(
                    new["meta"][k] != old["meta"][k]
                    for k in (
                        "method",
                        "target",
                        "kind",
                        "stream",
                        "position",
                        "before",
                        "after",
                        "direction",
                        "rewards",
                    )
                ):
                    raise ValueError(f"Pair changed: {cid}")
                if new.get("review", "candidate") != check["result"]:
                    raise ValueError(f"Recheck status mismatch: {cid}")
                gap = any("worker_response_gap" in flags for flags in new["meta"]["flags"].values())
                if gap and new.get("review") != "gap_review":
                    raise ValueError(f"Missing gap marker: {cid}")
                if not new.get("review"):
                    Judge(new)
                    stats["added"] += 1
                entry.update(
                    digest=sha256(data).hexdigest(),
                    flags=new["meta"]["flags"],
                    review=new.get("review"),
                )
            if result.exists():
                saved = json.loads(result.read_bytes())
                if saved["digest"] != entry["digest"] or saved["id"] != cid:
                    raise ValueError(f"Unmatched result: {cid}")
                stats["valid" if "verdict" in saved else "errors"] += 1
            stats["review" if entry["review"] else "eligible"] += 1
            (dest / file).write_bytes(data)
        for path in (index.parent / "results").glob("*"):
            if path.is_file() and path.suffix in (".json", ".retry"):
                shutil.copyfile(path, dest / "results" / path.name)
        (dest / "panel.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf8")
        total.update(stats)
        print(m, dict(stats))
    if checks:
        raise ValueError("Some reviewed cases have no frozen match")
    shutil.copyfile(audit / "audit.csv", out / "recheck.csv")
    return total


def main():
    import fcntl

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("/mnt/workspace/amb-judge-v8"))
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("/mnt/workspace/amb-judge-v8-reviewed"))
    a = ap.parse_args()
    os.umask(0o077)
    if a.out.exists() or any(
        a.out.resolve().is_relative_to(x.resolve()) for x in (a.audit, a.source)
    ):
        ap.error("Choose a new, separate output path")
    with (a.source / "queue.lock").open("rb") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error("Original V8 queue still running. Retry after it finishes.")
        with TemporaryDirectory(dir=a.out.parent) as name:
            tmp = Path(name) / "panel"
            total = build(a.source, a.audit, tmp)
            tmp.rename(a.out)
    print("PASS", dict(total), a.out)


if __name__ == "__main__":
    main()
