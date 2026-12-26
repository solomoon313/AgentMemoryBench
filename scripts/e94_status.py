"""Read-only DSW status, including E9.3 per-domain jobs."""

from datetime import datetime, timezone, timedelta
import shutil
import subprocess
import time
from scripts.queue_e9 import BASE, METHODS, ONLINE, OPS, active, output
from scripts.oracle_qa import SIZES

sizes = dict(locomo=1509, os=257, db=351, alfworld=360, kg=198, webshop=350)
live = active()
alerts = []


def cell(m, e, total):
    p = output(m, e)
    status = p / "status.md"
    if not status.exists():
        return (
            "starting"
            if (m, e) in live
            else ("plan" if (p / "plan.json").exists() else "-")
        )
    head = status.read_text().split()
    if len(head) < 2:
        return "reading"
    state, progress = head[:2]
    n, size = map(int, progress.split("/"))
    age = int((time.time() - status.stat().st_mtime) / 60)
    if size != total:
        alerts.append(f"{m}/{e} expected {total}, found {size}")
        return "mismatch"
    if state == "COMPLETED" and n == total:
        return "done"
    if (m, e) in live:
        if age >= 15:
            alerts.append(f"{m}/{e} last status {age} min ago")
        return f"{n}*"
    if state == "RUNNING":
        state = "NO PID"
    alerts.append(f"{m}/{e} {state}  {progress}")
    return f"{n}!"


print(
    "E9.4",
    datetime.now(timezone(timedelta(hours=8))).strftime("%F %T UTC+8"),
    " | * active  ! check  - no status",
)
print(f"{'Transfer':<16}" + "".join(f"{e:>10}" for e in sizes))
print(f"{'Probes':<16}" + "".join(f"{n:>10}" for n in sizes.values()))
for m in METHODS[-2:][::-1] + METHODS[:-2]:
    print(
        f"{m:<16}"
        + "".join(
            f"{cell(m, e, n):>10}" if m != "oracle" or e == "locomo" else " " * 10
            for e, n in sizes.items()
        )
    )
print(
    "Oracle QA | "
    + " | ".join(f"{e} {cell('oracle', e, SIZES[e])}/{SIZES[e]}" for e in ONLINE)
)
for msg in alerts:
    print(msg)
for m, e in sorted(live):
    p = output(m, e) / "status.md"
    if p.exists():
        print(f"{m}/{e:<10}", p.read_text().split("\n")[0])
d = BASE.parents[1] / "dashboard.md"
if d.exists():
    for line in d.read_text().splitlines()[:10]:
        if line.startswith(("| vLLM", "| Agent ", "| Memory ", "| Judge ")):
            print(line)
if shutil.which("nvidia-smi"):
    gpu = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu,power.draw",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    )
    print("GPU  " + "  |  ".join(gpu.stdout.splitlines()))
print(f"Disk {shutil.disk_usage(OPS).free / 2**30:.1f} GiB free")
