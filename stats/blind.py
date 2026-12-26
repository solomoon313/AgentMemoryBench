"""Offline blind annotation packets for the legacy prepare.py panel. Stdlib only."""

import argparse
import csv
import json
import random
from pathlib import Path


def prepare(rows, folder, seed):
    rng = random.Random(seed)
    rng.shuffle(rows)
    folder.mkdir(parents=True, exist_ok=False)
    forms = [
        "decision_A decision_B difference downstream_A downstream_B competing_path",
        "contrast memory_id quote visible_at adoption alternative gaps provisional_side",
        "label side mechanism score_review confound rationale",
    ]
    keys = []
    for index, item in enumerate(rows, 1):
        case = item["case"]
        order = rng.choice(["AB", "BA"])
        token = f"item{index:04d}"
        stages = [dict(token=token, task=case["task"]), dict(token=token), dict(token=token)]
        key = dict(
            token=token, id=item["id"], displayed_to_original=dict(zip("AB", order)), events={}
        )
        for display, source in zip("AB", order):
            run = case[source]
            trajectory, memory = [], []
            stages[0][display] = trajectory
            stages[1][display] = dict(memory=memory, gap_count=len(run["gaps"]))
            stages[2][display] = dict(reward=run["reward"], success=int(run["reward"] == 1))
            for event in run["events"]:
                is_mem = event["kind"] == "memory"
                events = memory if is_mem else trajectory
                event_id = f"{display}{'m' if is_mem else 't'}{len(events) + 1}"
                key["events"][event_id] = event["id"]
                entry = {k: event[k] for k in ("kind", "step", "text")}
                if is_mem:
                    entry["visible_steps"] = event["visible_steps"]
                events.append(dict(id=event_id, **entry))
        keys.append(key)
        for n, stage in enumerate(stages, 1):
            sub = folder / f"stage{n}"
            sub.mkdir(exist_ok=True)
            (sub / f"{token}.json").write_text(
                json.dumps(stage, ensure_ascii=False, indent=2), encoding="utf8"
            )
    for n, fields in enumerate(forms, 1):
        with (folder / f"stage{n}" / "form.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["token", *fields.split()])
            writer.writerows([[k["token"], *([""] * len(fields.split()))] for k in keys])
    (folder / "PRIVATE.json").write_text(json.dumps(keys, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    prepare(
        [
            json.loads(line)
            for line in args.panel.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ],
        args.output,
        args.seed,
    )
