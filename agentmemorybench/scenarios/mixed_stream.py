"""Freeze LoCoMo and AgentRL event order without starting workers or calling models."""

import argparse
import json
import random
from pathlib import Path

from ..environments import TASKS, Controller
from ..environments.controller import DEFAULT_URL
from ..environments.locomo import PUBLIC, History, load_histories

DOMAINS = ("db", "os", "kg", "alfworld", "webshop")


def assignments(histories: dict[int, History], pools: dict, task: str, seed: int) -> dict:
    """Choose (domain, index) for each execution slot. Input pools contain live worker IDs."""
    rng = random.Random(seed)
    order = list(DOMAINS)
    rng.shuffle(order)
    users = sorted(histories)
    rng.shuffle(users)
    pools = {d: sorted(ids, key=str) for d, ids in pools.items()}
    offsets = dict.fromkeys(DOMAINS, 0)
    if task == "ms-all":
        for domain, ids in pools.items():
            random.Random(f"{seed}:{domain}").shuffle(ids)

    result = {}
    for user in users:
        n = histories[user].count
        if task in DOMAINS:
            slots = [task] * n
        else:
            base, extra = divmod(n, len(order))
            slots = order * base + order[:extra]
            order = order[extra:] + order[:extra]
            random.Random(f"{seed}:{user}:slots").shuffle(slots)

        if task != "ms-all":
            # The balanced control keeps each selected task at its single-domain position.
            draws = {
                d: random.Random(f"{seed}:{user}:{d}").sample(ids, n) for d, ids in pools.items()
            }
            result[user] = [(d, draws[d][i]) for i, d in enumerate(slots)]
            continue

        # Cycle through each shuffled domain pool across histories, never within one.
        result[user] = []
        for domain in DOMAINS:
            if slots.count(domain) > len(pools[domain]):
                raise ValueError(f"Insufficient {domain} samples for history {user}")
        for domain in slots:
            ids = pools[domain]
            result[user].append((domain, ids[offsets[domain] % len(ids)]))
            offsets[domain] += 1
    return result


def schedule(history: History, draws: list, user: int, seed: int, pairs: int | None = None):
    """Insert one execution per QA. Never move QA beyond its last evidence session."""
    rng = random.Random(f"{seed}:{user}:events")
    events, references = [], []
    for number, text in sorted(history.sessions.items()):
        events.append({"kind": "session", "session": number, "text": text})
        questions = list(history.questions.get(number, []))
        rng.shuffle(questions)
        for row in questions:
            domain, index = draws[len(references)]
            pair = [
                {"kind": "qa", "qa_id": row["qa_id"], "question": row["question"]},
                {"kind": "execution", "task": TASKS[domain], "index": index},
            ]
            rng.shuffle(pair)
            events.extend(pair)
            references.append(row)
            if len(references) == pairs:
                return events, references
    return events, references


def write_plan(dest: Path, task: str, seed: int, user: int, history: History, draws: list, pairs):
    events, refs = schedule(history, draws, user, seed, pairs)
    manifest = dict(
        task=task, seed=seed, history=user, pairs=pairs, excluded=history.excluded, events=events
    )
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "manifest.json"
    with (dest / "questions.jsonl").open("w", encoding="utf-8") as file:
        for row in refs:
            print(json.dumps(row, ensure_ascii=False), file=file)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{path} | QA={len(refs)} execution={len(refs)} excluded={len(history.excluded)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=[*DOMAINS, "balanced-5", "ms-all"], required=True)
    parser.add_argument("--history", type=int, help="One LoCoMo index. Omit for all ten.")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--pairs", type=int, help="Smoke test prefix per history")
    parser.add_argument("--data", type=Path, default=PUBLIC)
    parser.add_argument("--output", type=Path, default=Path("outputs/plans"))
    parser.add_argument("--url", default=DEFAULT_URL)
    args = parser.parse_args()
    histories = load_histories(args.data)
    if args.history is not None and args.history not in histories:
        parser.error("Unknown history")
    if args.pairs is not None and args.pairs < 1:
        parser.error("--pairs must be positive")

    controller = Controller(args.url)
    domains = [args.task] if args.task in TASKS else DOMAINS
    pools = {d: controller.get_indices(TASKS[d]) for d in domains}
    draws = assignments(histories, pools, args.task, args.seed)
    for user, history in histories.items():
        if args.history is not None and user != args.history:
            continue
        dest = args.output / args.task / f"seed-{args.seed}" / f"locomo-{user}"
        if args.pairs:
            dest /= f"smoke-{args.pairs}"
        write_plan(dest, args.task, args.seed, user, history, draws[user], args.pairs)


if __name__ == "__main__":
    main()
