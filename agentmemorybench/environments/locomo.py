"""Read the public LoCoMo-Refined export and locate each QA's first usable session."""

import json
from dataclasses import dataclass, field
from pathlib import Path

PUBLIC = Path(__file__).resolve().parents[2] / ".venv/locomo-refined/data/public"


@dataclass
class History:
    sessions: dict[int, str]
    questions: dict[int, list[dict]] = field(default_factory=dict)
    excluded: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return sum(map(len, self.questions.values()))


def load_histories(data: Path = PUBLIC) -> dict[int, History]:
    histories = {}
    evidence = {}
    with (data / "conversations.jsonl").open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            user = record["conversation_idx"]
            sessions = {}
            evidence[user] = {}
            for session in record["sessions"]:
                number = session["session_index"]
                lines = [session["date_time"]]
                for msg in session["messages"]:
                    evidence[user][msg["dia_id"]] = number
                    lines.append(f"{msg['speaker']}: {msg['text']}")
                sessions[number] = "\n".join(lines)
            histories[user] = History(sessions)

    with (data / "questions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            if row["is_multi_modality"] or str(row["category"]) not in {"1", "2", "3", "4"}:
                continue
            user = row["conversation_idx"]
            history = histories[user]
            ids = row["evidence"]
            if not ids or not all(key in evidence[user] for key in ids):
                history.excluded.append(row["qa_id"])
                continue
            number = max(evidence[user][key] for key in ids)
            question = {
                k: row[k]
                for k in ("qa_id", "conversation_idx", "qa_index", "category", "question", "answer")
            }
            history.questions.setdefault(number, []).append(question)
    return histories
