"""Convert a native Claude Code session to XSkill Markdown and a JSON sidecar."""

import argparse
import json
from pathlib import Path

from agentmemorybench.memories.xskill.trajectory import convert


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Native session JSONL")
    parser.add_argument("--output", required=True, type=Path, help="Destination directory")
    parser.add_argument("--reward", type=float, help="Omit for unscored events")
    args = parser.parse_args()
    if args.session.suffix != ".jsonl":
        parser.error("Expected a Claude Code session .jsonl, not a proxy trace")
    md, meta = convert(args.session.read_text(encoding="utf8"), reward=args.reward)
    if not meta.get("query"):
        parser.error("No user query found in the session")
    args.output.mkdir(parents=True, exist_ok=True)
    stem = "traj_" + args.session.stem
    for suffix, text in [(".md", md), (".json", json.dumps(meta, ensure_ascii=False, indent=2))]:
        path = args.output / (stem + suffix)
        path.write_text(text, encoding="utf8", newline="\n")
        print(path)


if __name__ == "__main__":
    main()
