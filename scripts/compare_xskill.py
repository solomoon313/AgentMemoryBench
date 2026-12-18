"""Matched XSkill ingestion pilot. One isolated workspace per view."""

import argparse
import json
import os
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

from agentmemorybench import siliconflow
from agentmemorybench.memories.xskill.memory import TOOL_LIMIT
from agentmemorybench.memories.xskill.trajectory import convert

MODEL = siliconflow.DEFAULT_AGENT_MODEL

SKILL = "sql-extrema"


def trial(view, root, config, output):
    from xskill.agents.agno_factory import make_default_factory
    from xskill.agents.task_agent import TaskAgent, _extract_user_queries
    from xskill.pipeline.atom import AtomTaskStore
    from xskill.pipeline.runner import process_atom_task
    from xskill.skill.git import init_imported_repo_on_main

    raw = Path("tests/fixtures/xskill_sql.jsonl").read_text(encoding="utf8")
    md, meta = convert(raw, view=view, reward=1)
    views = output / "views"
    views.mkdir(exist_ok=True)
    (views / f"{view}.md").write_text(md, encoding="utf8")
    folder = root / view
    folder.mkdir()
    path = folder / "traj_sql.md"
    path.write_text(md, encoding="utf8")
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf8")
    skills = folder / "skills"
    seed = skills / SKILL
    seed.mkdir(parents=True)
    body = next(
        event["message"]["content"][0]["text"]
        for event in map(json.loads, raw.splitlines())
        if event.get("isMeta")
    ).split("\n\n", 1)[1]
    (seed / "SKILL.md").write_text(
        f"---\nname: {SKILL}\ndescription: Find minimum or maximum values in SQL and return all tied records.\n---\n{body}",
        encoding="utf8",
    )
    init_imported_repo_on_main(seed, "seed")
    store = AtomTaskStore(root=folder)
    spill = folder / "spill"
    spill.mkdir()

    def factory(stage):
        return partial(
            make_default_factory(config, stage=stage, spill_root=spill),
            tool_call_limit=TOOL_LIMIT,
            retries=0,
        )

    split = TaskAgent(agno_agent_factory=factory("split"), store=store, skill_dir=skills)
    atoms = split.run(traj_id=path.stem, traj_path=path)
    result = dict(
        model=MODEL,
        view=view,
        tool_call_limit=TOOL_LIMIT,
        queries=_extract_user_queries(md.splitlines()),
        atoms=[],
    )
    for atom in atoms:
        row = dict(
            start=atom.offset_start,
            end=atom.offset_end,
            summary=atom.summary,
            intent=atom.intent,
            ux=atom.ux_score,
            used=atom.used_skills,
        )
        result["atoms"].append(row)
        print(view, json.dumps(row, ensure_ascii=False), flush=True)
        info = process_atom_task(
            atom_id=atom.atom_id,
            config=config,
            skill_dir=skills,
            store=store,
            embed_client=None,
            agno_agent_factory=factory("cluster"),
            db_path=folder / "registry.db",
            spill_root=spill,
        )
        row["assignments"] = info["skill_assignments"]
    result["new"] = sorted(
        p.name
        for p in skills.iterdir()
        if p.is_dir() and p.name != SKILL and not p.name.startswith(".")
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(f"outputs/xskill-abcd-local-limit{TOOL_LIMIT}")
    )
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    key = siliconflow.api_key("XSkill")
    config = dict(
        llm=dict(
            model=MODEL,
            base_url=siliconflow.LOCAL_URL,
            api_key=key,
            max_context=32768,
            max_tokens=4096,
            temperature=0,
            extra_body=dict(chat_template_kwargs=dict(enable_thinking=False)),
            max_retries=2,
            client_max_retries=1,
            request_timeout=90,
        ),
        skill_opt=dict(enabled=False),
        canary=dict(enabled=False),
    )
    with TemporaryDirectory(ignore_cleanup_errors=True) as home:
        os.environ.update(HOME=home, USERPROFILE=home, AGNO_TELEMETRY="false")
        for view in "ABCD":
            dest = args.output / f"{view}.json"
            if dest.exists():
                if json.loads(dest.read_bytes()).get("tool_call_limit") != TOOL_LIMIT:
                    raise SystemExit("Incompatible XSkill pilot budget. Choose a fresh --output.")
                continue
            print("Running", view, flush=True)
            try:
                with TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                    result = trial(view, Path(tmp), config, args.output)
            except RuntimeError as exc:
                print(
                    view, type(exc).__name__, str(exc).replace(key, "[redacted]")[:180], flush=True
                )
                continue
            dest.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
            print(view, result["new"], flush=True)
    if any(not (args.output / f"{view}.json").exists() for view in "ABCD"):
        raise SystemExit("Incomplete groups. Repeat to resume missing groups.")


if __name__ == "__main__":
    main()
