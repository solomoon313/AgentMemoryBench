"""One isolated online XSkill update using upstream Agno agents."""

import json
import os
import sys
import time
from copy import copy
from functools import wraps
from hashlib import sha256
from pathlib import Path

from ... import siliconflow
from ...services import MEMORY, thinking_off
from ..base import _add
from .memory import LIMITS, METRICS, OUTPUT_LIMIT


def record_call(metrics, row):
    phase = row["stage"]
    prompt, completion = row["tokens"]
    metrics[f"{phase}_calls"] += 1
    key = f"{phase}_tokens"
    metrics[key] = _add(metrics[key], _add(prompt, completion))
    metrics[f"{phase}_forced_finals"] += int(row["final"])
    metrics[f"{phase}_length_finishes"] += int(row["finish"] == "length")
    key = f"{phase}_output_cap"
    metrics[key] = _add(
        metrics[key], None if completion is None else int(completion >= OUTPUT_LIMIT)
    )


def description_instructions(stage, prompt):
    """Localize the discovery field at creation and editing, before Agno sees it."""
    if stage == "cluster":
        return prompt.replace("2-3 句中文", "2-3 句英文")
    if stage == "edit":
        return prompt.replace(
            "description: |\n  <用 YAML",
            "description: |\n  <整个 description 字段只用英文撰写，包括触发表述和导航。用 YAML",
            1,
        ).replace("按任务类型见正文索引、写完跑自检", "See the task index and run the final checks")
    return prompt


def stop_at_last_boundary(tools, path, info):
    from xskill.agents.task_agent import _extract_user_blocks

    # TaskAgent has already found at least one pending User block. Its
    # resume filter drops only a prefix, so the last boundary is unchanged.
    lines = path.read_text(encoding="utf8").splitlines(keepends=True)
    last = max(_extract_user_blocks(lines))
    submit = next(tool for tool in tools if tool.name == "submit_atom")

    def after_submit(fc):
        # Upstream returns error strings even for a successful Python call.
        if str(fc.result).startswith("ok:") and int(fc.arguments["start_line"]) == last:
            fc.function.stop_after_tool_call = True
            info["split_last_line"] = last

    submit.post_hook = after_submit


def learn(root, name, info):
    from xskill.agents import agent_tools
    from xskill.agents.agno_factory import make_default_factory
    from xskill.agents.skill_edit_agent import SkillEditAgent
    from xskill.agents.task_agent import TaskAgent
    from xskill.canary import append_ux_score, merge_staging_to_main
    from xskill.pipeline.atom import AtomTaskStore
    from xskill.pipeline.runner import process_atom_task
    from xskill.skill import candidates
    from xskill.skill.git import current_branch, run_git

    skills = root / "skills"
    skills.mkdir(exist_ok=True)
    traj = root / "trajectories"
    spill = root / "spill"
    spill.mkdir(exist_ok=True)
    db = root / "registry.db"
    store = AtomTaskStore(root=traj)
    config = dict(
        llm=dict(
            model=os.environ["XSKILL_MODEL"],
            base_url=MEMORY.get("base_url", siliconflow.LOCAL_URL),
            api_key=siliconflow.api_key("XSkill"),
            max_context=MEMORY.get("max_context", 32768),
            max_tokens=OUTPUT_LIMIT,
            temperature=0,
            extra_body=thinking_off(MEMORY.get("provider", "vllm")),
            max_retries=1,
            client_max_retries=0,
            request_timeout=MEMORY.get("timeout", 90),
        ),
        skill_opt=dict(enabled=False),
        canary=dict(enabled=False),
    )

    info["max_context"] = config["llm"]["max_context"]
    metrics = info["metrics"] = dict.fromkeys(METRICS, 0)

    def factory(stage, progress=""):
        limit = LIMITS[stage]
        build = make_default_factory(config, stage=stage, spill_root=spill)

        def create(**kwargs):
            if stage == "split":
                stop_at_last_boundary(kwargs["tools"], traj / f"{name}.md", info)
            elif stage == "cluster":
                # Keep the native reader for existing folders, including unpublished skills.
                reader = copy(agent_tools.skill_read)
                original = reader.entrypoint

                @wraps(original)
                def read(skill_name):
                    slug = agent_tools._slugify(skill_name)
                    if (skills / slug).is_dir():
                        return original(skill_name=skill_name)
                    metrics["cluster_missing_skill_reads"] += 1
                    names = sorted(
                        p.name
                        for p in skills.iterdir()
                        if p.is_dir() and not p.name.startswith(".")
                    )
                    return (
                        f"error: skill {slug} not found. Existing skills: {', '.join(names)}. "
                        "If none matches, use new_skill_folder to create a new skill, then use "
                        "add_task_to_skill to complete the assignment. Do not guess additional skill names."
                    )

                reader.entrypoint = read
                kwargs["tools"] = [
                    reader if t is agent_tools.skill_read else t for t in kwargs["tools"]
                ]
            kwargs["instructions"] = [
                description_instructions(stage, text) for text in kwargs["instructions"]
            ]
            agent = build(**kwargs, tool_call_limit=limit, retries=0)
            api = agent.model.get_client().chat.completions
            send = api.create
            calls = requested = 0

            def counted(**params):
                nonlocal calls, requested
                if info.get("error"):
                    raise RuntimeError(info["error"])
                # Agno 3.3.4 skips excess executions but continues offering tools.
                final = requested >= limit or calls >= limit
                if final:
                    params.pop("tools", None)
                    params.pop("tool_choice", None)
                    params.pop("parallel_tool_calls", None)
                calls += 1
                started = time.monotonic()
                try:
                    reply = send(**params)
                except Exception as exc:
                    # Agno can consume SDK failures before returning a run status.
                    info["error"] = f"{stage}: {type(exc).__name__}"
                    try:
                        siliconflow.check_account_error(exc, "XSkill")
                    except siliconflow.AccountPaused as error:
                        info["account_error"] = str(error)
                    raise
                u = reply.usage
                info["tokens"].append([u.prompt_tokens, u.completion_tokens] if u else [None, None])
                info["stages"].append(stage)
                choice = reply.choices[0]
                tools = choice.message.tool_calls or []
                requested += len(tools)
                last = params["messages"][-1]
                row = dict(
                    event=name,
                    stage=stage,
                    progress=progress,
                    call=calls,
                    requested=requested,
                    limit=limit,
                    final=final,
                    finish=choice.finish_reason,
                    tokens=info["tokens"][-1],
                    seconds=round(time.monotonic() - started, 3),
                    tools=[t.function.name for t in tools],
                    args_hash=[
                        sha256(t.function.arguments.encode()).hexdigest()[:12] for t in tools
                    ],
                    previous_tool_error=last["role"] == "tool"
                    and str(last.get("content")).lower().startswith("error:"),
                )
                record_call(metrics, row)
                with open(os.environ["AMB_XSKILL_PROGRESS"], "a", encoding="utf8") as log:
                    print(json.dumps(row), file=log)
                if final and tools:
                    info["error"] = f"{stage}: tool request after final tool-free turn"
                    raise RuntimeError(info["error"])
                return reply

            api.create = counted
            return agent

        return create

    meta = json.loads((traj / f"{name}.json").read_text(encoding="utf8"))
    # Only previously published XSkill skills count. Exclude Claude built-ins
    # and tools used by the learning agents themselves.
    if meta["source"] != "locomo_session":
        available = {p.name for p in (root / "published").iterdir() if (p / "SKILL.md").is_file()}
        calls = [c for c in meta["skill_calls"] if c["name"] in available]
        loads = sum(c["success"] and c["body_seen"] for c in calls)
        metrics.update(
            skill_available_targets=int(bool(available)),
            skill_invoked_targets=int(bool(calls)),
            skill_loaded_targets=int(bool(loads)),
            skill_invocations=len(calls),
            skill_loads=loads,
        )
    started = time.monotonic()
    atoms = TaskAgent(agno_agent_factory=factory("split"), store=store, skill_dir=skills).run(
        traj_id=name, traj_path=traj / f"{name}.md"
    )
    metrics["split_elapsed_s"] = time.monotonic() - started
    started = time.monotonic()
    for index, atom in enumerate(atoms, 1):
        result = process_atom_task(
            atom_id=atom.atom_id,
            config=config,
            skill_dir=skills,
            store=store,
            embed_client=None,
            agno_agent_factory=factory("cluster", f"{index}/{len(atoms)}"),
            db_path=db,
            spill_root=spill,
        )
        assignments = result["skill_assignments"]
        if not assignments:
            raise RuntimeError(f"No recorded XSkill assignment for {atom.atom_id}")
        info["atoms"].append(
            dict(
                id=atom.atom_id,
                ux=atom.ux_score,
                reported=atom.used_skills,
                assignments=assignments,
            )
        )

    metrics["cluster_elapsed_s"] = time.monotonic() - started
    context = agent_tools.create_agent_tool_context(
        skill_dir=skills,
        data_dir=skills,
        config=config,
        atom_skill_dir=skills,
        atom_store=store,
        default_traj_root=traj,
        spill_root=spill,
        registry_db_path=db,
    )
    main = []
    with agent_tools.use_agent_tool_context(context):
        for folder in sorted(skills.iterdir()):
            if folder.name.startswith(".") or not (folder / ".git").is_dir():
                continue
            branch = current_branch(str(folder))
            if branch == "main" and folder.name in meta["used_skills"] and atoms:
                sha = run_git(["rev-parse", "main"], cwd=str(folder))[1].strip()
                append_ux_score(
                    folder,
                    traj_id=name,
                    skill_name=folder.name,
                    side="main",
                    commit_sha=sha,
                    score=sum(a.ux_score for a in atoms) / len(atoms),
                    reasons="Observed native Skill load; episode mean UX",
                )
            ready = candidates.ready_for_promotion_v2(candidates.load_candidates(folder))
            if ready:
                editor = SkillEditAgent(
                    skill_dir=folder,
                    store=store,
                    agno_agent_factory=factory("edit"),
                    llm_cfg=config["llm"],
                    traj_root=traj,
                )
                if branch == "baby" or editor._main_has_ux_score():
                    started = time.monotonic()
                    if not editor.maybe_run():
                        raise RuntimeError(f"Skill edit did not commit: {folder.name}")
                    if branch == "main" and not merge_staging_to_main(folder):
                        raise RuntimeError(f"Could not promote {folder.name}")
                    info["published"].append(folder.name)
                    metrics["edit_elapsed_s"] += time.monotonic() - started
            if current_branch(str(folder)) == "main":
                main.append(folder.name)
    info["loaded"] = meta["used_skills"]
    metrics["skills_published"] = len(info["published"])
    (root / "main.json").write_text(json.dumps(main), encoding="utf8")


def main():
    root = Path(sys.argv[1])
    info = dict(atoms=[], published=[], tokens=[], stages=[])
    try:
        learn(root, sys.argv[2], info)
    except Exception as exc:
        info.setdefault("error", siliconflow.redact(f"{type(exc).__name__}: {exc}")[:500])
    (root / "result.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf8"
    )


if __name__ == "__main__":
    main()
