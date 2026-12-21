# XSkill ingestion

[SkillNerds/xskill 4cc4bf1](https://github.com/SkillNerds/xskill/tree/4cc4bf1f6ab8a132ee4114215588621a4278280c)
is MIT licensed. The bundled LICENSE applies to the adapted function in
`claude_adapter.py`, taken from `src/xskill/ecosystems/claude_code.py`.
AMB removes seven slices that cap the query, user and assistant text,
tool arguments and observations. Only LF separates JSONL records.
The upstream treatment of thinking blocks, its duplicate Initial Query
heading and the agents' own context budgets are unchanged.

## Default online view

Starting with v12 the relay retains only published project names in the
Claude Code 2.1.143 skill catalog, including repeated requests and token
counts. With no published skills it removes that reminder. The native
Skill tool remains available. Named permissions and dontAsk prevent
loading unlisted built-ins such as update-config. The Messages trace
records the forwarded input. The native CLI log is preserved separately.
This changes the first task input, so v12 starts from empty memory with
the same frozen plans and inherits no previous answers or snapshots.

`convert(raw, reward=...)` keeps each actual user turn once and retains the
first query in metadata. Since v11 the runner passes the pre-event catalog.
For names in that catalog it associates a Skill body with its tool receipt
using `sourceToolUseID`. For other names it keeps the call and receipt
but omits the instruction body from the learning Markdown and tool output
metadata. The audit keeps `body_seen` and marks `body_filtered`. Raw agent
logs, tool permissions, and task scoring are unchanged. Tool output headings
are indented so TaskAgent cannot mistake embedded examples for user turns.
The sidecar's `skill_calls` records each invocation and
`used_skills` lists distinct names with a successful receipt and observed
body. These are episode-level audit fields, separate from the agent's
per-atom self-report. They do not establish whether the advice was followed.

If the native log is absent, a graded event may use the original request
saved with the event and the model-visible Messages capture. This view is
marked `messages-v1`. It pairs tool responses by ID and accepts a Skill body
only after the matching successful receipt. Incomplete captures and history
replacements stop the update. No native file is synthesized on disk.

## Online learning protocol

Set `memory.max_context` in the services TOML to match the learning server's
input-plus-output window. The current configuration uses 262144 tokens.
Legacy configs without this key default to 32768. Each new update receipt
records the window. The learning reply cap remains 4096 tokens. Keep the
change boundary when continuing a stream that began with a smaller window.

Each event runs in a separate process so the upstream registry, tool context
and SQLite handles cannot persist across streams. The online runner replaces
wall-clock watcher polling with one synchronous learning pass per event.
Both successful and unsuccessful scored episodes provide scalar feedback.
An unscored session is one dated user message. No task references are added.

TaskAgent.run splits the Markdown. For every atom, process_atom_task runs
TaskClusterAgent with its original tools. AMB v6 changes the requested
description language to English in both TaskClusterAgent creation instructions
and the SkillEditAgent frontmatter schema, including its navigation example.
TaskAgent, routing and scoring rules, body language and Claude's skill selection
are unchanged. The default candidate threshold is 10 per skill. Only main
versions are copied to Claude Code. No vector lookup is run by AMB.
SkillEditAgent.maybe_run retains the upstream requirement that a main skill
has been used before it can be edited. For that gate, a verified load earns
one record with the mean TaskAgent UX score for the episode. Model-reported
names remain in the atom records. No description optimization or traffic
split runs. An accepted staging change merges into main immediately.

In v7, AMB uses the pinned TaskAgent User-block parser to find the last
legal split boundary. An Agno post-hook ends the split run when submit_atom
accepts that boundary (including a successful merge). Further starts must
be strictly increasing, so none remain. Rejected proposals leave the run
open for corrections. TaskAgent still derives ranges and checks EOF coverage.
The update receipt records the accepted boundary in `split_last_line`.

Since v5, AMB uses the configured memory model through the original Agno factory.
Agno 3.3.4 can keep offering tools after refusing further executions.
In v9, only the cluster agent's `skill_read` changes for a missing directory.
The error lists existing non-hidden skill folders and suggests creation and
assignment when none matches. Existing candidate folders retain upstream
behavior. Each such miss increments `cluster_missing_skill_reads`. No skill
is created or assigned automatically.

In v10 AMB allows 32 tool requests or model calls per split, 20 per cluster
agent run and 64 per edit run. A main skill can receive up to 20 candidates
per batch. Reading their metadata could consume the entire v7 budget.
After either limit, AMB removes tools for one final completion. A tool
request on this final turn fails the update. AMB keeps upstream output
validation. This limit does not apply to
the task-solving Claude process. A memory slot covers a serial learning pass
with a 1,800-second subprocess timeout. This includes all three learning
phases. The request timeout and 4,096-token output budget are
unchanged. Failed updates roll back to the previous snapshot.
For v10 to v11, scripts/migrate_xskill.py reconstructs the pre-event catalog
from earlier publication receipts. The first external body ends reuse eligibility.
Restore the latest safe snapshot and retain the answer at its boundary if available.
The v10 directory stays intact. Each reuse.json and the batch migration.json
identify inherited results and rollback points. The prior v9 to v10 budget
audit remains available at commit c163534.
Successful updates save the skill repositories, candidates, atoms and
trajectories before writing the event receipt. A receipt can recover an
update that finished before AMB saved the corresponding done checkpoint.
