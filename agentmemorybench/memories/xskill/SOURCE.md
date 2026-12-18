# XSkill ingestion pilot

[SkillNerds/xskill 4cc4bf1](https://github.com/SkillNerds/xskill/tree/4cc4bf1f6ab8a132ee4114215588621a4278280c)
is MIT licensed. The bundled LICENSE applies to the adapted function in
`claude_adapter.py`, taken from `src/xskill/ecosystems/claude_code.py`.
AMB removes seven slices that cap the query, user and assistant text,
tool arguments and observations. Only LF separates JSONL records.
The upstream treatment of thinking blocks, its duplicate Initial Query
heading and the agents' own context budgets are unchanged.

## Default online view

`convert(raw, reward=...)` keeps each actual user turn once and retains the
first query in metadata. It associates a Skill body with its tool receipt
using `sourceToolUseID`. Tool output headings are indented in Markdown so
TaskAgent cannot mistake embedded examples for user turns. The sidecar
retains the original text. Its `skill_calls` records each invocation and
`used_skills` lists distinct names with a successful receipt and observed
body. These are episode-level audit fields, separate from the agent's
per-atom self-report. They do not establish whether the advice was followed.

If the native log is absent, a graded event may use the original request
saved with the event and the model-visible Messages capture. This view is
marked `messages-v1`. It pairs tool responses by ID and accepts a Skill body
only after the matching successful receipt. Incomplete captures and history
replacements stop the update. No native file is synthesized on disk.

## Online learning protocol

Each event runs in a separate process so the upstream registry, tool context
and SQLite handles cannot persist across streams. The online runner replaces
wall-clock watcher polling with one synchronous learning pass per event.
Both successful and unsuccessful scored episodes provide scalar feedback.
An unscored session is one dated user message. No task references are added.

TaskAgent.run splits the Markdown. For every atom, process_atom_task runs
TaskClusterAgent with its original tools. The original prompts control routing
and scoring. The default candidate threshold is 10 per skill. Only main
versions are copied to Claude Code. No vector lookup is run by AMB.
SkillEditAgent.maybe_run retains the upstream requirement that a main skill
has been used before it can be edited. For that gate, a verified load earns
one record with the mean TaskAgent UX score for the episode. Model-reported
names remain in the atom records. No description optimization or traffic
split runs. An accepted staging change merges into main immediately.

AMB v4 passes the no-thinking setting via chat_template_kwargs and
runs the task model through the original Agno factory using local
vLLM. As in v2, each learning agent is allowed 20 tool calls
per learning agent run (split, cluster, edit). This limit does not apply to
the task-solving Claude process. A memory slot covers a serial learning pass
with a 600-second timeout. Failed updates roll back to the previous snapshot.
Successful updates save the skill repositories, candidates, atoms and
trajectories before writing the event receipt. A receipt can recover an
update that finished before AMB saved the corresponding done checkpoint.

## Matched experiment

The fixture is a sanitized Claude Code 2.1.143 native session from a scripted
local Messages gateway and a mock SQL tool. The explicit task is to find
all tied minima. The example skill contains an unrelated export instruction
marked VIOLET-73, which was never executed. No private user data is needed.

- A removes Skill calls, receipts and linked metadata. This is an ablation
  on the same actions, not a fresh rollout with a different generation policy.
- B retains the upstream role mapping, including synthetic user text.
- C appends the linked body to the matching Skill result.
- D keeps the Skill call and receipt but omits the linked body.

All variants append the same scalar environment feedback and keep the same
catalog containing sql-extrema. Each starts with a fresh AtomTaskStore,
candidate buffer and skill repository. The official Agno factory runs
TaskAgent and process_atom_task (TaskClusterAgent) serially with local Qwen3.8-27B,
temperature zero, thinking disabled, a 20-call limit per agent run and
no Agno run retries. The standalone pilot stops before SkillEditAgent.
Earlier pilot results used eight calls per run. The new pilot uses a separate
output directory. Scores and skill usage are model reports, not ground truth.

From the checkout, install the xskill-pilot extra in an isolated Python 3.13
environment. Run `python -m scripts.compare_xskill --output outputs/my-pilot`.
This sends the fixture and agent prompts to local vLLM. Press Enter at
the hidden prompt or set XSKILL_VLLM_API_KEY. Use a fresh output
directory for a new trial. Existing group results are skipped.
