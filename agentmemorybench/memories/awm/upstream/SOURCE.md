# Agent Workflow Memory prompt assets

Source: [Wang et al., Agent Workflow Memory](https://github.com/zorazrw/agent-workflow-memory/tree/8c0ff8cd11d648c8fceb99e4e42f37e3b75381b1/mind2web/prompt).

The two text files are the Mind2Web online defaults from the linked revision.
The upstream Apache 2.0 license is included as LICENSE. AgentMemoryBench
performs the task-format adaptation in the Python adapter.

## AgentMemoryBench adaptations · online-workflows-unified-v4

Both upstream files remain unchanged. [The adapter](../memory.py) generalizes
the opening instruction to dialogue, QA and tool use. The Delta example
illustrates format only. Its fourth query requests May 23 but selects March 23,
and find_trip appears in only one query. Copied example descriptions are
filtered by case-insensitive line equality.

One chronological buffer per stream replaces the six buffers in v3.
Every session and every QA or execution with reward exactly 1 contributes
one event. The same prompt processes every batch of five without a domain
routing label. QA uses the agent prediction. Execution uses the original
request, actions and agent-visible tool observations. Reference answers and
judge explanations are excluded.

Workflows must describe at least two steps shared by two distinct events.
Tool steps use observed names. Other steps may use natural language.
Placeholders apply to variable action parameters. Workflows may retain
specific facts needed for correct application. The prompt permits NONE.
The parser checks structure only. Recorded positions identify the entire
batch, not a verified subset of supporting events.

A short tail stays pending. A completed batch closes even when it produces
NONE. Published workflows become searchable starting with the next event.
Stage 1 recovery keeps v4 plans, prompts, and receipts. On a normal stop,
a response consisting entirely of single-step sections (title, description,
one step) now closes the batch with zero writes. Mixed responses keep the
multi-step workflows. Empty replies, incomplete generations and unparseable
responses still fail. The counters awm_single_step_rejected (sections),
awm_all_single_step_batches and awm_none_batches cover only newly instrumented
batches (awm_batches_observed). Older receipts remain unclassified. Record
the recovery commit and cutover position for comparisons across runs.

Use a new output directory for v4 because v3 checkpoints encode a different
grouping and prompt.
