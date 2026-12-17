# Agent Workflow Memory prompt assets

Source: [Wang et al., Agent Workflow Memory](https://github.com/zorazrw/agent-workflow-memory/tree/8c0ff8cd11d648c8fceb99e4e42f37e3b75381b1/mind2web/prompt).

The two text files are the Mind2Web online defaults from the linked revision.
The upstream Apache 2.0 license is included as LICENSE. AgentMemoryBench
performs the task-format adaptation in the Python adapter.

## AgentMemoryBench adaptations

Both upstream text files remain unchanged. In [memory.py](../memory.py),
the adapter replaces the original phrase `web nagivation tasks` with
`agent tool-use tasks`. It supplies five full-reward executions from one
environment, each with a query, tool calls and observations. A batch may
produce several workflows or the literal `NONE`.

Starting with `online-tool-workflows-batch5-v2`, the Delta example illustrates
format and placeholders only. Query 4 requests May 23 but selects March 23,
and the `find_trip` routine appears only in Query 2. We keep these details
for source fidelity. After the example, the prompt asks the model to ground
each workflow in at least two distinct queries in the current batch, with
at least two shared steps. It requests a Markdown heading, a one-line
description and one observed tool call per line with task-specific values
replaced by placeholders. Tool outputs provide context for those actions.

The two-query requirement is a prompt instruction. The parser does not
verify semantic overlap. Recorded source positions identify the whole
batch, not the subset supporting a particular workflow.
