# AgentMemoryBench

AgentMemoryBench studies how agents retain and use facts about a user and experience from earlier actions across a sequence of tasks.

This branch starts a new implementation. It reuses the Docker environments from the [previous code release](https://github.com/solomoon313/AgentMemoryBench/tree/9dfda8dede15bf16518524e4614ed89344795413). The new runner is under development.

## Evaluation design

- **Mixed Stream** interleaves dialogue and interactive tasks that share a memory state.
- **Mixed Task** tests whether a single decision depends on both user history and earlier action outcomes.

The planned evaluation modes are Offline and Online, with Replay, Transfer and Repair as variants of Online.

## Earlier work

[Benchmarking Continual Agent Memory for Online Learning, Transfer, and Forgetting](https://openreview.net/forum?id=MSXbrNExax) appeared at the Lifelong Agents Workshop at ICLR 2026.
