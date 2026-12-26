# Replay attribution V8

For the default loopback gateway the launcher supplies the local placeholder when no key is set. Other gateways require an explicit ANTHROPIC_API_KEY. Use `bash judge_v8/dsw.sh run --methods streamicl --retry-only --jobs 1` to retry saved failures without starting new cases. Previous failed attempts remain in the results folder with a .retry suffix.

Run from the repository or the extracted package. Set AMB_REPO_DIR to the checkout with the benchmark Python and Claude Code environments, default /mnt/workspace/AMB-E9-4. The local output folder defaults to /mnt/workspace/amb-judge-v8 and contains private case evidence. Keep it private and preserve it before resetting DSW.

```bash
bash judge_v8/dsw.sh prepare --first "$FIRST_EVIDENCE_DIRECTORY"
bash judge_v8/dsw.sh status
bash judge_v8/dsw.sh smoke --jobs 1
bash judge_v8/dsw.sh run --methods mem0 awm --jobs 2
bash judge_v8/dsw.sh report
```

Only run and smoke invoke Qwen/Qwen3.8-27B via Claude Code MCP. Smoke selects up to four pending cases across special evidence types and saves real results. --limit caps new cases. Repeat run to resume. --retry-errors also schedules CLI failures without an accepted verdict. A post-commit CLI error preserves the accepted result. One writer per output folder. Status is read-only. Use a new --out directory for a changed panel, evidence extractor or judge protocol. Prepare freezes each complete method independently, skips existing panels, and reports missing full replay reports. It requires the directory containing first.jsonl from scripts/recover_first.py for StreamICL and Chunk-RAG.

The displayed A/B mapping hides order and explicit scores until the judge locks a decision per side. Method names are omitted from instructions. Descriptions and task behavior can still reveal clues. Free text uses displayed labels. Structured citations, memory side and injection offsets use chronological A/B. Offsets are Python character indices, end exclusive. Skill content uses its own span and name. Trace evidence may include reconstructed ranked prefixes and worker-only steps without model-level visibility for legacy runs. Interpret their exposure as initial availability, not proof of continued attention. History resets with unresolved links, conflicting task identity, or missing evidence are queued for manual review. Budget-only WebShop variation is retained and requires a price assessment.

summary.csv reports pooled event ratios by method and kind. Helpful counts related gains over FF+FS, harmful counts related losses over SF+SS, related counts either over FS+SF. This describes how memory changes align with flips. A cited memory may belong to either chronological side and its own effect is separate. The rates require at least 30 denominator observations and no pending or failed scheduled verdicts. Review and insufficient cases remain in denominators. Coverage counts accepted verdicts including insufficient. Inspect these counts and cases.csv before interpreting rates. No causal intervention is performed.
