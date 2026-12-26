# Two-case memory intervention

Development only. Run inside the checkout with the frozen E8 inputs on DSW. For the offline bundle see its RUNBOOK.md. Set the original AMB_JUDGE_URL if remote and supply AMB_JUDGE_API_KEY through the environment for run. Keep outputs and the plan private. Do not change CLI versions, model configuration or history files between trials.

    .venv/bin/python -m intervention preflight
    .venv/bin/python -m intervention run --limit 6
    .venv/bin/python -m intervention run
    .venv/bin/python -m intervention check
    .venv/bin/python -m stats.pilot "$OUT/results.jsonl"

OUT defaults to /mnt/data/AgentMemoryBench/outputs/qwen38-27b/intervention/acl1226-v1. The default V7 panel is /mnt/workspace/amb-judge-pilot-1225c/panel.jsonl. Use identical --out, --panel and --root paths for preflight and inference. --offline skips the controller check at preflight only. Inspect the frozen replacement source and text in plan.json before starting. Use a fresh directory to change the protocol. Touch "$OUT/STOP" to drain after the current trial and clear just that sentinel after the process exits. --limit is a cumulative limit. Do not count old formal observations. Mock runs require a separate --out.

Two later-side injections are fixed independently of any new verdict. Original retains the complete model-visible input, removal drops the nominated whole unit, replacement swaps it in place. Require both character and token discrepancies at most 12%. Prefer an unrelated earlier successful episode. A synthetic placebo, when used, controls presentation and length but does not establish semantic neutrality. The process preserves its provenance separately. Ten time blocks randomize within-case order. Each trial gets a fresh session. Unknown protocol drift must be inspected before summary. Subtracting arm rates estimates a local contrast under the new runtime; it does not identify the cause of any single historical outcome.

Use python -m intervention.link "$OUT/plan.json" "$DEV" after running a V10 development comparison. Only same_later_unit matches the nominated exposure. Never recode abstention or a different citation into a supported prediction. The pilot has little power and cannot validate the full judge population. See stats/reliability.py for independent sampling and human comparisons.
