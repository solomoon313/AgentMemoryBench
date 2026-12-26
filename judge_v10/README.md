# V10 attribution development

V10 estimates support for a specific observed cue changing a decision in an adjacent reversal. It cannot establish causal effects. Original rewards and IDs are frozen. Exposure, retrieval order, a missing cue or divergence from a correct memory do not suffice. The default direct protocol measures a deliberately restricted form of uptake. Paraphrases, indirect procedural influences, ambiguous inputs and evidence gaps can reduce coverage.

Use the reviewed V8 panel and the verified First reconstruction directory. Run the launcher in this checkout or the independent deployment bundle with a linked .venv and Claude Code. Output contains private evidence. Keep development and holdout separate.

    export DEV=/mnt/workspace/amb-v10-dev
    bash judge_v10/dsw.sh prepare --first "$FIRST" --out "$DEV" --v8 "$V8"
    bash judge_v10/dsw.sh run --out "$DEV" --limit 2
    bash judge_v10/dsw.sh report --out "$DEV"
    python -m intervention.link "$OUT/plan.json" "$DEV"

Default prepare resolves two known development cases via source coordinates including the older V7 ID. Inspect the PREP lines first. Use a fresh destination whenever changing evidence, tools or protocol. For a comparative pilot specify --variants direct anchor frozen --orders base swap repeat --limit 18. Scheduling order is shuffled, inference is serial, the default limit is two new attempts, and retries require --retry-errors. Reuse the same command to resume. Stop after a case by creating a STOP file in the output directory. Remove that sentinel only after stopping. One worker holds the directory lock.

All variants blind explicit scores and chronological order, put public events before hidden units, and audit actual model-facing tool receipts. The agent can still infer outcome from public behavior. Reversed order is a fresh call with fixed evidence, repeat uses the original display. Match canonical evidence IDs and physical side before computing agreement. A and B are experimental sensitivity baselines. A requests a literal anchor after reading the context. B freezes distinctive phrases first and screens for a unique match. The direct protocol freezes choices, checks both sides and later observations, requires a rival explanation, rejects common cues and unresolved gaps, and conservatively abstains on some negations. Lexical checks do not settle semantic entailment.

A result is quarantined if successful reads or locking receipts were never visible to the judge before the commitment. A successful MCP submission is not proof of a correct attribution. The reported outcome on the cited side is descriptive. A supported gain can reflect a previously harmful cue disappearing. A supported loss can reflect a helpful cue disappearing.

For independent validation use stats/reliability.py dev-targets, draw, then prepare --sample sample.json in a fresh directory. Verify the full development exclusion list. Use python -m stats.validation packets DIR and distribute only the assigned stage of a rater packet at each round. Keep PRIVATE.json and the identity mapping confidential. After the two reviewers and independent adjudicator complete forms use python -m stats.validation score DIR --sample sample.json. Evidence-review losses and failures remain separate, and n=2 pilots must never be used as reliability estimates.

## Reviewed protocol (10.1)

Select --variants reviewed explicitly. The original direct variant is unchanged.
A lock that permits only insufficient indicates a mandatory trace restriction.
The tool requires mechanism=gap and a read on both sides. The recorded verdict
marks forced_gap, with the gaps in original side coordinates. Free text remains
in the raw calls only. Do not treat it as a finding about memory contents.
All other submissions require a full read of both sets, including abstentions.
Full read means the units were returned and the receipt audit must still pass.
It cannot establish attention or semantic correctness. Comparison exports
record evidence_status. Forced abstentions remain in the denominator and are
counted separately by stats.validation. No historical verdict is overwritten.
