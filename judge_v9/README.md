# V9.1 paired evidence pilot

Keep the previous V8 folder intact. This pilot reuses four frozen StreamICL execution pairs, including their original decisions available for inspection, scores and blinded order. It never sends the V8 verdict to the model. It is a targeted regression check, not an estimate of general accuracy.

    bash judge_v9/dsw.sh prepare --first /path/to/first-evidence-directory
    bash judge_v9/dsw.sh smoke
    bash judge_v9/dsw.sh report

The original and new locations default to /mnt/workspace/amb-judge-v8 and /mnt/workspace/amb-judge-v91-pilot. Use --v8 and --out to override. The launcher uses AMB_REPO_DIR for the Python environment and Claude Code binary. Rerun smoke to resume. Use --retry-errors to retry failed CLI calls. Store case data, model outputs and logs privately.

Only actual injected characters are exposed. Full reads retain native boundaries when available, including embedded blank lines. Overview previews cannot support citations. The historical example audit checks unit sizes outside the prompt. A related execution-trajectory verdict requires an exact assistant action line and last recorded action. Inspect the actual rationale for contradictions. Neither a matching quote nor the model label proves causality.

Changing the segmentation and citation protocol together tests the combined change. Compare V8 and V9 on the same cases before any wider rollout. Only the four pilot cases are enabled in this entry point.

V9.1 exposes permanent trace gaps at decision lock. Overview displays the last recorded action but does not count as a full read. CLI failures are saved separately from abstentions. Other cases continue before the pilot exits with a nonzero status. Report the timeout used when comparing runs.
