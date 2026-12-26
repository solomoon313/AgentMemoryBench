# December 26 integration notes

The collection captured files on disk and process working directories at one point in time. It cannot establish which Python source was loaded at process startup or which version produced earlier checkpoints.

* ACE Single uses the vLLM Curator schema only after a validation error on the same call. The deployed absolute output prefix is replaced by the standard single/runs/ace path suffix. The retry schema permits ADD operations. Keep such recoveries separate from unassisted updates.
* For historical EverOS Replay, AMB_EVEROS_REPLAY_CLOSE=1 retries cancellation of pending tasks after ten seconds. The Transfer queue sets the value to sqlite to target only the pending SQLite graceful close. Normal runs leave the switch unset.
* XSkill used a prompt intervention on a specific personal-schedule edit for trajectory 142. The exact deployment delta is in xskill-142.patch. It is inactive by default. Use git apply --check reproduction/xskill-142.patch in a separate checkout for historical reproduction. The condition also depends on the original progress filename. Do not apply it to unrelated runs.
* The queue defaults to baselines/none/single and b012/stage1 or b012/stage2 under the online/fixed directory. Set AMB_JUDGE_URL and AMB_MEMORY_URL explicitly when services are remote. Private deployment files, raw traces and answers are not versioned here.
* Preserve the checkout line endings of DB and WebShop adapters. E9 proof manifests hash the exact file bytes. The other native adapters use LF.
