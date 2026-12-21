# Agentic Context Engineering (B7)

[Paper](https://arxiv.org/abs/2510.04618) · [Official implementation and Apache 2.0 license](https://github.com/ace-agent/ace/tree/82709de050e1db6e6ef2f07bcb0393560b94992a).

The setup script installs the pinned Python sources and LICENSE.txt under
`amb_ace` in the dedicated environment. It qualifies upstream imports to
isolate generic names such as utils and logger, disables dotenv discovery,
and defers the unused evaluation tokenizer. It turns off provider thinking,
delegates retry policy to AMB and omits exception details from an upstream
print. The Reflector and Curator prompts, role implementations, playbook
sections, counters and ADD merge logic are upstream code. The optional
embedding-based bullet analyzer is disabled.

## Online adaptation

- The benchmark Claude Code agent performs generation. It receives the
  playbook in section order subject to the same token cap as other methods.
  Its response format and tool budget remain unchanged.
- Every event runs Reflector then Curator once. Reflector sees the visible
  interaction, available prediction, scalar feedback and complete bullets
  within the exact prefix injected at generation time.
  Missing predictions and feedback are marked unavailable. No reference
  answers or private judge explanations are passed. The generator does not
  report bullet IDs. Visibility establishes eligibility, not actual use.
- In v3 the Reflector receives the session transcript once, in the interaction
  field, with "Observed conversation session." as the question. Curator keeps
  the original dialogue as its context. QA and execution inputs are unchanged.
- Since v2 the adapter saves the injected character count with the event and the eligible
  IDs in the reflection file. A clipped bullet is excluded. Session events
  have no eligible IDs. Tags outside the eligible set are removed before
  updating counters and passing the reflection to Curator. Curator still
  receives the full playbook, including entries outside the injection budget.
- Use the upstream no-ground-truth prompts, update bullet counts, call
  Curator.propose_operations and apply_curator_operations. A valid empty
  proposal is allowed. A malformed proposal triggers the shared retry policy.
- The AMB stream replaces the upstream windowed training loop. There is no
  second attempt after feedback. The new book becomes visible on the next
  scored target. The token budget is offered to Curator and enforced during
  injection. The stored book may grow beyond it.
- Each event saves its reflection before curation and the updated book
  before the stream commits. The next launch restores the last committed
  book and can reuse pending work. Positions identify events that added
  bullets to the book, not causal attribution of an answer.

## Local vLLM recovery

The initial request uses the original decoding settings. If a reply fails
JSON parsing and either finishes with `length` or contains at least 90%
whitespace over 256 or more characters, subsequent attempts for that
event and role use `repetition_penalty=1.05`. A Reflector response with
missing or non-list `bullet_tags` triggers the same recovery. An explicit
empty list is still valid. This uses the existing stage
retry budget. A fresh process starts with the original settings again.
The prompt, 4096-token limit and output validation stay unchanged.

The event receipt records the configured retry penalty. `ace_fallback_calls`
and `ace_fallback_tokens` count returned penalized completions and their
input plus output tokens within committed events. They are a subset of
memory costs. Earlier events used no fallback. Attempts lost before a
checkpoint and standalone probes are outside these totals.
