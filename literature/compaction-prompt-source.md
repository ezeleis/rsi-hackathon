# Context-compaction prompt: source and provenance

Retrieved 2026-12-08 with `curl` from raw.githubusercontent.com (no reconstruction, no paraphrase; text between the
`BEGIN`/`END` markers is the file content byte-for-byte, apart from the final trailing newline of each file).

| Field | Value |
|---|---|
| Harness | OpenAI Codex CLI (open-source coding agent) |
| Repo | https://github.com/openai/codex |
| Licence | Apache-2.0 (GitHub licence API reports `spdx_id: Apache-2.0`; `LICENSE` at the pinned commit begins "Apache License, Version 2.0, January 2004") |
| Commit pinned | `ba2b67f9cda954bcdda43c2a65ac58e807b996bd` (2026-06-01, "[codex] Consolidate shared prompts in codex-prompts (#25151)"), the latest commit touching the file per the GitHub commits API |
| File 1 (the compaction prompt) | `codex-rs/prompts/templates/compact/prompt.md` |
| File 2 (prefix put before the summary when the next context starts) | `codex-rs/prompts/templates/compact/summary_prefix.md` |
| Previous path (before that commit) | `codex-rs/core/templates/compact/prompt.md`, `codex-rs/core/templates/compact/summary_prefix.md` |
| Where it is used | `codex-rs/prompts/src/compact.rs`: `pub const SUMMARIZATION_PROMPT: &str = include_str!("../templates/compact/prompt.md");` and `pub const SUMMARY_PREFIX: &str = include_str!("../templates/compact/summary_prefix.md");` |
| Raw URL 1 | https://raw.githubusercontent.com/openai/codex/ba2b67f9cda954bcdda43c2a65ac58e807b996bd/codex-rs/prompts/templates/compact/prompt.md |
| Raw URL 2 | https://raw.githubusercontent.com/openai/codex/ba2b67f9cda954bcdda43c2a65ac58e807b996bd/codex-rs/prompts/templates/compact/summary_prefix.md |
| SHA-256 of file 1 as downloaded | `ab0c334d4faca17e3afbb9b16967c1b2fdcc7242a9a0880af57949fa236d6d07` (426 bytes) |
| SHA-256 of file 2 as downloaded | `e9b088e794a6bb9082ac053fcc760bd818d7e720ee4bcdc72c6e480de7b7cb0e` (399 bytes) |
| Same on `main`? | Yes on 2026-12-08: `main` copy of file 1 has the same SHA-256 (main head then: `c41d3113a9bbcd0a38b428693546659c8abb3aee`). File 2 on `main` was not re-checked. |

Not checked: whether Codex applies any further wrapping around these strings at run time beyond the two `include_str!`
constants above (the calling code in `codex-rs/core/src/compact.rs` was not read).

Apache-2.0 requires keeping the licence/attribution when redistributing; cite the repo and commit if the prompt is reused in a write-up.

## File 1: `prompt.md` (verbatim)

<!-- BEGIN prompt.md -->
<<<PROMPT
You are performing a CONTEXT CHECKPOINT COMPACTION. Create a handoff summary for another LLM that will resume the task.

Include:
- Current progress and key decisions made
- Important context, constraints, or user preferences
- What remains to be done (clear next steps)
- Any critical data, examples, or references needed to continue

Be concise, structured, and focused on helping the next LLM seamlessly continue the work.
PROMPT>>>
<!-- END prompt.md -->

## File 2: `summary_prefix.md` (verbatim)

<!-- BEGIN summary_prefix.md -->
```text
Another language model started to solve this problem and produced a summary of its thinking process. You also have access to the state of the tools that were used by that language model. Use this to build on the work that has already been done and avoid duplicating work. Here is the summary produced by the other language model, use the information in this summary to assist with your own analysis:
```
<!-- END summary_prefix.md -->
