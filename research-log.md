# Research log

Source of the design: HANDOFF-rsi-hackathon.md (planning session, 8 Dec 2026).

## 2026-12-08 (Tue) Phase 0 start
- 19:42 local. Workspace repo initialised at RSI/ (the two clones are ignored). Python 3.12.14 installed through uv.
- Project 1 baseline, before any change: `npx vitest run experiment/__tests__` 36 passed / 5 files, exit 0.
  `OPENROUTER_API_KEY= npx tsx experiment/run.ts` printed `OPENROUTER_API_KEY is missing`, exit 1, no `experiment/runs/` created.
- Autoresearch continuity loop NOT set up: the user's kickoff says to stop and report at the end of Phase 0. Its never-ask rule is not adopted (handoff section 0.3).
