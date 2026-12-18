# Engineering journal

A dated record of each work day: what we tried, what happened, what we learned. It is a **lab notebook**, not a to-do list (the plan lives in `PLAN.md`) and not a concept guide (concepts live in `LEARNING_GUIDE.md`).

Format copied from `~/ubfalcons/docs/journal/README.md`.

## Rules
1. **One file per day:** `docs/journal/YYYY-MM-DD_<what-happened>.md` (ISO date first so files sort by date; then a short name saying what the day was about). Topic explainers: `<topic>-explained_<scope>.md`. Several sessions on one day go into the same file as separate sessions.
2. **Write while working**, not from memory at the end of the week.
3. **Never delete or rewrite old entries.** If something was wrong, add a correction with the date: `> Correction 2026-12-07: ...`.
4. **Record failures too.** A failed attempt with its exact error is useful data.
5. **Enough detail to repeat:** exact commands, versions, commit hashes, parameter values, seeds.
6. **Separate facts from guesses:** label a guess as *Hypothesis* and say how it was tested.
7. **Link, do not copy:** link to logs, plots, videos instead of pasting large output.
8. **Who:** name the author of each session (person or agent).
9. **Weekly summary:** every Friday, add 2–3 sentences at the top of that day's file: progress, biggest problem, next priority.

`attempts-index.md` has one row per attempt (debug, smoke test, research, ablation), append-only, pointing to the detail here.

## Entry template
```markdown
# YYYY-MM-DD

## Summary
One to three sentences: the day's outcome.

## Session N – HH:MM–HH:MM – <author>
**Goal:** what this session tried to achieve.

**Context / environment:** machine, OS, versions, commit, settings that matter.

**Hypothesis (optional):** what we expect, and why.

**Done:**
- Step, with the exact command or file changed.
- Result: numbers, pass/fail, exact error text (short).

**Result:** worked / failed / partial. Evidence: links.

**Learned:** what was surprising or new.

**Problems → fixes:** symptom → cause → fix.

**Decisions:** none, or what was decided and why.

**Next:** concrete next steps.

**Open questions:** things to ask or check.
```
