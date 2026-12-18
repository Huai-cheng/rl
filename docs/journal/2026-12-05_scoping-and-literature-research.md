# 2026-12-05

## Summary
Chose the project direction (RL for legged locomotion, fast-running Unitree Go1 in simulation). A literature sweep produced 7 field notes and 162 downloaded PDFs; three of the seven sub-searches did not finish.

## Session 1 – hu s + Claude
**Goal:** decide what an RL robot project should be, given the author's CV (FS-AI autonomy stack, AI-agent and recommender-transformer internships) and hardware.

**Context / environment:** WSL2 Ubuntu, RTX 4060 Laptop 8 GB, 8 CPU threads; cloud budget about 100 AED; target: industry and research-lab roles.

**Done:**
- Listed decisions for an RL project (task, robot, simulator, reward design, algorithm, infrastructure).
- Ran 7 parallel research agents, one per field: RL locomotion, manipulation/imitation, VLA, VLM/LLM, world models, navigation/driving, data/simulation/evaluation. One extra agent wrote `research/00_fields_explained.md`.
- Result: notes in `research/notes/01..07_*.md`, **162 PDFs** under `research/papers/`.
- Ranked the fields, then ranked RL projects, then locomotion-only projects.
- Chose **project 1: fast, agile quadruped running (Go1)**; the F1 car projects were ruled out for this project.

**Result:** partial. Evidence: `research/notes/`, `research/papers/`.
- The VLA, world-model and navigation sub-searches (3 of 7) were lost when the earlier process exited; their notes may be incomplete.
- `00_fields_explained.md` was written without web search, so its 2025–2026 claims are unverified. It also assumes a 24 GB GPU; the real GPU has 8 GB.

**Learned:** running 7 agents in parallel was too expensive for the author's budget.

**Decisions:**
- At most **one agent at a time** from now on.
- Simulator: **MuJoCo / MJX** rather than Isaac Lab (Isaac Sim is not officially supported on WSL2, needs more VRAM, and is a 10–20 GB download over a slow connection).

**Next:** set up the environment (PLAN.md Phase 0).

**Open questions:** whether to verify the unchecked claims in `00_fields_explained.md`.
