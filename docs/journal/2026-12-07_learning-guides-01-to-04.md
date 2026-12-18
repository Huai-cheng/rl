# 2026-12-07

## Summary
Learning guides 01–04 in `docs/02_learn/` written or rewritten, with runnable companion scripts.

## Session 1 – Claude (docs session)
**Goal:** explain the robot, the FS-vs-RL mapping, the neural-net/math basics and the RL core before PPO.

**Done:** `01_meet_the_problem.md`, `02_fs_stack_vs_rl.md` (rewrite), `03_math_and_nets.md` (new), `04_rl_core.md` (rewrite), scripts in `docs/02_learn/code/`.

**Result:** scripts run and their outputs are quoted in the guides. Brax networks built on CPU: policy 192,408 parameters, value 227,841.

**Learned:** policy distribution is tanh-normal; Brax zeroes the TD error on time-limit truncation; the policy observation includes noisy base linear velocity.

**Next:** `05_ppo.md`. Fold the speed-experiment findings (see `attempts-index.md` rows up to 28, incl. joint-speed limit) into guides 01 and 07–09.

## Session 2 – Claude (docs session)
Wrote `docs/02_learn/05_ppo.md` and `code/05_ppo_toy.py` (numbers checked against `logs/baseline_s0.log`). Reordered the learning path: 06 reward, 07 curriculum, 08 parallel sim, 09 environment code.

## Session 3 – Claude (docs session)
Wrote `06_reward_design.md` and `07_curriculum_and_randomization.md` using the experiment A/B/C results; updated 01 (command sampling now read; fall-termination wording).

## Session 4 – Claude (docs session)
Wrote `10_ablations_and_statistics.md` (no ablation completed yet; proposed AB-0..AB-5, not agreed) and `11_reading_the_papers.md` (abstracts plus searched passages; pypdf installed to the session scratchpad only).

## Session – evening – Claude Code (Q&A follow-up)
**Goal:** fold the user's questions from a study chat into the learning files without repeating existing content.

**Done:**
- Extended `02_learn/01`–`07`: floating base and velocity terms, observation index map, action formula, estimation vs SLAM, training pieces, δ from zero, PPO worked example, push/payload and one-night plan.
- New `02_learn/12_full_robot_system.md`; added to `00_learning_path.md`.
- Corrected in `01` §4.1: the 0.5 rad bound on target error holds only from the default pose.

**Result:** documentation only; nothing trained or run. Time estimates for untried tasks are guesses and labelled so.

## Session 21:30 – Claude: box video; only the feet collide with the floor
**Done:** new `src/box_video.py` writes `runs/videos/box_6kg_2.5ms.mp4` (baseline and B side by side, 6 kg, 2.5 m/s ramped, 128 robots, seed 0). The orange box is drawn for viewing; in physics it is mass fixed to the trunk, so it cannot slide. `src/eval_fixed.py` now also returns `qpos_all` (metrics unchanged). Command: `MUJOCO_GL=egl python src/box_video.py --kg 6 --speed 2.5`.
**Observed:** B fail rate was 7 % and 5 % in two renders (9 % in `runs/payload/results.json`); same seed, so small run-to-run variation on GPU is the likely cause (*Hypothesis*, not tested). Baseline 84 % in both.
**Found:** in `scene_mjx_feetonly_flat_terrain.xml` only the four foot geoms (FR, FL, RR, RL) can touch the floor. A fallen robot's body passes through the ground, as seen in the video. The box cannot touch anything either.
**Consequence:** fall and collision behaviour is not physically modelled in this task; "recover from a fall" or a loose box needs added collision geometry first.
