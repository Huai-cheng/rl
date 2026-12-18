# 2026-12-08

## Summary
Tested the baseline and B under disturbances and taller terrain (no training), and wrote the full progress report `docs/05_progress/2026-12-08_experiments-and-proposals.md`. The main weaknesses found are action delay and 10 cm bumps.

## Session ~01:20–01:31 – Claude
**Goal:** evidence for the sim-to-real and rough-terrain questions.

**Done:** `python -u src/check_robustness.py --speed` (-> `runs/robustness/results.json`, log `logs/check_robustness.log`); `python -u src/check_terrain.py` (-> `runs/terrain/results.json`). Baseline and B, 128 robots, 10 s, ramped command, seed 0.

**Result (failure rate, baseline / B):**
- 20 ms action delay at 2.0 m/s: 26 % / 17 %. 40 ms: 100 % / 96 %.
- Friction 0.4, noise x2, Kp -20 %, pushes 0.5 m/s: 0 %. Friction 0.2: up to 4 %. Pushes 1.0 m/s: 1-6 %.
- Bumps 5 cm: 1 % / 0 %. 10 cm: 87 % / 77 % (second run: 84-87 % flipped, median distance under 2 m). 15 cm: 98 % / 100 %.
- Physics only, 1024 envs: 187k steps/s flat, 135k rough.

**Found by reading the code:** the observation's "last action" is one step stale; foot-clearance and foot-height rewards use world height; the rough map is 20 x 20 m with the out-of-bounds reset commented out; real push speed change is velocity_kick / pi; PPO default for this task is 8192 envs (we used 1024).

**Not done:** no training; the AB-0 control run still waits for agreement.

## Session – 02:48 – hu s + Claude: obstacle course demo
**Author's requirements:** demo must run in a straight line, show visible terrain and look impressive.
**Done:** `src/demo_course.py` (plain CPU MuJoCo, contact solver 20 iterations, 48-number observation rebuilt by hand, so also a sim-to-sim check). 24 m course: bumps 4/6/8/10 cm made from the stock rough map, loose box on a tray, 1.5 kg balls thrown at x = 2, 10.5, 24.5 m, steering loop for the straight line (uses true position). Video `runs/videos/obstacle_course.mp4`.
**Problem -> fix:** `MjSpec.from_string` could not open an included XML from the assets dict -> edit the robot XML text and use `MjModel.from_xml_string`.
**Sim-to-sim check (flat, 1.0 m/s command):** baseline 0.95 m/s, B 0.94 m/s, sideways offset within 5 cm, no falls.
**Course, 20 tries each, finished (baseline / B):** no box, no balls 13 / 11; loose 3 kg box, no balls 1 / 1; box and balls 1 / 0 (median distance 18.7 / 15.4 m).
**Observed:** B is not better than the baseline here. Its earlier load advantage was measured on flat ground with a fixed mass at 2-2.5 m/s and does not carry over.
**Live window:** opens; the author's arrow keys registered (closed by a 60 s test timeout).

## Session – 03:11 – hu s + Claude: unattended training queue started
**Author:** run everything one after another without help or internet, regardless of results.
**Done:** `src/course_env.py` (delay, load, terrain, joint-speed penalty), `src/evaluate.py` (scorecard), `src/run_all.py` (15 runs, status every 5 min, one retry, resumes), `./run_overnight.sh [status|stop]`. Pre-check with every feature on: passed (reward 1.69 -> 3.39 in 1.6M steps). Queue started 03:10.
**Checked:** control and delay-only paths in a dry run; terrain+all in the pre-check. The full dry run was stopped early, so the final video step and the retry logic have not been run.
**Changed on Windows:** on AC power, sleep and hibernate = never, lid close = do nothing (previous values not captured).
**Results:** pending, see `runs/auto/status.md`.

## Session – 12:01 – Claude: unattended queue results
Queue ran 03:10-08:36, all 15 trainings succeeded. Full table: `runs/auto/status.md`.
- **Course with loose box and balls, fresh attempts:** baseline 3/40, course10 27/40. On the video's own seeds course10 got 14/20. The 19/20 it was picked on overstates it.
- **Seed 1 chain:** course10_s1 8/20, so course success is not yet reproducible. The flat/terrain scorecard is: both seeds 0 % failures on 10 cm bumps and 20 ms delay.
- **AB-0 answered:** control (100M more, stock) fails 1 % at 6 kg, the same as B. B's load advantage came from extra training, not the wider speed range.
- **Delay training:** 20 ms delay failures 23 % -> 0 %. 
- **Cost:** joint speed over the limit at 2 m/s rose from 0 % to 6 % (course10), above the 2 % criterion.
- **Caveat:** course10 has 606M total steps against the baseline's 206M.
- **Video fix:** the shown "typical" run was one knocked over by the ball just after 24 m; run selection now ranks successes above such runs. Re-rendering to `runs/auto/final_course_v2.mp4`.
