# 12. The full robot: where this policy sits in a delivery system

Created 2026-12-07 · Prerequisite: `02_fs_stack_vs_rl.md`
Source: a **proposed design** from general practice and web search summaries (full papers not read, so paper claims are *unverified*). Nothing here is built or tested in this project. Rates and timings are typical or illustrative.

---

## 1. The idea

Your policy takes a velocity command and moves the legs. A delivery robot adds layers **above** it that decide which velocity to ask for.

## 2. Architecture

```text
 FLEET / CLOUD      orders, status, remote operator
                                  |
=================================|================  NAVIGATION LAYER (onboard)
 MISSION            behaviour tree: pick up > go > hand over > return    1-10 Hz
                                  | goal
  lidar + IMU ----> LIDAR-INERTIAL ODOMETRY ---+                         10-100 Hz
  GNSS/RTK, map --> GLOBAL LOCALISATION  <-----+                         1-10 Hz
                                  | pose
  lidar + camera -> OBSTACLE AND TERRAIN MAP, PEOPLE DETECTION
                                  |
                    GLOBAL PLANNER (route)                               1 Hz
                    LOCAL PLANNER (avoid)                                10-20 Hz
                                  | vx, vy, wz
                    COMMAND + SAFETY GATE  <--- remote stop
                                  |
=================================|================  REAL-TIME CONTROL (onboard)
  IMU, encoders,                  |
  foot contact --> ESTIMATOR --> LOCOMOTION POLICY  <- this project      50 Hz
                                  | joint targets
                    JOINT LIMITS --> MOTOR PD --> torque                 kHz
```

Both layers are on the robot (often an embedded computer such as a Jetson). They are split by **deadline**: late navigation means a slow reaction; late control can mean a fall. So control never waits for navigation. While a 150 ms obstacle reaction is computed, the 50 Hz loop runs about 7 times on the old command. If commands stop arriving, the gate sets velocity to zero.

Also needed: health monitoring (battery, temperature, stale sensors), hardware emergency stop, cargo lock, logging.

## 3. Deploying just the policy

ROS 2 is optional: a loop using the maker's SDK can read sensors, run the network and send targets. With ROS 2, one policy node that builds the 48 numbers is enough, with the estimator and safety gate separate (`ros2_control` is the more formal option).

| Check | Why |
|---|---|
| same joint order, units, signs | a swapped leg means an instant fall |
| export normalisation with the network | otherwise outputs are wrong |
| real motor gains vs simulated Kp, Kd | different response |
| stale-data timeout | safe stop |

## 4. What changes by situation

Most nodes run all the time; what changes is which data is trusted and which behaviour is active.

| Situation | Change |
|---|---|
| open street | GNSS corrects drift |
| urban canyon, indoors | distrust GNSS; lidar odometry and map matching |
| new area / known route | SLAM to build the map / localise on the saved map |
| crowd | lower speed, wider clearance |
| kerbs, stairs | terrain input or a rough-terrain policy |
| payload | train with mass randomisation (file 07) |
| lost or sensor failure | stop and call the operator |

## 5. A made-up delivery: "order 12 to the blue door, Building B"

| Step | Common choice | Alternative | Vision-language model? |
|---|---|---|---|
| read order | server lookup | operator clicks map | optional, free text |
| manage mission | behaviour tree | state machine, LLM planner | not for safety |
| localise | lidar-inertial + GNSS + map | visual SLAM | no |
| see surroundings | costmap + detector | learned occupancy | useful: "closed gate" |
| plan, avoid | A*-type route, MPPI local | DWA, MPC, RL navigation | research VLAs replace this |
| safety gate | fixed rules | | never |
| estimate, walk | EKF, RL policy | learned estimator; MPC + whole-body control | no |
| find the door | detector | visual marker | **best fit** |

Story: set the goal; plan 300 m; a bicycle blocks the way, so the local planner sends `vx = 0.3, wz = 0.4`; GNSS degrades between buildings, so lidar takes over; a gate is closed, so replan or ask for help; find the door by vision; unlock the box.

## 6. Modern terms

| Term | Input to output |
|---|---|
| costmap | sensor data to a grid of safe and costly cells |
| MPPI | sampling-based MPC: costmap and path to velocity |
| VLM | image + text to text |
| VLN | camera + instruction to movement |
| VLA | camera + instruction to actions, e.g. NaVILA (mid-level commands to a locomotion policy) |
| navigation foundation model (ViNT, NoMaD) | camera + goal image to waypoints |
| world model | state + action to predicted future |

Recommendation: modular stack for moving, a vision-language model only where meaning matters. End-to-end models are harder to test and to make safe.

## 7. Can it be trained in simulation?

Only the learned parts are trained: the locomotion policy (RL), optionally the estimator and detectors (supervised). Localisation, planners and the safety gate are tested, not trained. Do not train the whole stack end to end.

Realistic order: (1) flat-ground policy, (2) ROS 2 policy node and safety gate in sim, (3) Nav2 go-to-point in Gazebo, (4) rough terrain or learned estimator. Photorealistic outdoor sensing is heavy for 8 GB.

## 8. References (from search results, *unverified*)

- NaVILA: https://arxiv.org/pdf/2412.04453
- FAST-LIO2: https://arxiv.org/pdf/2107.06829
- Long-distance navigation, Go2-W: https://arxiv.org/pdf/2606.21387
- Quadruped localisation, mapping, navigation: https://arxiv.org/pdf/2505.02272

## 9. Self-check
1. What is the only thing navigation passes to the policy?
2. Why does control not wait for SLAM?
3. Localisation or SLAM for a known delivery route?

<details><summary>Answers</summary>

1. The command (vx, vy, wz), through the safety gate.
2. Its deadline is 20 ms, and SLAM timing varies.
3. Localisation on the saved map.
</details>
