# Reading the report results

## Completed batch

All **252 requested attempts** are recorded: **216 executed rollouts** and **36 trajectory-generation errors**, all from Bezier seed 2. Raw-data checks verified finite values and recomputed path/goal metrics, fall detection, and task-success labels for all 216 rollouts. No matched-controller reference-path or initial-position mismatches were found. Existing legacy result directories were unchanged.

| Trajectory | Controller | Executed / requested | Task successes / requested | Mean path error [mm] | Mean goal error [mm] | Falls |
| --- | --- | --- | --- | --- | --- | --- |
| Base (seed 1) | PID | 12 / 12 | 0 / 12 | 29.72 | 71.81 | 5 |
| Base (seed 1) | LQR | 12 / 12 | 3 / 12 | 19.35 | 51.63 | 3 |
| Base (seed 1) | MPC | 12 / 12 | 5 / 12 | 6.62 | 18.40 | 0 |
| Bezier (seeds 1-3) | PID | 24 / 36 | 4 / 36 | 24.21 | 59.74 | 6 |
| Bezier (seeds 1-3) | LQR | 24 / 36 | 7 / 36 | 13.31 | 49.78 | 4 |
| Bezier (seeds 1-3) | MPC | 24 / 36 | 9 / 36 | 5.63 | 25.57 | 0 |
| Line (seeds 1-3) | PID | 36 / 36 | 16 / 36 | 8.50 | 19.76 | 1 |
| Line (seeds 1-3) | LQR | 36 / 36 | 21 / 36 | 4.73 | 16.50 | 1 |
| Line (seeds 1-3) | MPC | 36 / 36 | 12 / 36 | 5.19 | 28.89 | 1 |

Error means and fall counts use executed rollouts; success denominators include generation errors. All three controllers use EKF. Base duplicates the Bezier seed-1 subset and must not be pooled with it.

## Experiment setup

The requested matrix contains 252 labelled trial attempts: base seed 1 (36), Bezier seeds 1-3 (108), and line seeds 1-3 (108). Every condition includes all 12 physical cube variants and PID, LQR, and MPC with EKF enabled. Online mass/friction estimation starts at 0.05 kg and 0.2 for every controller. PID gains remain fixed, while its observer can receive updated physical-parameter estimates.

Position and force measurement noise standard deviations are 3 mm and 0.15 N. Fixed-window exploration uses end 0.45, amplitude 0.5, and two cycles. Controller tuning was not changed during the experiment. Source hashes, dependency versions, platform, and settings are recorded in the manifest.

## Important limitations

- **Base is an alias for Bezier.** All 36 base seed-1 trials were verified to have exactly matching reference paths and simulated cube-position histories to their Bezier seed-1 counterparts. They are shown as a baseline, not additional independent trials.
- **Bezier seed 2 could not generate a reachable trajectory.** All 36 attempts (12 variants x 3 controllers) report `No reachable trajectory from any face of the cube.` This happens before the pushing controller is evaluated. It is a trajectory-generation failure, not evidence that a specific controller cannot track a feasible path. Seed 2 was not silently replaced or retuned.
- Physical variants change size and friction as well as mass. Results demonstrate physical-variant robustness, not an isolated causal effect of mass.
- Three requested seeds are a small descriptive benchmark. In particular, Bezier has only two seeds with generated rollouts; do not claim a three-successful-seed tracking study or statistical significance.

## Seed-2 failure diagnosis

Runtime tracing reproduced Bezier seed-2 rejection without running the pushing controllers or changing generator settings. The generator tries 25 candidates from each of four cube-face normals (100 candidates per variant).

- Across all 12 variants, **75 candidates failed the minimum turning-radius test** (required radius 0.05 m).
- For small and standard cubes, the other **25 candidates failed the approach configuration-space check**. For large cubes, **22 failed that check and 3 failed the obstacle-clearance test**.
- Further tracing on standard wood, steel, rubber, and ice identified the same approach collision in every configuration-space rejection: the robot's **shoulder geometry intersects `camera_box2` on `camera_mount`**, with computed penetration **3.571-4.516 mm**, exceeding the **1 mm** allowed penetration. Inverse-kinematics position/orientation accuracy was within tolerance in the inspected approach cases; the rejection was collision-related, not merely failure to solve IK.

The seed fixes scene randomization and candidate generation. Materials have the same seed-2 XY starting position (approximately x=0.1550 m, y=-0.0556 m), so these geometric restrictions repeat despite different physical masses. Controller selection occurs after trajectory generation, explaining why PID/LQR/MPC all report the same error. Line seed 2 succeeds because it generates different, straight candidate paths and can accept a different face/approach.

This establishes why the **current search** rejects seed 2; it does not prove that no physically feasible Bezier path exists. A future fix should investigate collision geometry and alternative approach/IK configurations, preserving genuine collision constraints. Do not silently disable collision checks or relabel the old failures as successful runs. Existing benchmark data and source settings remain unchanged by this diagnosis.

## What the figures mean

- `report/trajectories_wood.png`, `trajectories_steel.png`, `trajectories_rubber.png`, and `trajectories_ice.png` (also PDF) each show the standard **3-cm** cube for one material, with Bezier and line side by side. All available seeds are overlaid: PID in blue shades, LQR in orange, MPC in green; light to dark means seeds 1 to 3. Dashed grey/black curves identify the seeded references. Standard steel seed 3 is present for all three controllers in both families; its six raw archives were verified. Bezier seed 2 has no generated path and is explicitly annotated, not fabricated. These four material figures do not include the small/large variants; those remain in the full results and per-group plots.
- `report/report_comparison.png` and its PDF compare mean geometric path error, final goal error, and task success for the three controllers. Path/goal error means exclude execution/generation errors; annotations disclose valid counts. Success denominators include every recorded requested attempt, including generation errors. Thus these success percentages measure end-to-end outcomes of the requested matrix, not controller-only success conditional on trajectory feasibility.
- `report/cube_variant_heatmap.png` and its PDF show mean goal error per variant/controller, separately for each trajectory label. Means use available successful executions, including executions where the physical task failed. Each cell discloses valid/error/coverage counts.
- `report/example_trajectories.png` and its PDF show standard-steel desired and actual XY paths in six panels: Bezier and line as rows, and seeds 1, 2, and 3 as columns. Each available panel overlays PID, LQR, and MPC with the reference path. Bezier seed 2 explicitly shows the path-generation failure. Base is not repeated because it duplicates Bezier seed 1. Failed physical outcomes are not omitted.
- `report/trials.csv` preserves all trial records, including errors and individual seed results. `report/summary.csv` contains grouped statistics and denominators.
- Each trajectory/seed/controller directory contains raw rollout archives and the original evaluator's plot types. Failed trajectory generation has no raw rollout to plot.

## Definitions

- `status: ok`: the rollout executed and produced finite numeric data. It does **not** mean task success.
- Task success: final Euclidean goal error <= 10 mm and no recorded cube-centre height below -0.01 m during the rollout.
- Mean path error: distance to the closest segment of the reference polyline, not time-synchronized tracking error. A stationary cube can have low path error; always inspect goal error as well.
- Controller time: time reported by the controller, not total perception/control-loop latency. Hardware load may influence timing.
- Orientation plots are diagnostic yaw deviation relative to the path tangent, not tracking of a separately commanded orientation.

## Suggested figure caption

Comparison of PID, LTV-LQR, and NMPC with a shared EKF observer and online mass/friction estimation across 12 material/size cube variants. Base uses seed 1; Bezier and line request seeds 1, 2, and 3. Left and middle panels show mean geometric path error and final goal error over executed rollouts; right panels show end-to-end task success (goal error at most 10 mm and no detected fall), including generation failures in the denominator. Bezier seed 2 failed reference-path generation for all 36 requested variant/controller combinations and is excluded from error means, not silently replaced. Base duplicates the Bezier seed-1 configuration and is displayed only as a labelled baseline. Results are descriptive; physical variants differ in size and friction as well as mass.

Existing seed-0 and seed-12 result directories are legacy outputs and were not overwritten or pooled into the new statistics. Only use final figures after the manifest contains all 252 attempts and report generation has completed.