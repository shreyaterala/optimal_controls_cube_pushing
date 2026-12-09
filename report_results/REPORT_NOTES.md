# Horizon-2 report results

## Completed rerun

The full 252-attempt matrix was rerun with the MPC/LQR prediction horizon set to **N=2 control steps**. PID is a non-predictive controller and has no horizon; it ran with the same gains and estimation/noise settings as before. The earlier horizon-20 results remain preserved under `archived_results/report_results_horizon_20/`; do not combine the two batches.

All 252 attempts are recorded: **216 executed rollouts** and **36 trajectory-generation errors**, all from Bezier seed 2. Every successful rollout's saved horizon metadata was verified: LQR/MPC used N=2 and PID was marked not applicable. The raw rollouts were finite, and the evaluation outputs were regenerated from this batch.

| Trajectory | Controller | Executed / requested | Successes / requested | Mean path error [mm] | Mean goal error [mm] | Falls |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Base (seed 1) | PID | 12 / 12 | 0 / 12 | 29.72 | 71.81 | 5 |
| Base (seed 1) | LQR | 12 / 12 | 2 / 12 | 10.34 | 19.22 | 0 |
| Base (seed 1) | MPC | 12 / 12 | 2 / 12 | 16.11 | 49.94 | 3 |
| Bezier (seeds 1-3) | PID | 24 / 36 | 4 / 36 | 24.21 | 59.74 | 6 |
| Bezier (seeds 1-3) | LQR | 24 / 36 | 3 / 36 | 8.83 | 30.49 | 0 |
| Bezier (seeds 1-3) | MPC | 24 / 36 | 5 / 36 | 10.72 | 36.94 | 3 |
| Line (seeds 1-3) | PID | 36 / 36 | 16 / 36 | 8.50 | 19.76 | 1 |
| Line (seeds 1-3) | LQR | 36 / 36 | 17 / 36 | 5.85 | 18.23 | 1 |
| Line (seeds 1-3) | MPC | 36 / 36 | 18 / 36 | 4.73 | 15.66 | 1 |

Path/goal error means and falls use executed rollouts only. Success denominators include trajectory-generation failures. `base` duplicates Bezier seed 1 and is a labelled baseline, not independent data. The 12 physical variants differ in material, friction, size, and mass, so these results are not a mass-only comparison.

## Failure interpretation

All 36 Bezier seed-2 attempts failed before controller execution with `No reachable trajectory from any face of the cube.` Do not interpret these as controller failures or replace the seed silently. The investigation in the prior report notes identified curvature and robot approach collision checks as causes; changing the prediction horizon does not change those trajectory feasibility checks.

## Output files

- `report/report_comparison.png` and PDF: controller comparison; horizon 2 is noted in the figure.
- `report/cube_variant_heatmap.png` and PDF.
- `report/example_trajectories.png` and PDF: the original six-panel seed-by-seed view.
- `report/example_trajectories_bezier.png` and PDF; `report/example_trajectories_line.png` and PDF: one XY axes per trajectory family, overlaying standard-steel seeds 1-3 and all available PID/LQR/MPC rollouts. Controller hue and seed shade distinguish paths; Bezier seed-2 generation failure is annotated.
- `report/example_trajectories_line_bezier.png` and PDF: Bezier and line panels side by side, with the same standard-steel seed and controller overlays.
- `report/trajectories_size_small.png`, `trajectories_size_standard.png`, `trajectories_size_large.png` and matching PDFs.
- MPC-only size figures: the same three stems ending `_mpc`, in PNG and PDF.
- `report/trials.csv`: all 252 attempts. `report/summary.csv`: nine grouped summaries.
- Each trajectory/seed/controller directory has its per-variant raw `.npz` rollouts, metrics, and five original evaluator plot types. Failed trajectory generation has no raw rollout.

Task success is final goal error <= 10 mm and no cube-centre height below -0.01 m during the rollout. Three seeds provide descriptive results, not strong significance claims. PID has no prediction horizon; its results are shown as a baseline alongside the horizon-2 predictive controllers.
