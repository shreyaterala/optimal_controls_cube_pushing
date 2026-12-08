# Simple plan: rerun results for the report

The original horizon-20 report is preserved under `report_results/`. The second batch under `report_results_horizon_2_full/` has completed all **252 attempts**: prediction horizon **N=2 control steps** for MPC and LQR; PID has no prediction horizon and is unchanged. The three-controller steel/base seed-1 smoke test passed. All grouped evaluation plots, combined report figures, material figures, and MPC-only size figures were regenerated and verified. See `report_results_horizon_2_full/REPORT_NOTES.md` for the updated results table; do not combine horizon-20 and horizon-2 results.

## Execution and outputs

- `run_report_batch.py` runs the matrix and checkpoints each trial in `report_results/manifest.json`, with raw NumPy archives and per-trial metrics.
- `report_plots.py` produces the combined report figures and CSV tables.
- Each trajectory/seed/controller directory retains the original evaluator's five plot types and an `eval_metrics.json` summary. These grouped plots are generated after the batch.
- Final report outputs: `report_results/report/report_comparison.png` and `.pdf`, `cube_variant_heatmap.png` and `.pdf`, `example_trajectories.png` and `.pdf`, plus `trials.csv` and `summary.csv`.
- The combined report figures now use all 252 attempts, replacing the partial smoke-test figures. Bezier error means use the 24 executed trials per controller; success counts use all 36 requested attempts per controller and explicitly include the 12 generation failures.
- `report_results/batch.log` records full-batch progress. A checkpoint marked `status: ok` means the trial executed successfully, not necessarily that the cube reached its goal.

## 1. What to run

| Setting | Values |
| --- | --- |
| Requested trajectory labels | `base`, `bezier`, `line` |
| Bezier and line seeds | **1, 2, and 3** for each family |
| Base baseline | **One seed: 1**, evaluated across all 12 variants and all three controllers |
| Physical cube variants | All **12** existing material/size variants, using their actual masses |
| Controllers | **PID, LQR, and MPC**, all with **EKF enabled** |
| Online mass/friction estimation | Enabled; initial guesses **0.05 kg** and **0.2** |
| Sensor noise | Position **3 mm**, force **0.15 N** standard deviation |
| Exploration | Same fixed window for every run: end 0.45, amplitude 0.5, cycles 2 |
| Extra sweeps and videos | Off |

| Trajectory | Seeds | Variants | Controllers | Rollouts |
| --- | --- | --- | --- | --- |
| Base | 1 only | 12 | PID, LQR, MPC | 36 |
| Bezier | 1, 2, 3 | 12 | PID, LQR, MPC | 108 |
| Line | 1, 2, 3 | 12 | PID, LQR, MPC | 108 |

**Total: (1 base case + 3 Bezier seeds + 3 line seeds) x 12 variants x 3 controllers = 252 labelled rollouts.**

One base case means one seeded baseline per variant/controller combination, not a single rollout for the entire benchmark.

Keep the existing seed-0 and seed-12 results unchanged as legacy results. They are not part of this report batch and will not be rerun in it.

Important distinctions:

- The code accepts three trajectory names, but currently converts `base` to `bezier`. The base seed-1 baseline duplicates Bezier seed 1 with identical settings, leaving **216 unique configurations**. Keep the requested labels in the output, but disclose the alias in the report and do not pool the duplicate baseline into the Bezier statistics. If a genuinely different base trajectory is required, define its intended shape before implementation and execution; do not invent one.
- EKF estimates the state used by all three controllers; it is not a controller itself. Use the same online parameter-estimation setup for PID, LQR, and MPC. PID gains remain non-adaptive, but updated mass/friction estimates can still affect its EKF observer.
- The 12 physical variants vary mass, size, and friction together. Describe this as robustness across cube variants, not an isolated mass-only test.

## 2. Run order

1. Check dependencies and Windows MuJoCo operation with a small smoke test.
2. Save fresh results separately from the old results, recording the code revision and complete settings.
3. Rerun the matrix above using the current code, without retuning controllers between trials.
4. Save each trial's metrics and raw trajectory immediately. Use separate trajectory/seed/controller/variant identifiers to prevent overwrites, and verify matched reference paths across controllers.
5. Check every requested trial is accounted for, including failures, then generate the report figures from fresh results only.

## 3. What to measure

- **Mean path error [mm]**: how closely the cube follows the path.
- **Final goal error [mm]**: whether the cube reaches the destination.
- **Success and falls**: proposed success is goal error <= 10 mm with no fall anywhere during the rollout. Record execution failures separately; solver convergence is not task success.
- **Controller computation time [ms]**: median time, using the same machine.
- **Final mass/friction estimation errors**: supporting results, not the main performance score.

Keep seeds 1, 2, and 3 visible for Bezier and line; label base as a single-seed baseline. Three seeds provide descriptive results, not strong statistical significance.

## 4. What goes in the report

1. **One main comparison diagram:** rows for `base`, `bezier`, and `line`; columns for mean path error, final goal error, and success count. Compare PID+EKF, LQR+EKF, and MPC+EKF with consistent colors. Label base as seed 1 only (12 trials per controller), and Bezier/line as seeds 1-3 (36 trials per controller). Use success percentages with counts so unequal sample sizes remain clear. Mark base/Bezier as aliases, not independent evidence.
2. **One cube-variant heatmap:** goal error for each material/size variant, annotated with true mass; average the three seeds separately for Bezier and line, show the single seed for base, and retain individual values in the results table.
3. **One example-path figure:** six panels for standard steel, with Bezier and line as rows and seeds 1, 2, and 3 as columns. Overlay the reference and all three controllers in each available panel. Explicitly show Bezier seed-2 generation failure; do not repeat the base alias or omit failed physical outcomes.
4. **One summary table/CSV:** trajectory label, seed, variant, true mass, controller, path error, goal error, success, fall, computation time, and parameter-estimation errors.

Do not rerun the 100-point initial-guess sweep or add seeds, EKF-off comparisons, or videos for this first report batch. Those are follow-up experiments only if required by the report question.