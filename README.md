# optimal_controls_cube_pushing

Optimal and adaptive control for a planar cube-pushing task using the SO-101 arm in MuJoCo, comparing **CasADi NMPC**, **CasADi LTV-LQR**, and **non-adaptive PID** under realistic sensor noise and unknown object mass/friction.

## Setup

Install dependencies in a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The shared environment lives in `tabletop_env/`, bundling `env.py`, the MuJoCo scenes (`so101_push.xml`, `so101_tabletop.xml`), and the `robotstudio_so101` arm model.
- **`CUBE_VARIANTS`** (`tabletop_env/env.py`) defines **12 cube variants** across four materials (`wood`, `steel`, `rubber`, `ice`) and three sizes (`_small` 2 cm, default 3 cm, `_large` 4 cm), all smaller than the SO-101 fixed-jaw inner length (`4.84 cm`).
- **Table-edge corridor scene (`so101_push.xml`)** places a reachable `+x` cliff edge at `x = 0.32 m` with two cylindrical corridor obstacles (`obstacle_left`, `obstacle_right` at `x = 0.245 m, y = ±0.068 m`, 10 cm clear gap). All three high-level controllers are **blind** to the cliff edge and obstacles.

## Closed-Loop System Architecture

```mermaid
flowchart LR
    TG["TrajectoryGenerator\n(4th-order Bézier + IK check\n+ exploration modulation)"]
    HL["High-Level Controller\n--controller mpc | lqr | pid"]
    LL["ResolvedRateController\n(5x5 damped LSQ Jacobian\nforce + pad-normal IK)"]
    SIM["MuJoCo Simulation\n(SO-101 + Cube + Corridor\n+ Table Edge)"]
    SENS["Noisy Sensors\nArUco pos: 3 mm std\nSTS3215 force: 0.15 N std"]
    EKF["CubeEKF Observer\n(implicit-Euler EKF\nfor p_c, v_c)"]
    EST["ParameterEstimator\n(60-step sliding-window\nmomentum-balance LSQ)"]

    TG -->|"p_ref, v_ref, theta_ref"| HL
    HL -->|"F_des, v_pred, omega"| LL
    LL -->|"q_cmd (5 arm joints)"| SIM
    SIM -->|"true p_c, ContactSensor F"| SENS
    SENS -->|"z_pos, F_meas"| EKF
    EKF -->|"obs p_c, v_c"| HL
    EKF -->|"obs p_c, v_c"| LL
    EKF -->|"obs p_c, v_c"| EST
    SENS -->|"F_meas"| EST
    EST -->|"updated m_hat, mu_hat"| HL
    EST -->|"updated m_hat, mu_hat"| EKF
```

### Pipeline Stages (`main.py`, 30 Hz)
1. **Trajectory Generation (`high_level/trajectory_library.py`)**: Samples a reachable 4th-order (quartic) Bézier path starting square to a cube face and ending 2 cm before the table edge (`x = 0.30 m`) through the corridor. Includes a tunable exploration phase (`--explore-end 0.45`) or online convergence-gated speed modulation (`stop_on_converge=True`).
2. **Pre-Push Approach (`approach_cube`)**: Drives the open fixed-jaw pad behind the cube along the initial push line until `ContactSensor` detects contact.
3. **High-Level Controller (`--controller {mpc,lqr,pid}`)**:
   - **`mpc` (`BASE_policy`, `high_level/mpc_base.py`)**: 5-state CasADi/IPOPT multiple-shooting NMPC with implicit-Euler smoothed Coulomb friction over $N = 20$ steps ($\Delta t = 1/15\text{ s}$). Enforces unilateral force, speed, turn-rate, and $\pm 40^\circ$ pusher-cone constraints.
   - **`lqr` (`LQR_policy`, `high_level/lqr_base.py`)**: 5-state CasADi finite-horizon LTV-LQR using symbolic AD (`ca.jacobian` + implicit function theorem) to linearize the implicit-Euler dynamics along the 20-step reference window, compiled backward Riccati recursion (`ca.Function`), and post-hoc constraint clamping.
   - **`pid` (`PID_policy`, `high_level/pid_base.py`)**: Classical non-adaptive 2D PID force controller ($K_p e_p + K_i \int e_p\,dt + K_d e_v$) with anti-windup, unilateral force projection, and proportional heading steering within the pusher cone.
4. **Low-Level Resolved-Rate Control (`force_controller.py`)**: Converts `(F_des, v_pred, contact_point, F_meas)` into 5-DOF joint-position targets via a 5×5 damped least-squares Jacobian solve with pad-normal alignment.
5. **State & Parameter Estimation (`high_level/ekf.py`, `high_level/estimator.py`)**:
   - `CubeEKF` fuses noisy 2D ArUco position measurements ($\sigma_p = 3\text{ mm}$) and noisy STS3215 torque-derived contact forces ($\sigma_F = 0.15\text{ N}$) into clean $(p_c, v_c)$ for all three controllers.
   - `ParameterEstimator` refits $(\hat{m}, \hat{\mu})$ online from 6-step momentum balances and updates both the active controller and `CubeEKF`.

## Usage

Run a single rollout (omit `--cube` to randomly pick a variant):

```bash
# CasADi NMPC with online estimation + EKF + realistic sensor noise
MUJOCO_GL=egl python3 main.py --controller mpc --cube steel --seed 0 --estimate --mass 0.05 --friction 0.2

# CasADi LTV-LQR
MUJOCO_GL=egl python3 main.py --controller lqr --cube steel --seed 0 --estimate --mass 0.05 --friction 0.2

# Non-adaptive PID baseline
MUJOCO_GL=egl python3 main.py --controller pid --cube steel --seed 0
```

Run the full evaluation suite across all 12 cube variants and a 10×10 initial `(mass, friction)` parameter sweep:

```bash
python3 evaluate_variants.py --controller mpc --out eval_results_mpc
python3 evaluate_variants.py --controller lqr --out eval_results_lqr
python3 evaluate_variants.py --controller pid --no-estimate --no-sweep --out eval_results_pid
```

Outputs saved to `--out`: `eval_metrics.json`, rollout videos (`videos/*.mp4`), and plots (`path_deviation.png`, `parameter_deviation.png`, `mass_friction_over_time.png`, `mass_and_friction_estimates_over_time.png`, `trajectory_top_view.png`, `param_sweep_<variant>.png`).

## Main Report Results (`report_results/`, Horizon $N=2$)

The full **252-attempt benchmark matrix** (`run_report_batch.py`) is stored in `report_results/` (earlier runs and exploratory sweeps are archived under `archived_results/`). Both NMPC and LTV-LQR used a prediction horizon of $N = 2$ steps, while PID is non-predictive. All trials used `CubeEKF`, online mass/friction estimation initialized at `(0.05 kg, 0.2)`, fixed `5%–45%` exploration modulation (`stop_on_converge=False`), and realistic sensor noise (`pos_noise=3 mm`, `force_noise=0.15 N`).

Of the 252 requested attempts, **216 rollouts executed** and **36 failed trajectory generation** (all from Bézier seed 2 due to curvature/corridor reachability checks before controller execution). Task success requires final goal error $\le 10\text{ mm}$ with no fall (`cube z >= -0.01 m`).

| Trajectory | Controller | Executed / Requested | Successes / Executed | Mean Path Err [mm] | Mean Goal Err [mm] | Falls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Base** (seed 1) | PID | 12 / 12 | 0 / 12 | 29.72 | 71.81 | 5 |
| | LTV-LQR | 12 / 12 | 2 / 12 | **10.34** | **19.22** | **0** |
| | NMPC | 12 / 12 | 2 / 12 | 16.11 | 49.94 | 3 |
| **Bézier** (seeds 1–3) | PID | 24 / 36 | 4 / 24 | 24.21 | 59.74 | 6 |
| | LTV-LQR | 24 / 36 | 3 / 24 | **8.83** | **30.49** | **0** |
| | NMPC | 24 / 36 | **5 / 24** | 10.72 | 36.94 | 3 |
| **Line** (seeds 1–3) | PID | 36 / 36 | 16 / 36 | 8.50 | 19.76 | 1 |
| | LTV-LQR | 36 / 36 | 17 / 36 | 5.85 | 18.23 | 1 |
| | NMPC | 36 / 36 | **18 / 36** | **4.73** | **15.66** | 1 |

**Key Takeaways:**
- Both **NMPC** and **LTV-LQR** outperformed fixed-gain **PID** across every trajectory family in mean path error and goal error.
- On **straight-line** trajectories, **NMPC** achieved the lowest path error (`4.73 mm`), lowest goal error (`15.66 mm`), and highest success count (`18/36`).
- On **curved Bézier** and **Base** trajectories at horizon $N = 2$, **LTV-LQR** achieved the lowest average path/goal errors (`8.83 mm` / `30.49 mm`) with **0 falls**, while **NMPC** achieved the highest Bézier success count (`5/24`).
- Full figures, CSV tables (`report/trials.csv`, `report/summary.csv`), and notes live in [`report_results/REPORT_NOTES.md`](report_results/REPORT_NOTES.md). Earlier horizon-20 and single-seed evaluation batches are preserved in `archived_results/`.
