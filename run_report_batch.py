"""Run the report matrix, checkpoint every trial, and produce report figures.

Default: base seed 1; Bezier/line seeds 1,2,3; all 12 variants; PID/LQR/MPC.
An existing output directory resumes only when the recorded source/settings match.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone

os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from evaluate_variants import (
    _run_single_trial,
    compute_orientation_deviation_deg,
    save_combined_deviation_plot,
    save_mass_and_friction_over_time_plot,
    save_mu_m_plot,
    save_param_bar_plot,
    save_top_view_trajectory_plot,
)
from report_plots import generate_report
from tabletop_env.env import CUBE_VARIANTS

HERE = Path(__file__).resolve().parent
SETTINGS = dict(estimate=True, init_mass=0.05, init_friction=0.2,
                record=False, video_path=None, explore_end=0.45,
                explore_amp=0.5, explore_cycles=2.0, stop_on_converge=False,
                pos_noise=0.003, force_noise=0.15, use_ekf=True,
                horizon_steps=2)


def write_json(path, value):
    """Atomic checkpoint so an interruption cannot truncate completed results."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def git_output(*args):
    result = subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True)
    return result.stdout.strip()


def provenance():
    paths = sorted(p for p in HERE.rglob("*") if p.is_file()
                   and (p.suffix in (".py", ".xml") or p.name == "requirements.txt")
                   and ".git" not in p.parts and "__pycache__" not in p.parts)
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(HERE).as_posix().encode())
        digest.update(path.read_bytes())
    return dict(source_sha256=digest.hexdigest(), git_revision=git_output("rev-parse", "HEAD"),
                git_status=git_output("status", "--short"), python=sys.version,
                platform=platform.platform(), executable=sys.executable,
                packages={name: importlib.metadata.version(name) for name in
                          ("numpy", "mujoco", "casadi", "gymnasium", "matplotlib")})


def existing_outputs(root, rows):
    """Regenerate the original evaluator's five plots from persisted rollouts."""
    groups = sorted({(r["traj_class"], r["seed"], r["controller"]) for r in rows})
    for traj, seed, policy in groups:
        entries = [r for r in rows if (r["traj_class"], r["seed"], r["controller"]) == (traj, seed, policy)]
        folder = root / traj / f"seed_{seed}" / policy
        pos, ori, product, params, paths = {}, {}, {}, {}, {}
        for r in entries:
            if r["status"] != "ok":
                continue
            with np.load(root / r["rollout_path"], allow_pickle=False) as data:
                name, t = r["variant"], data["time"]
                yaw, _ = compute_orientation_deviation_deg(data)
                pos[name] = (t, data["cross_track_error"] * 1000)
                ori[name] = (t, yaw)
                product[name] = (t, data["mass_est"] * data["friction_est"],
                                 r["mass_true_kg"] * r["friction_true"])
                params[name] = (t, data["mass_est"], r["mass_true_kg"], data["friction_est"], r["friction_true"])
                paths[name] = (data["trajectory_pos"], data["cube_pos"][:, :2])
        write_json(folder / "eval_metrics.json", dict(controller=policy, seed=seed,
                   traj_class=traj, settings=SETTINGS, variants=entries, param_sweep=None))
        if not pos:
            continue
        save_combined_deviation_plot(pos, ori, folder / "path_deviation.png")
        save_param_bar_plot(entries, folder / "parameter_deviation.png")
        save_mu_m_plot(product, folder / "mass_friction_over_time.png")
        save_mass_and_friction_over_time_plot(params, folder / "mass_and_friction_estimates_over_time.png")
        save_top_view_trajectory_plot(paths, folder / "trajectory_top_view.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "report_results_horizon_2_full")
    parser.add_argument("--limit", type=int, help="Run only the first N trials for a smoke test")
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    # Steel first makes the smoke test cover all controllers on the same baseline.
    variants = ["steel"] + [v for v in CUBE_VARIANTS if v != "steel"]
    specs = [dict(traj_class=traj, seed=seed, variant=variant, controller=policy)
             for traj, seeds in (("base", (1,)), ("bezier", (1, 2, 3)), ("line", (1, 2, 3)))
             for seed in seeds for variant in variants for policy in ("pid", "lqr", "mpc")]
    for spec in specs:
        spec["trial_id"] = f"{spec['traj_class']}_seed{spec['seed']}_{spec['variant']}_{spec['controller']}"
    if args.plots_only:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        info = provenance()
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest["provenance"]["source_sha256"] != info["source_sha256"]
                    or manifest["settings"] != SETTINGS
                    or manifest["provenance"]["packages"] != info["packages"]):
                raise RuntimeError("Source/settings/dependencies changed: use a fresh --out directory.")
        else:
            manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                            provenance=info, settings=SETTINGS, expected_trials=252,
                            alias_note="base is Bezier; do not pool duplicate seed-1 baseline",
                            trials=[])
        done = {r["trial_id"] for r in manifest["trials"]}
        for spec in specs[:args.limit] if args.limit else specs:
            if spec["trial_id"] in done:
                continue
            print(f"\n[{len(done) + 1}/252] {spec['trial_id']}", flush=True)
            entry, rollout = _run_single_trial(variant=spec["variant"], seed=spec["seed"],
                         traj_class=spec["traj_class"], policy=spec["controller"], **SETTINGS)
            entry.update(spec)
            entry["horizon_steps"] = SETTINGS["horizon_steps"] if spec["controller"] in ("lqr", "mpc") else None
            folder = root / spec["traj_class"] / f"seed_{spec['seed']}" / spec["controller"]
            folder.mkdir(parents=True, exist_ok=True)
            if rollout is not None:
                arrays = [v for v in rollout.values() if isinstance(v, np.ndarray) and v.dtype.kind in "fc"]
                if not all(np.isfinite(v).all() for v in arrays):
                    entry.update(status="error", error="Non-finite rollout values")
                else:
                    entry["fell_off_table"] = bool(np.any(rollout["cube_pos"][:, 2] < -0.01))
                    entry["task_success"] = bool(entry["goal_error_mm"] <= 10 and not entry["fell_off_table"])
                    entry["controller_time_median_ms"] = entry["mpc_solve_time_median_ms"]
                    entry["controller_time_p95_ms"] = float(np.percentile(rollout["solve_time"], 95) * 1000)
                    entry["initial_cube_pos"] = rollout["cube_pos0"].tolist()
                    entry["reference_sha256"] = hashlib.sha256(rollout["trajectory_pos"].tobytes()).hexdigest()
                    target = folder / f"{spec['variant']}.npz"
                    np.savez_compressed(target, **rollout)
                    entry["rollout_path"] = target.relative_to(root).as_posix()
            manifest["trials"].append(entry)
            done.add(spec["trial_id"])
            manifest["completed_trials"] = len(done)
            write_json(folder / f"{spec['variant']}_metrics.json", entry)
            write_json(manifest_path, manifest)
            print(f"  {entry['status']} goal={entry.get('goal_error_mm', 'n/a')} mm", flush=True)
    rows = manifest["trials"]
    mismatches = []
    pairs = {}
    for row in rows:
        if row["status"] != "ok":
            continue
        key = (row["traj_class"], row["seed"], row["variant"])
        signature = (row["reference_sha256"], row["initial_cube_pos"])
        if key in pairs and pairs[key] != signature:
            mismatches.append(row["trial_id"])
        pairs[key] = signature
    manifest["pairing_mismatches"] = mismatches
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(manifest_path, manifest)
    existing_outputs(root, rows)
    generate_report(root, rows)
    print(f"\nSaved {len(rows)}/252 trials; {sum(r['status'] != 'ok' for r in rows)} execution errors; "
          f"{len(mismatches)} pairing mismatches. Report: {root / 'report'}", flush=True)


if __name__ == "__main__":
    main()