"""Roll out the high-level MPC policy across all cube variants and report metrics & plots.

Usage:
    MUJOCO_GL=egl python3 evaluate_variants.py
    MUJOCO_GL=egl python3 evaluate_variants.py --variants wood_small steel rubber_large --seed 0
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from main import close_scenes, main as run_rollout
from tabletop_env.env import CUBE_VARIANTS


def _wrap_to_pi(angles: np.ndarray) -> np.ndarray:
    return (angles + np.pi) % (2.0 * np.pi) - np.pi


def _quat_to_yaw(quats: np.ndarray) -> np.ndarray:
    """Convert MuJoCo quaternions [w, x, y, z] (T, 4) to yaw angles [rad]."""
    w, x, y, z = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def path_tangent_angles(positions_xy: np.ndarray, traj_xy: np.ndarray) -> np.ndarray:
    """Tangent angle [rad] of the closest segment on ``traj_xy`` for each point in ``positions_xy``."""
    pts = np.atleast_2d(positions_xy)
    a, b = traj_xy[:-1], traj_xy[1:]
    ab = b - a
    denom = np.maximum((ab**2).sum(axis=1), 1e-12)
    u = np.clip(((pts[:, None, :] - a) * ab).sum(axis=2) / denom, 0.0, 1.0)
    proj = a + u[..., None] * ab
    dists = np.linalg.norm(pts[:, None, :] - proj, axis=2)
    seg_idx = np.argmin(dists, axis=1)
    seg_dirs = ab[seg_idx]
    return np.arctan2(seg_dirs[:, 1], seg_dirs[:, 0])


def compute_orientation_deviation_deg(rollout: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (cube_yaw_deviation_deg, push_heading_deviation_deg) relative to the path tangent."""
    traj_xy = rollout["trajectory_pos"]
    cube_xy = rollout["cube_pos"][:, :2]
    path_theta = path_tangent_angles(cube_xy, traj_xy)

    cube_yaw = _quat_to_yaw(rollout["cube_quat"])
    # Align initial cube yaw with initial path tangent (since the gripper starts on a face normal).
    yaw_dev = _wrap_to_pi((cube_yaw - cube_yaw[0]) - (path_theta - path_theta[0]))

    push_dir = rollout["direction"][:, :2]
    push_theta = np.arctan2(push_dir[:, 1], push_dir[:, 0])
    push_dev = _wrap_to_pi(push_theta - path_theta)

    return np.rad2deg(yaw_dev), np.rad2deg(push_dev)


def _save_combined_deviation_matplotlib(
    pos_series: dict[str, tuple[np.ndarray, np.ndarray]],
    ori_series: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(pos_series.keys())
    ncols = 3
    nrows = max(1, int(np.ceil(len(names) / ncols)))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.2 * nrows), squeeze=False)

    for idx, name in enumerate(names):
        ax1 = axes[idx // ncols, idx % ncols]
        t_p, y_p = pos_series[name]
        t_o, y_o = ori_series[name]

        l1 = ax1.plot(t_p, y_p, color="#1f77b4", linewidth=1.6, label="Pos Dev [mm]")
        ax1.set_xlabel("Time [s]")
        ax1.set_ylabel("Pos Dev [mm]", color="#1f77b4")
        ax1.tick_params(axis="y", labelcolor="#1f77b4")
        ax1.grid(True, alpha=0.3)

        ax2 = ax1.twinx()
        l2 = ax2.plot(t_o, y_o, color="#ff7f0e", linewidth=1.4, label="Ori Dev [deg]")
        ax2.axhline(0.0, color="gray", linestyle="--", linewidth=0.7)
        ax2.set_ylabel("Ori Dev [deg]", color="#ff7f0e")
        ax2.tick_params(axis="y", labelcolor="#ff7f0e")

        ax1.set_title(name, fontsize=10)
        lines = l1 + l2
        labels = [line.get_label() for line in lines]
        ax1.legend(lines, labels, loc="upper left", fontsize=7)

    for idx in range(len(names), nrows * ncols):
        axes[idx // ncols, idx % ncols].axis("off")

    fig.suptitle("Position and Orientation Deviation from Predefined Path", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_combined_deviation_pil(
    pos_series: dict[str, tuple[np.ndarray, np.ndarray]],
    ori_series: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    from PIL import Image, ImageDraw

    names = list(pos_series.keys())
    ncols = 3
    nrows = max(1, int(np.ceil(len(names) / ncols)))
    cell_w, cell_h = 460, 280
    pad_l, pad_r, pad_t, pad_b = 62, 62, 38, 44
    header_h = 40

    img = Image.new("RGB", (ncols * cell_w, header_h + nrows * cell_h), "white")
    draw = ImageDraw.Draw(img)
    draw.text(
        (20, 12),
        "Position & Orientation Deviation from Predefined Path  |  Blue: Pos Dev [mm] (left)  |  Orange: Ori Dev [deg] (right)",
        fill="black",
    )

    for idx, name in enumerate(names):
        r, c = idx // ncols, idx % ncols
        x0, y0 = c * cell_w + pad_l, header_h + r * cell_h + pad_t
        x1, y1 = (c + 1) * cell_w - pad_r, header_h + (r + 1) * cell_h - pad_b
        draw.rectangle([x0, y0, x1, y1], outline="#cccccc")
        draw.text(((x0 + x1) // 2 - len(name) * 3, y0 - 20), name, fill="black")
        draw.text(((x0 + x1) // 2 - 22, y1 + 20), "Time [s]", fill="black")
        draw.text((x0 - 58, (y0 + y1) // 2 - 6), "mm", fill="#1f77b4")
        draw.text((x1 + 36, (y0 + y1) // 2 - 6), "deg", fill="#ff7f0e")

        t_p, y_p = pos_series[name]
        t_o, y_o = ori_series[name]
        if len(t_p) < 2:
            continue

        t_min, t_max = float(t_p.min()), float(t_p.max())
        t_span = max(t_max - t_min, 1e-9)
        draw.text((x0, y1 + 4), f"{t_min:.1f}", fill="#555555")
        draw.text((x1 - 24, y1 + 4), f"{t_max:.1f}", fill="#555555")

        def draw_series(t, y, color, label_x, align_right=False):
            y_min = float(min(0.0, y.min()))
            y_max = float(max(0.0, y.max()))
            if abs(y_max - y_min) < 1e-9:
                y_min, y_max = y_min - 1.0, y_max + 1.0
            y_span = y_max - y_min
            pts = [
                (
                    x0 + (float(tv) - t_min) / t_span * (x1 - x0),
                    y1 - (float(yv) - y_min) / y_span * (y1 - y0),
                )
                for tv, yv in zip(t, y)
            ]
            draw.line(pts, fill=color, width=2)
            draw.text((label_x, y0), f"{y_max:.1f}", fill=color)
            draw.text((label_x, y1 - 12), f"{y_min:.1f}", fill=color)

        draw_series(t_p, y_p, "#1f77b4", x0 - 44)
        draw_series(t_o, y_o, "#ff7f0e", x1 + 6, align_right=True)

    img.save(out_path)


def save_combined_deviation_plot(
    pos_series: dict[str, tuple[np.ndarray, np.ndarray]],
    ori_series: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    if not pos_series:
        return
    if _has_matplotlib():
        _save_combined_deviation_matplotlib(pos_series, ori_series, out_path)
    else:
        _save_combined_deviation_pil(pos_series, ori_series, out_path)


def _matplotlib_available() -> bool:
    """Check whether matplotlib imports cleanly without triggering NumPy C-API mismatches."""
    import subprocess
    import sys

    res = subprocess.run(
        [sys.executable, "-c", "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot"],
        capture_output=True,
    )
    return res.returncode == 0


_USE_MATPLOTLIB: bool | None = None


def _has_matplotlib() -> bool:
    global _USE_MATPLOTLIB
    if _USE_MATPLOTLIB is None:
        _USE_MATPLOTLIB = _matplotlib_available()
    return _USE_MATPLOTLIB


def save_param_bar_plot(results: list[dict], out_path: Path) -> None:
    ok = [r for r in results if r["status"] == "ok"]
    if not ok:
        return
    names = [r["variant"] for r in ok]
    mass_err = [r["mass_abs_error_kg"] * 1e3 for r in ok]
    fric_err = [r["friction_abs_error"] for r in ok]

    if _has_matplotlib():
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.arange(len(names))
        width = 0.38
        fig, ax1 = plt.subplots(figsize=(max(9, 0.9 * len(names)), 5))
        b1 = ax1.bar(x - width / 2, mass_err, width, color="#1f77b4", label="|Mass Error| [g]")
        ax1.set_xlabel("Cube Variant")
        ax1.set_ylabel("|Mass Error| [g]", color="#1f77b4")
        ax1.tick_params(axis="y", labelcolor="#1f77b4")
        ax1.set_xticks(x)
        ax1.set_xticklabels(names, rotation=35, ha="right")
        ax1.grid(True, axis="y", alpha=0.3)

        ax2 = ax1.twinx()
        b2 = ax2.bar(x + width / 2, fric_err, width, color="#ff7f0e", label="|Friction Error|")
        ax2.set_ylabel("|Friction Error|", color="#ff7f0e")
        ax2.tick_params(axis="y", labelcolor="#ff7f0e")

        ax1.set_title("Deviation from True Mass and Friction Across Cube Variants")
        ax1.legend([b1, b2], ["|Mass Error| [g]", "|Friction Error|"], loc="upper left")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        from PIL import Image, ImageDraw

        w, h = max(860, 75 * len(names) + 160), 380
        pad_l, pad_r, pad_t, pad_b = 75, 75, 45, 75
        img = Image.new("RGB", (w, h), "white")
        draw = ImageDraw.Draw(img)
        draw.text(
            (20, 12),
            "Deviation from True Mass and Friction  |  Blue: |Mass Error| [g] (left)  |  Orange: |Friction Error| (right)",
            fill="black",
        )
        x0, y0, x1, y1 = pad_l, pad_t, w - pad_r, h - pad_b
        draw.rectangle([x0, y0, x1, y1], outline="#cccccc")
        draw.text(((x0 + x1) // 2 - 40, h - 22), "Cube Variant", fill="black")
        draw.text((8, (y0 + y1) // 2 - 6), "Mass [g]", fill="#1f77b4")
        draw.text((x1 + 10, (y0 + y1) // 2 - 6), "Friction", fill="#ff7f0e")

        max_m = max(max(mass_err), 1e-6)
        max_f = max(max(fric_err), 1e-6)
        draw.text((x0 - 45, y0), f"{max_m:.1f}", fill="#1f77b4")
        draw.text((x0 - 30, y1 - 12), "0.0", fill="#1f77b4")
        draw.text((x1 + 6, y0), f"{max_f:.2f}", fill="#ff7f0e")
        draw.text((x1 + 6, y1 - 12), "0.00", fill="#ff7f0e")

        step = (x1 - x0) / max(len(names), 1)
        bar_h = y1 - y0
        for i, name in enumerate(names):
            bx = x0 + i * step + 8
            mh = mass_err[i] / max_m * bar_h
            fh = fric_err[i] / max_f * bar_h
            draw.rectangle([bx, y1 - mh, bx + 20, y1], fill="#1f77b4")
            draw.rectangle([bx + 22, y1 - fh, bx + 42, y1], fill="#ff7f0e")
            draw.text((bx, y1 + 6), name[:11], fill="black")
        img.save(out_path)


def evaluate(
    variants: list[str],
    seed: int,
    estimate: bool,
    init_mass: float | None,
    init_friction: float | None,
    traj_class: str,
    out_dir: Path,
    record: bool = True,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = out_dir / "videos"
    if record:
        video_dir.mkdir(parents=True, exist_ok=True)
    results = []
    pos_series = {}
    ori_series = {}

    try:
        for variant in variants:
            print(f"\n=== Evaluating {variant} (seed={seed}, estimate={estimate}) ===")
            try:
                rollout, frames = run_rollout(
                    cube=variant,
                    seed=seed,
                    mass=init_mass if estimate else None,
                    friction=init_friction if estimate else None,
                    estimate=estimate,
                    traj_class=traj_class,
                    record=record,
                )
            except Exception as exc:
                print(f"  FAILED: {exc}")
                results.append({"variant": variant, "seed": seed, "status": "error", "error": str(exc)})
                continue
            finally:
                close_scenes()

            video_path = None
            if record and frames:
                import imageio

                video_path = video_dir / f"mpc_{variant}_seed{seed}.mp4"
                imageio.mimwrite(video_path, frames, fps=round(1 / rollout["control_dt"]))
                print(f"  saved video: {video_path}")

            t = rollout["time"]
            pos_dev_mm = rollout["cross_track_error"] * 1e3
            yaw_dev_deg, push_dev_deg = compute_orientation_deviation_deg(rollout)

            m_true = float(rollout["mass_true"])
            m_est = float(rollout["mass_est"][-1])
            mu_true = float(rollout["friction_true"])
            mu_est = float(rollout["friction_est"][-1])

            entry = {
                "variant": variant,
                "size_m": float(CUBE_VARIANTS[variant]["size"]),
                "seed": seed,
                "status": "ok",
                "mass_true_kg": m_true,
                "mass_est_final_kg": m_est,
                "mass_error_kg": m_est - m_true,
                "mass_abs_error_kg": abs(m_est - m_true),
                "mass_rel_error_pct": abs(m_est - m_true) / max(m_true, 1e-9) * 100.0,
                "friction_true": mu_true,
                "friction_est_final": mu_est,
                "friction_error": mu_est - mu_true,
                "friction_abs_error": abs(mu_est - mu_true),
                "friction_rel_error_pct": abs(mu_est - mu_true) / max(mu_true, 1e-9) * 100.0,
                "position_deviation_mean_mm": float(pos_dev_mm.mean()),
                "position_deviation_max_mm": float(pos_dev_mm.max()),
                "goal_error_mm": float(rollout["goal_error"] * 1e3),
                "orientation_deviation_mean_deg": float(np.abs(yaw_dev_deg).mean()),
                "orientation_deviation_max_deg": float(np.abs(yaw_dev_deg).max()),
                "orientation_deviation_final_deg": float(yaw_dev_deg[-1]),
                "push_heading_deviation_mean_deg": float(np.abs(push_dev_deg).mean()),
                "contact_fraction": float(rollout["contact"].mean()),
                "mpc_solve_time_median_ms": float(np.median(rollout["solve_time"]) * 1e3),
                "mpc_converged_fraction": float(rollout["solved"].mean()),
                "video_path": str(video_path) if video_path is not None else None,
            }
            results.append(entry)
            pos_series[variant] = (t, pos_dev_mm)
            ori_series[variant] = (t, yaw_dev_deg)
            print(
                f"  pos dev mean={entry['position_deviation_mean_mm']:.2f} mm, "
                f"ori dev mean={entry['orientation_deviation_mean_deg']:.2f} deg, "
                f"m_est={m_est:.4f} (true {m_true:.4f}), "
                f"mu_est={mu_est:.3f} (true {mu_true:.3f})"
            )
    finally:
        close_scenes()

    save_combined_deviation_plot(
        pos_series,
        ori_series,
        out_path=out_dir / "path_deviation.png",
    )
    save_param_bar_plot(results, out_dir / "parameter_deviation.png")

    report = {
        "seed": seed,
        "estimate": estimate,
        "init_mass": init_mass if estimate else None,
        "init_friction": init_friction if estimate else None,
        "traj_class": traj_class,
        "variants": results,
    }
    json_path = out_dir / "eval_metrics.json"
    json_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved metrics to {json_path} and plots to {out_dir}/")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=list(CUBE_VARIANTS), choices=sorted(CUBE_VARIANTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-estimate", action="store_true", help="disable online mass/friction estimation")
    parser.add_argument("--init-mass", type=float, default=0.05, help="initial mass guess when estimating [kg]")
    parser.add_argument("--init-friction", type=float, default=0.2, help="initial friction guess when estimating")
    parser.add_argument("--traj", default="base", choices=("base", "bezier", "line"))
    parser.add_argument("--out", type=Path, default=Path("eval_results"))
    parser.add_argument("--no-video", action="store_true", help="skip saving rollout videos")
    args = parser.parse_args()

    evaluate(
        variants=args.variants,
        seed=args.seed,
        estimate=not args.no_estimate,
        init_mass=args.init_mass,
        init_friction=args.init_friction,
        traj_class=args.traj,
        out_dir=args.out,
        record=not args.no_video,
    )
