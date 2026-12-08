"""Roll out the high-level MPC policy across all cube variants and report metrics & plots.

Usage:
    MUJOCO_GL=egl python3 evaluate_variants.py
    MUJOCO_GL=egl python3 evaluate_variants.py --variants wood_small steel rubber_large --seed 0
"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")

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


def save_mu_m_plot(
    mu_m_series: dict[str, tuple[np.ndarray, np.ndarray, float]],
    out_path: Path,
) -> None:
    """Plot estimated mass * friction vs ground truth over time for each variant."""
    if not mu_m_series:
        return
    names = list(mu_m_series.keys())
    ncols = 3
    nrows = max(1, int(np.ceil(len(names) / ncols)))

    if _has_matplotlib():
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(nrows, ncols, figsize=(4.8 * ncols, 3.0 * nrows), squeeze=False)
        for idx, name in enumerate(names):
            ax = axes[idx // ncols, idx % ncols]
            t, est, true_val = mu_m_series[name]
            ax.plot(t, est, color="#1f77b4", linewidth=1.6, label="Estimated (m * mu)")
            ax.axhline(true_val, color="#d62728", linestyle="--", linewidth=1.4, label="Ground Truth")
            ax.set_title(name, fontsize=10)
            ax.set_xlabel("Time [s]")
            ax.set_ylabel("mass * friction [kg]")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best", fontsize=7)

        for idx in range(len(names), nrows * ncols):
            axes[idx // ncols, idx % ncols].axis("off")

        fig.suptitle("Estimated (mass * friction) vs Ground Truth Over Time", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        from PIL import Image, ImageDraw

        cell_w, cell_h = 440, 270
        pad_l, pad_r, pad_t, pad_b = 65, 22, 38, 44
        header_h = 40
        img = Image.new("RGB", (ncols * cell_w, header_h + nrows * cell_h), "white")
        draw = ImageDraw.Draw(img)
        draw.text(
            (20, 12),
            "Estimated (mass * friction) vs Ground Truth Over Time  |  Blue: Estimated  |  Red: Ground Truth",
            fill="black",
        )

        for idx, name in enumerate(names):
            r, c = idx // ncols, idx % ncols
            x0, y0 = c * cell_w + pad_l, header_h + r * cell_h + pad_t
            x1, y1 = (c + 1) * cell_w - pad_r, header_h + (r + 1) * cell_h - pad_b
            draw.rectangle([x0, y0, x1, y1], outline="#cccccc")
            draw.text(((x0 + x1) // 2 - len(name) * 3, y0 - 20), name, fill="black")
            draw.text(((x0 + x1) // 2 - 22, y1 + 20), "Time [s]", fill="black")
            draw.text((x0 - 60, (y0 + y1) // 2 - 6), "m*mu", fill="black")

            t, est, true_val = mu_m_series[name]
            if len(t) < 2:
                continue
            t_min, t_max = float(t.min()), float(t.max())
            t_span = max(t_max - t_min, 1e-9)
            y_min = float(min(est.min(), true_val, 0.0))
            y_max = float(max(est.max(), true_val))
            if abs(y_max - y_min) < 1e-9:
                y_min, y_max = y_min - 0.01, y_max + 0.01
            y_span = y_max - y_min

            def to_px(tv, yv):
                return (
                    x0 + (float(tv) - t_min) / t_span * (x1 - x0),
                    y1 - (float(yv) - y_min) / y_span * (y1 - y0),
                )

            gt_y = to_px(t_min, true_val)[1]
            draw.line([(x0, gt_y), (x1, gt_y)], fill="#d62728", width=2)
            pts = [to_px(tv, yv) for tv, yv in zip(t, est)]
            draw.line(pts, fill="#1f77b4", width=2)
            draw.text((x0, y1 + 4), f"{t_min:.1f}", fill="#555555")
            draw.text((x1 - 24, y1 + 4), f"{t_max:.1f}", fill="#555555")
            draw.text((x0 - 54, y0), f"{y_max:.4f}", fill="#555555")
            draw.text((x0 - 54, y1 - 12), f"{y_min:.4f}", fill="#555555")

        img.save(out_path)


def save_mass_and_friction_over_time_plot(
    param_series: dict[str, tuple[np.ndarray, np.ndarray, float, np.ndarray, float]],
    out_path: Path,
) -> None:
    """Plot mass and friction estimates vs ground truth over time for each cube variant."""
    if not param_series:
        return
    names = list(param_series.keys())
    ncols = 3
    nrows = max(1, int(np.ceil(len(names) / ncols)))

    if _has_matplotlib():
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.2 * nrows), squeeze=False)
        for idx, name in enumerate(names):
            ax1 = axes[idx // ncols, idx % ncols]
            t, m_est, m_true, mu_est, mu_true = param_series[name]

            l1 = ax1.plot(t, m_est, color="#1f77b4", linewidth=1.6, label="Mass Est [kg]")
            l2 = ax1.axhline(m_true, color="#1f77b4", linestyle="--", linewidth=1.2, label="Mass True")
            ax1.set_xlabel("Time [s]")
            ax1.set_ylabel("Mass [kg]", color="#1f77b4")
            ax1.tick_params(axis="y", labelcolor="#1f77b4")
            ax1.grid(True, alpha=0.3)

            ax2 = ax1.twinx()
            l3 = ax2.plot(t, mu_est, color="#ff7f0e", linewidth=1.6, label="Friction Est")
            l4 = ax2.axhline(mu_true, color="#ff7f0e", linestyle="--", linewidth=1.2, label="Friction True")
            ax2.set_ylabel("Friction", color="#ff7f0e")
            ax2.tick_params(axis="y", labelcolor="#ff7f0e")

            ax1.set_title(name, fontsize=10)
            lines = l1 + [l2] + l3 + [l4]
            labels = [line.get_label() for line in lines]
            ax1.legend(lines, labels, loc="best", fontsize=7)

        for idx in range(len(names), nrows * ncols):
            axes[idx // ncols, idx % ncols].axis("off")

        fig.suptitle("Mass and Friction Parameter Estimates Over Time", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        from PIL import Image, ImageDraw

        cell_w, cell_h = 460, 280
        pad_l, pad_r, pad_t, pad_b = 64, 64, 38, 44
        header_h = 40
        img = Image.new("RGB", (ncols * cell_w, header_h + nrows * cell_h), "white")
        draw = ImageDraw.Draw(img)
        draw.text(
            (20, 12),
            "Mass & Friction Estimates Over Time  |  Blue: Mass [kg] (left)  |  Orange: Friction (right)  |  Light/Thin: Ground Truth",
            fill="black",
        )

        for idx, name in enumerate(names):
            r, c = idx // ncols, idx % ncols
            x0, y0 = c * cell_w + pad_l, header_h + r * cell_h + pad_t
            x1, y1 = (c + 1) * cell_w - pad_r, header_h + (r + 1) * cell_h - pad_b
            draw.rectangle([x0, y0, x1, y1], outline="#cccccc")
            draw.text(((x0 + x1) // 2 - len(name) * 3, y0 - 20), name, fill="black")
            draw.text(((x0 + x1) // 2 - 22, y1 + 20), "Time [s]", fill="black")
            draw.text((x0 - 60, (y0 + y1) // 2 - 6), "kg", fill="#1f77b4")
            draw.text((x1 + 38, (y0 + y1) // 2 - 6), "mu", fill="#ff7f0e")

            t, m_est, m_true, mu_est, mu_true = param_series[name]
            if len(t) < 2:
                continue
            t_min, t_max = float(t.min()), float(t.max())
            t_span = max(t_max - t_min, 1e-9)
            draw.text((x0, y1 + 4), f"{t_min:.1f}", fill="#555555")
            draw.text((x1 - 24, y1 + 4), f"{t_max:.1f}", fill="#555555")

            def draw_param(est, true_val, color, gt_color, label_x, fmt):
                y_min = float(min(est.min(), true_val, 0.0))
                y_max = float(max(est.max(), true_val))
                if abs(y_max - y_min) < 1e-9:
                    y_min, y_max = y_min - 0.01, y_max + 0.01
                y_span = y_max - y_min

                def to_px(tv, yv):
                    return (
                        x0 + (float(tv) - t_min) / t_span * (x1 - x0),
                        y1 - (float(yv) - y_min) / y_span * (y1 - y0),
                    )

                gt_y = to_px(t_min, true_val)[1]
                draw.line([(x0, gt_y), (x1, gt_y)], fill=gt_color, width=1)
                draw.line([to_px(tv, yv) for tv, yv in zip(t, est)], fill=color, width=2)
                draw.text((label_x, y0), fmt.format(y_max), fill=color)
                draw.text((label_x, y1 - 12), fmt.format(y_min), fill=color)

            draw_param(m_est, m_true, "#1f77b4", "#7fb3d5", x0 - 50, "{:.3f}")
            draw_param(mu_est, mu_true, "#ff7f0e", "#f5cba7", x1 + 6, "{:.2f}")

        img.save(out_path)


def save_top_view_trajectory_plot(
    traj_series: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
) -> None:
    """Plot a single top-down XY view of the desired trajectory and all variants' actual paths."""
    if not traj_series:
        return
    names = list(traj_series.keys())
    palette = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
        "#bcbd22", "#17becf", "#393b79", "#637939",
    ]

    if _has_matplotlib():
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.5, 6.5))
        for idx, name in enumerate(names):
            desired_xy, actual_xy = traj_series[name]
            color = palette[idx % len(palette)]
            ax.plot(
                desired_xy[:, 0],
                desired_xy[:, 1],
                "--",
                color="black",
                alpha=0.45,
                linewidth=1.5,
                label="Desired" if idx == 0 else None,
            )
            ax.plot(actual_xy[:, 0], actual_xy[:, 1], "-", color=color, linewidth=1.8, label=name)
            if idx == 0:
                ax.scatter([desired_xy[0, 0]], [desired_xy[0, 1]], color="black", s=35, zorder=5, label="Start")
            ax.scatter([desired_xy[-1, 0]], [desired_xy[-1, 1]], color=color, marker="*", s=65, zorder=5)

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title("Top View: Desired vs Actual Cube Trajectories Across Variants")
        ax.set_xlabel("X [m]")
        ax.set_ylabel("Y [m]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        from PIL import Image, ImageDraw

        w, h = 860, 620
        pad_l, pad_r, pad_t, pad_b = 75, 195, 45, 55
        img = Image.new("RGB", (w, h), "white")
        draw = ImageDraw.Draw(img)
        draw.text((20, 14), "Top View: Desired (black) vs Actual Cube Trajectories", fill="black")

        x0, y0, x1, y1 = pad_l, pad_t, w - pad_r, h - pad_b
        draw.rectangle([x0, y0, x1, y1], outline="#cccccc")
        draw.text(((x0 + x1) // 2 - 16, h - 22), "X [m]", fill="black")
        draw.text((12, (y0 + y1) // 2 - 6), "Y [m]", fill="black")

        all_pts = np.vstack([np.vstack((d, a)) for d, a in traj_series.values()])
        xmin, ymin = all_pts.min(axis=0)
        xmax, ymax = all_pts.max(axis=0)
        span = max(float(xmax - xmin), float(ymax - ymin), 1e-4) * 1.15
        cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
        scale = min(x1 - x0, y1 - y0) / span
        px_cx, px_cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        def to_px(pt):
            return (px_cx + (float(pt[0]) - cx) * scale, px_cy - (float(pt[1]) - cy) * scale)

        for idx, name in enumerate(names):
            desired_xy, actual_xy = traj_series[name]
            color = palette[idx % len(palette)]
            draw.line([to_px(p) for p in desired_xy], fill="#222222", width=2)
            draw.line([to_px(p) for p in actual_xy], fill=color, width=2)
            gx, gy = to_px(desired_xy[-1])
            draw.ellipse([gx - 4, gy - 4, gx + 4, gy + 4], fill=color)

            ly = y0 + 10 + idx * 20
            draw.line([(x1 + 16, ly + 5), (x1 + 36, ly + 5)], fill=color, width=3)
            draw.text((x1 + 42, ly), name, fill="black")

        ly_des = y0 + 10 + len(names) * 20
        draw.line([(x1 + 16, ly_des + 5), (x1 + 36, ly_des + 5)], fill="#222222", width=2)
        draw.text((x1 + 42, ly_des), "Desired", fill="black")

        draw.text((x0, y1 + 6), f"{cx - span / 2:.2f}", fill="#555555")
        draw.text((x1 - 30, y1 + 6), f"{cx + span / 2:.2f}", fill="#555555")
        draw.text((x0 - 50, y0), f"{cy + span / 2:.2f}", fill="#555555")
        draw.text((x0 - 50, y1 - 12), f"{cy - span / 2:.2f}", fill="#555555")
        img.save(out_path)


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


def save_param_sweep_plot(
    sweep_results: list[dict],
    sweep_masses: list[float],
    sweep_frictions: list[float],
    sweep_variant: str,
    out_path: Path,
) -> None:
    """Plot heatmaps of final mass error, friction error, and path error across initial guesses."""
    ok = {(r["init_mass_kg"], r["init_friction"]): r for r in sweep_results if r["status"] == "ok"}
    if not ok:
        return
    nm, nf = len(sweep_masses), len(sweep_frictions)
    mass_grid = np.full((nm, nf), np.nan)
    fric_grid = np.full((nm, nf), np.nan)
    pos_grid = np.full((nm, nf), np.nan)
    for i, m0 in enumerate(sweep_masses):
        for j, mu0 in enumerate(sweep_frictions):
            r = ok.get((float(m0), float(mu0)))
            if r is not None:
                mass_grid[i, j] = r["mass_abs_error_kg"] * 1e3
                fric_grid[i, j] = r["friction_abs_error"]
                pos_grid[i, j] = r["position_deviation_mean_mm"]

    if _has_matplotlib():
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(max(13.5, 1.3 * nf + 6.0), max(4.5, 0.45 * nm + 1.5)))
        panels = [
            (mass_grid, "|Mass Error| [g]", "{:.1f}"),
            (fric_grid, "|Friction Error|", "{:.2f}"),
            (pos_grid, "Mean Pos Dev [mm]", "{:.1f}"),
        ]
        for ax, (grid, title, fmt) in zip(axes, panels):
            im = ax.imshow(grid, cmap="viridis", aspect="auto", origin="lower")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Initial Friction Guess")
            ax.set_ylabel("Initial Mass Guess [kg]")
            ax.set_xticks(range(nf))
            ax.set_xticklabels([f"{mu0:.2f}" for mu0 in sweep_frictions], rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(nm))
            ax.set_yticklabels([f"{m0:.3f}" for m0 in sweep_masses], fontsize=7)
            for i in range(nm):
                for j in range(nf):
                    if np.isfinite(grid[i, j]):
                        ax.text(j, i, fmt.format(grid[i, j]), ha="center", va="center", color="white", fontsize=6)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(f"Initial Parameter Sweep for {sweep_variant}", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
    else:
        from PIL import Image, ImageDraw

        panels = [
            (mass_grid, "|Mass Error| [g]", "{:.1f}"),
            (fric_grid, "|Friction Error|", "{:.2f}"),
            (pos_grid, "Mean Pos Dev [mm]", "{:.1f}"),
        ]
        cell_sz = 54
        panel_w = nf * cell_sz + 100
        panel_h = nm * cell_sz + 110
        w = len(panels) * panel_w + 30
        h = panel_h + 40
        img = Image.new("RGB", (w, h), "white")
        draw = ImageDraw.Draw(img)
        draw.text((20, 10), f"Initial Parameter Sweep for {sweep_variant}", fill="black")

        for p_idx, (grid, title, fmt) in enumerate(panels):
            ox = 65 + p_idx * panel_w
            oy = 55
            draw.text((ox, oy - 20), title, fill="black")
            draw.text((ox + (nf * cell_sz) // 2 - 40, oy + nm * cell_sz + 26), "Init Friction", fill="black")
            draw.text((ox - 60, oy + (nm * cell_sz) // 2 - 6), "m0 [kg]", fill="black")
            vmax = float(np.nanmax(grid)) if np.any(np.isfinite(grid)) else 1.0
            vmax = max(vmax, 1e-6)
            for i, m0 in enumerate(sweep_masses):
                ry = nm - 1 - i
                draw.text((ox - 36, oy + ry * cell_sz + cell_sz // 2 - 6), f"{m0:.3f}", fill="#333333")
                for j, mu0 in enumerate(sweep_frictions):
                    if i == 0:
                        draw.text((ox + j * cell_sz + cell_sz // 2 - 10, oy + nm * cell_sz + 6), f"{mu0:.2f}", fill="#333333")
                    val = grid[i, j]
                    x0, y0 = ox + j * cell_sz, oy + ry * cell_sz
                    if np.isfinite(val):
                        shade = int(220 - 160 * min(val / vmax, 1.0))
                        fill = (shade // 2, shade, min(255, shade + 30))
                        draw.rectangle([x0, y0, x0 + cell_sz - 2, y0 + cell_sz - 2], fill=fill, outline="#888888")
                        draw.text((x0 + 8, y0 + cell_sz // 2 - 6), fmt.format(val), fill="black")
                    else:
                        draw.rectangle([x0, y0, x0 + cell_sz - 2, y0 + cell_sz - 2], fill="#eeeeee", outline="#888888")
        img.save(out_path)


def _run_single_trial(
    variant: str,
    seed: int,
    estimate: bool,
    init_mass: float | None,
    init_friction: float | None,
    traj_class: str,
    record: bool,
    video_path: Path | None,
    explore_end: float = 0.45,
    explore_amp: float = 0.5,
    explore_cycles: float = 2.0,
    stop_on_converge: bool = True,
    converge_tol: float = 0.02,
    converge_patience: int = 10,
    policy: str = "mpc",
    pos_noise: float = 0.003,
    force_noise: float = 0.15,
    use_ekf: bool = True,
    horizon_steps: int = 20,
) -> tuple[dict, dict | None]:
    """Run one rollout, save optional video, and return (summary_entry, rollout_or_none)."""
    try:
        rollout, frames = run_rollout(
            cube=variant,
            seed=seed,
            mass=init_mass if estimate else None,
            friction=init_friction if estimate else None,
            estimate=estimate,
            traj_class=traj_class,
            record=record,
            explore_end=explore_end,
            explore_amp=explore_amp,
            explore_cycles=explore_cycles,
            stop_on_converge=stop_on_converge,
            converge_tol=converge_tol,
            converge_patience=converge_patience,
            policy=policy,
            pos_noise=pos_noise,
            force_noise=force_noise,
            use_ekf=use_ekf,
            horizon_steps=horizon_steps,
        )
    except Exception as exc:
        print(f"  FAILED: {exc}")
        return {"variant": variant, "seed": seed, "status": "error", "error": str(exc)}, None
    finally:
        close_scenes()

    saved_video = None
    if record and frames and video_path is not None:
        import imageio

        imageio.mimwrite(video_path, frames, fps=round(1 / rollout["control_dt"]))
        saved_video = str(video_path)
        print(f"  saved video: {video_path}")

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
        "mu_m_true_kg": m_true * mu_true,
        "mu_m_est_final_kg": m_est * mu_est,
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
        "fell_off_table": bool(rollout["cube_pos"][-1, 2] < -0.01),
        "video_path": saved_video,
    }
    return entry, rollout


def evaluate(
    variants: list[str],
    seed: int,
    estimate: bool,
    init_mass: float | None,
    init_friction: float | None,
    traj_class: str,
    out_dir: Path,
    record: bool = True,
    sweep_variant: str | None = "steel",
    sweep_mass_bounds: tuple[float, float] = (0.02, 0.30),
    sweep_friction_bounds: tuple[float, float] = (0.1, 0.9),
    sweep_steps: int = 10,
    explore_end: float = 0.45,
    explore_amp: float = 0.5,
    explore_cycles: float = 2.0,
    stop_on_converge: bool = True,
    converge_tol: float = 0.02,
    converge_patience: int = 10,
    policy: str = "mpc",
    pos_noise: float = 0.003,
    force_noise: float = 0.15,
    use_ekf: bool = True,
    horizon_steps: int = 20,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = out_dir / "videos"
    if record:
        video_dir.mkdir(parents=True, exist_ok=True)
    results = []
    pos_series = {}
    ori_series = {}
    mu_m_series = {}
    param_series = {}
    traj_series = {}

    for variant in variants:
        print(f"\n=== Evaluating {variant} (seed={seed}, estimate={estimate}) ===")
        entry, rollout = _run_single_trial(
            variant=variant,
            seed=seed,
            estimate=estimate,
            init_mass=init_mass,
            init_friction=init_friction,
            traj_class=traj_class,
            record=record,
            video_path=video_dir / f"{policy}_{variant}_seed{seed}.mp4",
            explore_end=explore_end,
            explore_amp=explore_amp,
            explore_cycles=explore_cycles,
            stop_on_converge=stop_on_converge,
            converge_tol=converge_tol,
            converge_patience=converge_patience,
            policy=policy,
            pos_noise=pos_noise,
            force_noise=force_noise,
            use_ekf=use_ekf,
            horizon_steps=horizon_steps,
        )
        results.append(entry)
        if rollout is None:
            continue

        t = rollout["time"]
        pos_dev_mm = rollout["cross_track_error"] * 1e3
        yaw_dev_deg, _ = compute_orientation_deviation_deg(rollout)
        m_true = entry["mass_true_kg"]
        mu_true = entry["friction_true"]
        pos_series[variant] = (t, pos_dev_mm)
        ori_series[variant] = (t, yaw_dev_deg)
        mu_m_series[variant] = (t, rollout["mass_est"] * rollout["friction_est"], m_true * mu_true)
        param_series[variant] = (t, rollout["mass_est"], m_true, rollout["friction_est"], mu_true)
        traj_series[variant] = (rollout["trajectory_pos"], rollout["cube_pos"][:, :2])
        print(
            f"  pos dev mean={entry['position_deviation_mean_mm']:.2f} mm, "
            f"ori dev mean={entry['orientation_deviation_mean_deg']:.2f} deg, "
            f"m_est={entry['mass_est_final_kg']:.4f} (true {m_true:.4f}), "
            f"mu_est={entry['friction_est_final']:.3f} (true {mu_true:.3f})"
        )

    if results:
        save_combined_deviation_plot(pos_series, ori_series, out_path=out_dir / "path_deviation.png")
        save_param_bar_plot(results, out_dir / "parameter_deviation.png")
        save_mu_m_plot(mu_m_series, out_dir / "mass_friction_over_time.png")
        save_mass_and_friction_over_time_plot(param_series, out_dir / "mass_and_friction_estimates_over_time.png")
        save_top_view_trajectory_plot(traj_series, out_dir / "trajectory_top_view.png")

    sweep_results = []
    masses: list[float] = []
    frictions: list[float] = []
    if sweep_variant is not None:
        if sweep_steps < 1:
            raise ValueError(f"sweep_steps must be >= 1, got {sweep_steps}")
        masses = [float(v) for v in np.linspace(sweep_mass_bounds[0], sweep_mass_bounds[1], sweep_steps)]
        frictions = [float(v) for v in np.linspace(sweep_friction_bounds[0], sweep_friction_bounds[1], sweep_steps)]
        sweep_param_series = {}
        for m0 in masses:
            for mu0 in frictions:
                label = f"m0={m0:.3f}, mu0={mu0:.2f}"
                print(f"\n=== Parameter sweep {sweep_variant} ({label}, seed={seed}) ===")
                entry, rollout = _run_single_trial(
                    variant=sweep_variant,
                    seed=seed,
                    estimate=True,
                    init_mass=m0,
                    init_friction=mu0,
                    traj_class=traj_class,
                    record=record,
                    video_path=video_dir / f"sweep_{policy}_{sweep_variant}_m{m0:.4f}_mu{mu0:.3f}_seed{seed}.mp4",
                    explore_end=explore_end,
                    explore_amp=explore_amp,
                    explore_cycles=explore_cycles,
                    stop_on_converge=stop_on_converge,
                    converge_tol=converge_tol,
                    converge_patience=converge_patience,
                    policy=policy,
                    pos_noise=pos_noise,
                    force_noise=force_noise,
                    use_ekf=use_ekf,
                    horizon_steps=horizon_steps,
                )
                entry["init_mass_kg"] = float(m0)
                entry["init_friction"] = float(mu0)
                sweep_results.append(entry)
                if rollout is not None:
                    sweep_param_series[label] = (
                        rollout["time"],
                        rollout["mass_est"],
                        entry["mass_true_kg"],
                        rollout["friction_est"],
                        entry["friction_true"],
                    )
                    print(
                        f"  pos dev mean={entry['position_deviation_mean_mm']:.2f} mm, "
                        f"m_est={entry['mass_est_final_kg']:.4f} (true {entry['mass_true_kg']:.4f}), "
                        f"mu_est={entry['friction_est_final']:.3f} (true {entry['friction_true']:.3f})"
                    )
        save_param_sweep_plot(
            sweep_results,
            masses,
            frictions,
            sweep_variant,
            out_dir / f"param_sweep_{sweep_variant}.png",
        )
        save_mass_and_friction_over_time_plot(
            sweep_param_series,
            out_dir / f"param_sweep_{sweep_variant}_estimates_over_time.png",
        )

    report = {
        "controller": policy,
        "seed": seed,
        "estimate": estimate,
        "init_mass": init_mass if estimate else None,
        "init_friction": init_friction if estimate else None,
        "traj_class": traj_class,
        "exploration": {
            "explore_end": explore_end,
            "explore_amp": explore_amp,
            "explore_cycles": explore_cycles,
            "stop_on_converge": stop_on_converge,
            "converge_tol": converge_tol,
            "converge_patience": converge_patience,
        },
        "sensor_model": {
            "pos_noise_m": pos_noise,
            "force_noise_N": force_noise,
            "use_ekf": use_ekf,
        },
        "horizon_steps": horizon_steps,
        "variants": results,
        "param_sweep": {
            "variant": sweep_variant,
            "mass_bounds_kg": list(sweep_mass_bounds) if sweep_variant else [],
            "friction_bounds": list(sweep_friction_bounds) if sweep_variant else [],
            "steps": sweep_steps if sweep_variant else 0,
            "init_masses_kg": masses,
            "init_frictions": frictions,
            "runs": sweep_results,
        },
    }
    json_path = out_dir / "eval_metrics.json"
    json_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved metrics to {json_path} and plots to {out_dir}/")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variants", nargs="+", default=list(CUBE_VARIANTS), choices=sorted(CUBE_VARIANTS))
    parser.add_argument("--no-variants", action="store_true", help="skip the per-variant sweep")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-estimate", action="store_true", help="disable online mass/friction estimation")
    parser.add_argument("--init-mass", type=float, default=0.05, help="initial mass guess when estimating [kg]")
    parser.add_argument("--init-friction", type=float, default=0.2, help="initial friction guess when estimating")
    parser.add_argument("--sweep-variant", default="steel", choices=sorted(CUBE_VARIANTS))
    parser.add_argument("--sweep-mass-bounds", nargs=2, type=float, default=[0.02, 0.30], metavar=("LOW", "HIGH"))
    parser.add_argument("--sweep-friction-bounds", nargs=2, type=float, default=[0.1, 0.9], metavar=("LOW", "HIGH"))
    parser.add_argument("--sweep-steps", type=int, default=10, help="number of equally spaced sweep points per axis")
    parser.add_argument("--no-sweep", action="store_true", help="skip the initial parameter sweep")
    parser.add_argument("--traj", default="bezier", choices=("base", "bezier", "line"))
    parser.add_argument("--controller", default="mpc", choices=("mpc", "lqr", "pid"), help="high-level controller")
    parser.add_argument("--explore-end", type=float, default=0.45, help="end of fixed exploration window in [0, 1]")
    parser.add_argument("--explore-amp", type=float, default=0.5, help="speed modulation amplitude (< 1.0)")
    parser.add_argument("--explore-cycles", type=float, default=2.0, help="accel/decel cycles during exploration")
    parser.add_argument("--no-stop-on-converge", action="store_true", help="use fixed explore-end window instead of stopping on convergence")
    parser.add_argument("--converge-tol", type=float, default=0.02, help="relative parameter change tolerance for convergence")
    parser.add_argument("--converge-patience", type=int, default=10, help="consecutive steps within converge-tol before stopping exploration")
    parser.add_argument("--pos-noise", type=float, default=0.003, help="Gaussian std dev [m] for ArUco/webcam XY position noise")
    parser.add_argument("--force-noise", type=float, default=0.15, help="Gaussian std dev [N] for force noise from SO-101 STS3215 torque error")
    parser.add_argument("--no-ekf", action="store_true", help="disable CubeEKF observer")
    parser.add_argument("--horizon-steps", type=int, default=20, help="prediction horizon for MPC/LQR; unused by PID")
    parser.add_argument("--out", type=Path, default=Path("eval_results"))
    parser.add_argument("--no-video", action="store_true", help="skip saving rollout videos")
    args = parser.parse_args()

    evaluate(
        variants=[] if args.no_variants else args.variants,
        seed=args.seed,
        estimate=not args.no_estimate,
        init_mass=args.init_mass,
        init_friction=args.init_friction,
        traj_class=args.traj,
        out_dir=args.out,
        record=not args.no_video,
        sweep_variant=None if args.no_sweep else args.sweep_variant,
        sweep_mass_bounds=(args.sweep_mass_bounds[0], args.sweep_mass_bounds[1]),
        sweep_friction_bounds=(args.sweep_friction_bounds[0], args.sweep_friction_bounds[1]),
        sweep_steps=args.sweep_steps,
        explore_end=args.explore_end,
        explore_amp=args.explore_amp,
        explore_cycles=args.explore_cycles,
        stop_on_converge=not args.no_stop_on_converge,
        converge_tol=args.converge_tol,
        converge_patience=args.converge_patience,
        policy=args.controller,
        pos_noise=args.pos_noise,
        force_noise=args.force_noise,
        use_ekf=not args.no_ekf,
        horizon_steps=args.horizon_steps,
    )
