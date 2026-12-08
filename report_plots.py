"""Headless, simulation-free report generation for the 252 labelled trials.

Call ``generate_report(batch_root, rows)`` after collecting trial records. Base
is retained as a labelled baseline, never pooled into Bezier statistics. CSV
trial output preserves every input record; aggregate output uses one record per
(family, controller, seed, variant), preferring the latest successful duplicate.
Only the planned seeds and twelve known variants enter aggregate statistics.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


FAMILIES = ("base", "bezier", "line")
CONTROLLERS = ("pid", "lqr", "mpc")
SEEDS = {"base": (1,), "bezier": (1, 2, 3), "line": (1, 2, 3)}
VARIANTS = tuple(
    material + suffix
    for material in ("wood", "steel", "rubber", "ice")
    for suffix in ("_small", "", "_large")
)
COLORS = ("#2878b5", "#e58224", "#31945b")
METRICS = (
    "position_deviation_mean_mm", "goal_error_mm",
    "controller_time_median_ms", "controller_time_p95_ms",
)
TRIAL_FIELDS = (
    "traj_class", "controller", "seed", "variant", "status", "mass_true_kg",
    *METRICS, "horizon_steps", "task_success", "fell_off_table", "rollout_path",
)
ALIAS_NOTE = "Base = Bezier seed 1 alias; shown separately, never pooled or counted as independent evidence."


def _number(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _boolean(value: Any) -> bool | None:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return {"true": True, "false": False, "1": True, "0": False}.get(value.strip().lower())
    if isinstance(value, (int, float, np.number)) and value in (0, 1):
        return bool(value)
    return None


def _ok(row: dict) -> bool:
    return str(row.get("status", "")).strip().lower() == "ok"


def _values(rows: list[dict], metric: str) -> list[float]:
    return [value for row in rows if _ok(row)
            if (value := _number(row.get(metric))) is not None]


def _mean(values: list[float]) -> float | None:
    # Never call nanmean/mean on an empty or all-failed group.
    return float(np.mean(values)) if values else None


def _success(row: dict) -> bool:
    # Execution failures, unknown outcomes and falls are not successes.
    return (_ok(row) and _boolean(row.get("task_success")) is True
            and _boolean(row.get("fell_off_table")) is False)


def _family_label(family: str, rows: list[dict]) -> str:
    actual = sorted({row["seed"] for row in rows if row["traj_class"] == family})
    seen = ",".join(map(str, actual)) or "none"
    planned = ",".join(map(str, SEEDS[family]))
    name = {"base": "Base (Bezier alias)", "bezier": "Bezier", "line": "Line"}[family]
    return f"{name} | seeds {planned}\nobserved seeds: {seen}"


def _select(rows: list[dict]) -> tuple[list[dict], int, int]:
    selected: dict[tuple, dict] = {}
    duplicates = excluded = 0
    for source in rows:
        row = dict(source)
        family = str(row.get("traj_class", "")).strip().lower()
        controller = str(row.get("controller", "")).strip().lower()
        seed = _number(row.get("seed"))
        variant = str(row.get("variant", "")).strip().lower()
        if (family not in FAMILIES or controller not in CONTROLLERS
                or seed not in SEEDS.get(family, ()) or variant not in VARIANTS):
            excluded += 1
            continue
        row.update(traj_class=family, controller=controller, seed=int(seed), variant=variant)
        key = (family, controller, int(seed), variant)
        if key in selected:
            duplicates += 1
            if _ok(selected[key]) and not _ok(row):
                continue
        selected[key] = row
    return list(selected.values()), duplicates, excluded


def _summary(rows: list[dict]) -> list[dict]:
    result = []
    for family in FAMILIES:
        for controller in CONTROLLERS:
            group = [r for r in rows if r["traj_class"] == family and r["controller"] == controller]
            expected = 12 * len(SEEDS[family])
            count = len(group)
            successes = sum(_success(r) for r in group)
            record = {
                "traj_class": family, "controller": controller,
                "planned_seeds": ",".join(map(str, SEEDS[family])),
                "observed_seeds": ",".join(map(str, sorted({r["seed"] for r in group}))),
                "expected_trials": expected, "recorded_trials": count,
                "missing_trials": expected - count,
                "ok_trials": sum(_ok(r) for r in group),
                "error_trials": sum(not _ok(r) for r in group),
                "task_success_count": successes,
                "task_success_denominator": count,
                "task_success_rate": successes / count if count else None,
                "fell_off_table_count": sum(_ok(r) and _boolean(r.get("fell_off_table")) is True for r in group),
                "fall_unknown_count": sum(not _ok(r) or _boolean(r.get("fell_off_table")) is None for r in group),
                "success_unknown_count": sum(_ok(r) and (
                    _boolean(r.get("task_success")) is None
                    or _boolean(r.get("fell_off_table")) is None) for r in group),
            }
            for metric in METRICS:
                values = _values(group, metric)
                record[metric + "_mean"] = _mean(values)
                record[metric + "_n"] = len(values)
            result.append(record)
    return result


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _save(fig: Any, directory: Path, name: str, notice: str) -> None:
    fig.text(0.5, 0.045, notice, ha="center", va="center", fontsize=9, color="#9b2626")
    fig.text(0.5, 0.018, ALIAS_NOTE, ha="center", va="center", fontsize=8)
    try:
        fig.savefig(directory / (name + ".png"), dpi=200)
        fig.savefig(directory / (name + ".pdf"), dpi=200)
    finally:
        plt.close(fig)


def _comparison(directory: Path, rows: list[dict], summary: list[dict], notice: str) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(16, 13))
    titles = ("Mean path error [mm]", "Final goal error [mm]", "Task success [%]")
    for i, family in enumerate(FAMILIES):
        for j, title in enumerate(titles):
            ax = axes[i, j]
            for k, controller in enumerate(CONTROLLERS):
                stats = next(s for s in summary if s["traj_class"] == family and s["controller"] == controller)
                n = stats["recorded_trials"]
                if j < 2:
                    metric = METRICS[j]
                    value, valid = stats[metric + "_mean"], stats[metric + "_n"]
                    label = f"{value:.1f}" if value is not None else "N/A"
                    label += f"\nn={valid}/{n}\nerr={stats['error_trials']}"
                else:
                    rate = stats["task_success_rate"]
                    value = 100 * rate if rate is not None else None
                    label = f"{value:.1f}%" if value is not None else "N/A"
                    label += (f"\n{stats['task_success_count']}/{n} success"
                              f"\nerr={stats['error_trials']}, falls={stats['fell_off_table_count']}"
                              f"\nunknown={stats['success_unknown_count']}")
                if value is not None:
                    ax.bar(k, value, color=COLORS[k], width=0.65)
                ax.annotate(label, (k, value or 0), xytext=(0, 5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8)
            ax.set_xticks(range(3), [c.upper() for c in CONTROLLERS])
            ax.set_title(title + "\n" + _family_label(family, rows), fontsize=10)
            ax.set_xlabel(" | ".join(
                f"{s['controller'].upper()} {s['recorded_trials']}/{s['expected_trials']} covered"
                for s in summary if s["traj_class"] == family), fontsize=8)
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
            ax.set_ylim(0, 155 if j == 2 else max(ax.get_ylim()[1] * 1.5, 1))
    fig.suptitle("Controller comparison: descriptive trial means, no inferred confidence intervals\n"
                 "n = finite metrics / recorded trials; errors excluded from error means, included in success denominators",
                 fontsize=12)
    fig.tight_layout(rect=(0.01, 0.09, 0.99, 0.94), h_pad=2.2)
    _save(fig, directory, "report_comparison", notice)


def _mass_label(variant: str, rows: list[dict]) -> str:
    masses = sorted({m for r in rows if r["variant"] == variant
                     if (m := _number(r.get("mass_true_kg"))) is not None})
    if not masses:
        return variant + "\nmass unavailable"
    text = f"{masses[0]:.6g}" if len(masses) == 1 else f"{masses[0]:.6g}–{masses[-1]:.6g} (varies)"
    return f"{variant}\n{text} kg true"


def _heatmap(directory: Path, rows: list[dict], notice: str) -> None:
    matrices = []
    for family in FAMILIES:
        matrix = np.full((12, 3), np.nan)
        for i, variant in enumerate(VARIANTS):
            for j, controller in enumerate(CONTROLLERS):
                group = [r for r in rows if r["traj_class"] == family
                         and r["variant"] == variant and r["controller"] == controller]
                mean = _mean(_values(group, "goal_error_mm"))
                if mean is not None:
                    matrix[i, j] = mean
        matrices.append(matrix)
    finite = [float(v) for matrix in matrices for v in matrix.flat if math.isfinite(v)]
    norm = Normalize(vmin=0, vmax=max(max(finite, default=1), 1))
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("#eeeeee")
    fig, axes = plt.subplots(1, 3, figsize=(19, 12))
    for ax, family, matrix in zip(axes, FAMILIES, matrices):
        # QuadMesh stays vector geometry in PDF, unlike imshow's raster image.
        ax.set_facecolor("#eeeeee")
        image = ax.pcolormesh(np.arange(4) - 0.5, np.arange(13) - 0.5,
                      np.ma.masked_invalid(matrix), cmap=cmap, norm=norm,
                      shading="flat", rasterized=False)
        ax.set_ylim(11.5, -0.5)
        for i, variant in enumerate(VARIANTS):
            for j, controller in enumerate(CONTROLLERS):
                group = [r for r in rows if r["traj_class"] == family
                         and r["variant"] == variant and r["controller"] == controller]
                valid = len(_values(group, "goal_error_mm"))
                errors = sum(not _ok(r) for r in group)
                value = matrix[i, j]
                text = f"{value:.1f}" if math.isfinite(value) else "N/A"
                text += f"\nn={valid}/{len(group)}, E={errors}\ncovered {len(group)}/{len(SEEDS[family])}"
                color = "white" if math.isfinite(value) and norm(value) < 0.5 else "black"
                ax.text(j, i, text, ha="center", va="center", fontsize=7, color=color)
        ax.set_xticks(range(3), [c.upper() for c in CONTROLLERS])
        ax.set_yticks(range(12), [_mass_label(v, rows) for v in VARIANTS], fontsize=8)
        ax.set_title(_family_label(family, rows), fontsize=11)
    fig.suptitle("Cube-variant goal error: mean over available successful executions [mm]\n"
                 "n = finite values / recorded trials; E = execution errors; gray = no finite result. True masses from input only.")
    fig.tight_layout(rect=(0, 0.09, 0.93, 0.94), w_pad=2)
    color_ax = fig.add_axes((0.945, 0.16, 0.012, 0.65))
    fig.colorbar(image, cax=color_ax, label="Goal error [mm]")
    _save(fig, directory, "cube_variant_heatmap", notice)


def _load_xy(root: Path, row: dict) -> tuple[np.ndarray, np.ndarray]:
    raw_path = row.get("rollout_path")
    if not raw_path:
        raise ValueError("no rollout_path")
    path = (root / str(raw_path)).resolve()
    if not path.is_relative_to(root):
        raise ValueError("rollout_path outside report root")
    with np.load(path, allow_pickle=False) as data:
        reference = np.asarray(data["trajectory_pos"], dtype=float)
        actual = np.asarray(data["cube_pos"], dtype=float)
    for array in (reference, actual):
        if array.ndim != 2 or array.shape[1] < 2 or not len(array):
            raise ValueError("expected nonempty (N, >=2) positions")
    return reference[:, :2], actual[:, :2]


def _examples(directory: Path, root: Path, rows: list[dict], notice: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(19, 12))
    panels = [(axes[i, j], family, seed)
              for i, family in enumerate(("bezier", "line"))
              for j, seed in enumerate((1, 2, 3))]
    for ax, family, seed in panels:
        notes: list[str] = []
        references: list[np.ndarray] = []
        for controller, color in zip(CONTROLLERS, COLORS):
            candidates = [r for r in rows
                          if r["traj_class"] == family and r["controller"] == controller
                          and r["seed"] == seed and r["variant"] == "steel"]
            loaded = None
            problems = []
            for row in candidates:
                if not _ok(row):
                    error = str(row.get("error", "execution error"))
                    problems.append("path generation failed" if "trajectory" in error.lower() else error)
                    continue
                try:
                    reference, actual = _load_xy(root, row)
                    if not np.isfinite(reference).all() or not np.isfinite(actual).any():
                        raise ValueError("nonfinite or missing coordinates")
                    loaded = (row, reference, actual)
                    break
                except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
                    problems.append(type(exc).__name__)
            if loaded is None:
                reason = ", ".join(problems) if problems else "trial absent"
                notes.append(f"{controller.upper()}: unavailable ({reason})")
                continue
            row, reference, actual = loaded
            if not any(ref.shape == reference.shape and np.allclose(ref, reference, rtol=0, atol=1e-10)
                       for ref in references):
                mismatch = bool(references)
                references.append(reference)
                ax.plot(reference[:, 0], reference[:, 1], "--", color=color if mismatch else "black",
                        linewidth=2, label=f"Reference ({controller.upper()})" if mismatch else "Reference")
                if mismatch:
                    notes.append("WARNING: controller references differ")
            outcome = "success" if _success(row) else "not successful"
            if not _ok(row):
                outcome = "execution error"
            if _boolean(row.get("fell_off_table")) is True:
                outcome += ", fell"
            ax.plot(actual[:, 0], actual[:, 1], color=color, linewidth=1.5,
                    label=f"{controller.upper()} ({outcome})")
            if not np.isfinite(actual).all():
                notes.append(f"{controller.upper()}: nonfinite samples shown as gaps")
        ax.set_title(f"{family.capitalize()} | seed {seed} | standard steel")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.25)
        if references:
            ax.legend(fontsize=8, loc="best")
        else:
            generation_failed = any("path generation failed" in note for note in notes)
            message = ("No reachable trajectory generated\nNo controller rollout available"
                       if generation_failed else "No usable rollout available")
            ax.text(0.5, 0.5, message, transform=ax.transAxes,
                    ha="center", va="center", color="#9b2626")
        if notes:
            ax.text(0, -0.19, "\n".join(notes), transform=ax.transAxes, va="top", fontsize=8)
    fig.suptitle("Desired versus actual trajectories across seeds 1, 2, and 3\n"
                 "Standard steel; PID, LQR, and MPC with EKF; failed generation shown explicitly")
    fig.tight_layout(rect=(0.01, 0.12, 0.99, 0.93), h_pad=5.0, w_pad=2.0)
    _save(fig, directory, "example_trajectories", notice)


def combined_seed_examples(root: Path, rows: list[dict]) -> None:
    """Write one standard-steel XY overlay per path family across seeds/controllers."""
    from matplotlib.lines import Line2D

    root = Path(root).resolve()
    directory = root / "report"
    directory.mkdir(parents=True, exist_ok=True)
    selected, _, _ = _select(rows)
    palettes = ("Blues", "Oranges", "Greens")
    levels = (0.48, 0.68, 0.9)
    reference_colors = ("#999999", "#666666", "#222222")
    for family in ("bezier", "line"):
        fig, ax = plt.subplots(figsize=(11, 8))
        references: dict[int, np.ndarray] = {}
        missing: list[str] = []
        for seed in (1, 2, 3):
            for controller, palette in zip(CONTROLLERS, palettes):
                candidates = [r for r in selected if r["traj_class"] == family
                              and r["controller"] == controller and r["seed"] == seed
                              and r["variant"] == "steel"]
                row = candidates[0] if candidates else None
                if row is None or not _ok(row):
                    reason = str(row.get("error", "execution error")) if row else "trial absent"
                    reason = "path generation failed" if "trajectory" in reason.lower() else reason
                    missing.append(f"Seed {seed}, {controller.upper()}: {reason}")
                    continue
                try:
                    reference, actual = _load_xy(root, row)
                    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
                        raise ValueError("nonfinite coordinates")
                except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
                    missing.append(f"Seed {seed}, {controller.upper()}: {exc}")
                    continue

                if seed not in references:
                    references[seed] = reference
                    ax.plot(reference[:, 0], reference[:, 1], linestyle="--",
                            color=reference_colors[seed - 1], linewidth=1.8,
                            label=f"Reference, seed {seed}", zorder=2)
                elif (references[seed].shape != reference.shape
                      or not np.allclose(references[seed], reference, rtol=0, atol=1e-10)):
                    missing.append(f"Seed {seed}, {controller.upper()}: reference differs")
                    ax.plot(reference[:, 0], reference[:, 1], ":", color="#cc3333", linewidth=1.2)

                color = plt.get_cmap(palette)(levels[seed - 1])
                ax.plot(actual[:, 0], actual[:, 1], color=color, linewidth=1.9,
                        label=f"{controller.upper()}, seed {seed}", zorder=3)
                if _boolean(row.get("fell_off_table")) is True:
                    ax.scatter(*actual[-1], marker="x", color=color, s=55, zorder=5)

        ax.set_title(f"{family.capitalize()} trajectories | standard steel (3 cm)\n"
                     "PID, LQR, and MPC with EKF; lighter to darker = seeds 1 to 3")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.1)
        ax.grid(alpha=0.25)
        if missing:
            ax.text(0.02, 0.98, "\n".join(missing), transform=ax.transAxes,
                    va="top", fontsize=9, color="#9b2626",
                    bbox=dict(facecolor="white", alpha=0.92, edgecolor="#dddddd"))
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.1),
                  ncol=4, fontsize=9, frameon=False)
        fig.tight_layout(rect=(0.02, 0.13, 0.98, 0.97))
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"example_trajectories_{family}.{extension}",
                        dpi=200, bbox_inches="tight")
        plt.close(fig)


def combined_seed_families(root: Path, rows: list[dict]) -> None:
    """Place the Bezier and line seed overlays side by side in one report figure."""
    from matplotlib.lines import Line2D

    root = Path(root).resolve()
    directory = root / "report"
    directory.mkdir(parents=True, exist_ok=True)
    selected, _, _ = _select(rows)
    palettes = ("Blues", "Oranges", "Greens")
    levels = (0.48, 0.68, 0.9)
    reference_colors = ("#999999", "#666666", "#222222")
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    legend_handles = []

    for ax, family in zip(axes, ("bezier", "line")):
        references: dict[int, np.ndarray] = {}
        missing: list[str] = []
        for seed in (1, 2, 3):
            for controller, palette in zip(CONTROLLERS, palettes):
                candidates = [r for r in selected if r["traj_class"] == family
                              and r["controller"] == controller and r["seed"] == seed
                              and r["variant"] == "steel"]
                row = candidates[0] if candidates else None
                if row is None or not _ok(row):
                    reason = str(row.get("error", "execution error")) if row else "trial absent"
                    reason = "path generation failed" if "trajectory" in reason.lower() else reason
                    missing.append(f"Seed {seed}, {controller.upper()}: {reason}")
                    continue
                try:
                    reference, actual = _load_xy(root, row)
                    if not np.isfinite(reference).all() or not np.isfinite(actual).all():
                        raise ValueError("nonfinite coordinates")
                except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
                    missing.append(f"Seed {seed}, {controller.upper()}: {exc}")
                    continue

                if seed not in references:
                    references[seed] = reference
                    ax.plot(reference[:, 0], reference[:, 1], linestyle="--",
                            color=reference_colors[seed - 1], linewidth=1.8,
                            label=f"Reference, seed {seed}", zorder=2)
                elif (references[seed].shape != reference.shape
                      or not np.allclose(references[seed], reference, rtol=0, atol=1e-10)):
                    missing.append(f"Seed {seed}, {controller.upper()}: reference differs")
                    ax.plot(reference[:, 0], reference[:, 1], ":", color="#cc3333", linewidth=1.2)

                color = plt.get_cmap(palette)(levels[seed - 1])
                ax.plot(actual[:, 0], actual[:, 1], color=color, linewidth=1.9,
                    label=f"{controller.upper()}, seed {seed}", zorder=3)
                if _boolean(row.get("fell_off_table")) is True:
                    ax.scatter(*actual[-1], marker="x", color=color, s=55, zorder=5)

        ax.set_title(family.capitalize())
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.1)
        ax.grid(alpha=0.25)
        if missing:
            ax.text(0.02, 0.98, "\n".join(missing), transform=ax.transAxes,
                    va="top", fontsize=9, color="#9b2626",
                    bbox=dict(facecolor="white", alpha=0.92, edgecolor="#dddddd"))

    fig.suptitle("Standard-steel cube trajectories (3 cm)", y=0.98, fontsize=18)
    fig.text(0.5, 0.92, "PID, LQR, and MPC with EKF | lighter to darker shades indicate seeds 1 to 3",
             ha="center", fontsize=12)
    legend_handles = [
        Line2D([0], [0], color=plt.get_cmap(palette)(levels[seed - 1]), linewidth=2.2,
               label=f"{controller.upper()}, seed {seed}")
        for controller, palette in zip(CONTROLLERS, palettes)
        for seed in (1, 2, 3)
    ]
    legend_handles.extend(
        Line2D([0], [0], color=reference_colors[seed - 1], linestyle="--", linewidth=1.8,
               label=f"Reference, seed {seed}")
        for seed in (1, 2, 3)
    )
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.035),
               ncol=4, fontsize=12, frameon=False)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.22, top=0.86, wspace=0.16)
    try:
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"example_trajectories_line_bezier.{extension}",
                        dpi=200, bbox_inches="tight")
    finally:
        plt.close(fig)


def material_trajectories(root: Path, rows: list[dict], *, by_size: bool = False,
                          mpc_only: bool = False) -> None:
    """Overlay seeds per material, or group all materials into one figure per size.

    Hue identifies the controller; light-to-dark shades identify seeds 1-3.
    Missing/error trials are disclosed rather than replaced by another variant.
    """
    from matplotlib.lines import Line2D

    root = Path(root).resolve()
    directory = root / "report"
    directory.mkdir(parents=True, exist_ok=True)
    selected, _, _ = _select(rows)
    controllers = ("mpc",) if mpc_only else CONTROLLERS
    palettes = ("Greens",) if mpc_only else ("Blues", "Oranges", "Greens")
    levels = (0.48, 0.68, 0.9)
    reference_colors = ("#aaaaaa", "#666666", "#111111")
    horizons = sorted({int(h) for row in selected if (h := _number(row.get("horizon_steps"))) is not None})
    horizon_label = f"MPC/LQR horizon = {', '.join(map(str, horizons))} steps; PID has no prediction horizon"
    materials = ("wood", "steel", "rubber", "ice")
    groups = (("small", "_small", "2"), ("standard", "", "3"), ("large", "_large", "4")) if by_size else [
        (material, "", "3") for material in materials]
    for group, suffix, centimetres in groups:
        panel_materials = materials if by_size else (group,)
        fig, axes = plt.subplots(len(panel_materials), 2,
                                 figsize=(18, 22) if by_size else (18, 9), squeeze=False)
        panels = [(axes[i, j], material, family)
                  for i, material in enumerate(panel_materials)
                  for j, family in enumerate(("bezier", "line"))]
        for ax, material, family in panels:
            variant = material + suffix
            missing = []
            start_labelled = goal_labelled = False
            for seed in (1, 2, 3):
                reference = None
                for controller, palette in zip(controllers, palettes):
                    candidates = [r for r in selected if r["variant"] == variant
                                  and r["traj_class"] == family and r["seed"] == seed
                                  and r["controller"] == controller]
                    row = candidates[0] if candidates else None
                    if row is None or not _ok(row):
                        reason = str(row.get("error", "execution error")) if row else "trial absent"
                        if "trajectory" in reason.lower():
                            reason = "path generation failed"
                        missing.append((seed, controller.upper(), reason))
                        continue
                    try:
                        ref, actual = _load_xy(root, row)
                        if not np.isfinite(ref).all() or not np.isfinite(actual).all():
                            raise ValueError("nonfinite coordinates")
                    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
                        missing.append((seed, controller.upper(), str(exc)))
                        continue
                    if reference is None:
                        reference = ref
                        ax.plot(ref[:, 0], ref[:, 1], linestyle="--", linewidth=2,
                                color=reference_colors[seed - 1], zorder=5)
                        ax.scatter(*ref[0], marker="o", s=28, facecolors="white",
                                   edgecolors="black", zorder=6,
                                   label="Reference start" if not start_labelled else "_nolegend_")
                        ax.scatter(*ref[-1], marker="*", s=95, color="black", zorder=6,
                                   label="Reference goal" if not goal_labelled else "_nolegend_")
                        start_labelled = goal_labelled = True
                    elif reference.shape != ref.shape or not np.allclose(reference, ref, rtol=0, atol=1e-10):
                        missing.append((seed, controller.upper(), "WARNING: reference differs"))
                        ax.plot(ref[:, 0], ref[:, 1], ":", color="red", linewidth=1)
                    color = plt.get_cmap(palette)(levels[seed - 1])
                    ax.plot(actual[:, 0], actual[:, 1], color=color, linewidth=1.8,
                            alpha=0.95, zorder=3)
                    if _boolean(row.get("fell_off_table")) is True:
                        ax.scatter(*actual[-1], marker="x", color=color, s=55, zorder=6)
            ax.set_title(f"{material.capitalize()} | {family.capitalize()} | seeds 1, 2, 3", fontsize=14)
            ax.set_xlabel("x [m]")
            ax.set_ylabel("y [m]")
            ax.set_aspect("equal", adjustable="datalim")
            ax.margins(0.12)
            ax.grid(alpha=0.25)
            notes = []
            for seed in (1, 2, 3):
                errors = [(c, reason) for s, c, reason in missing if s == seed]
                if len(errors) == len(controllers) and len({reason for _, reason in errors}) == 1:
                    notes.append(f"Seed {seed}: {errors[0][1]} ({', '.join(c.upper() for c in controllers)})")
                else:
                    notes.extend(f"Seed {seed}, {c}: {reason}" for c, reason in errors)
            if notes:
                ax.text(0.02, 0.98, "\n".join(notes), transform=ax.transAxes,
                        va="top", fontsize=9, color="#9b2626",
                        bbox=dict(facecolor="white", alpha=0.9, edgecolor="#dddddd"))
        handles = [Line2D([0], [0], color=plt.get_cmap(palette)(levels[seed - 1]),
                          linewidth=2.5, label=f"{controller.upper()} — seed {seed}")
                   for controller, palette in zip(controllers, palettes) for seed in (1, 2, 3)]
        handles.extend(Line2D([0], [0], color=reference_colors[seed - 1], linestyle="--",
                              linewidth=2, label=f"Reference — seed {seed}") for seed in (1, 2, 3))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.035 if by_size else 0.065),
               ncol=2 if mpc_only else 4, fontsize=10, frameon=False)
        title = f"{group.capitalize()} cubes — {centimetres} cm — all materials" if by_size else f"{group.capitalize()} — standard 3-cm cube"
        controller_label = "MPC only" if mpc_only else "PID, LQR, MPC"
        fig.suptitle(f"{title}\n"
                     f"{controller_label} with EKF | light to dark = seeds 1 to 3\n{horizon_label}", fontsize=16)
        fig.text(0.5, 0.015 if by_size else 0.025,
                 "Dashed = reference; solid = actual; circles = reference starts; stars = goals; x = detected fall. "
                 "All available outcomes shown; no averaging or seed replacement.",
                 ha="center", fontsize=9)
        fig.tight_layout(rect=(0.01, 0.10, 0.99, 0.95) if by_size else (0.01, 0.23, 0.99, 0.91),
                 w_pad=3, h_pad=3)
        try:
            for extension in ("png", "pdf"):
                stem = f"trajectories_size_{group}" if by_size else f"trajectories_{group}"
                if mpc_only:
                    stem += "_mpc"
                fig.savefig(directory / f"{stem}.{extension}", dpi=200)
        finally:
            plt.close(fig)


def generate_report(root: Path, rows: list[dict]) -> None:
    """Write comparison, example and material figures plus CSVs under ``root/report``.

    Metric means exclude execution errors and nonfinite/missing metrics. Task
    success uses all recorded planned trials as its denominator (errors count
    as unsuccessful); missing trials are disclosed rather than imputed. True
    mass labels are observed values, never estimates derived from variant names.
    Unknown statuses are treated as execution errors. Duplicate input rows stay
    in trials.csv but do not inflate coverage or any aggregate statistic.
    """
    root = Path(root).resolve()
    directory = root / "report"
    directory.mkdir(parents=True, exist_ok=True)
    raw = [dict(row) for row in rows]
    selected, duplicates, excluded = _select(raw)
    summary = _summary(selected)
    coverage = "; ".join(
        f"{family} {sum(r['traj_class'] == family for r in selected)}/{36 if family == 'base' else 108}"
        for family in FAMILIES)
    incomplete = len(selected) != 252
    notice = ("INCOMPLETE COVERAGE: " if incomplete else "Complete planned coverage: ") + coverage
    horizons = sorted({int(h) for row in selected if (h := _number(row.get("horizon_steps"))) is not None})
    if horizons:
        notice += f" | MPC/LQR prediction horizon: {', '.join(map(str, horizons))} steps; PID has no prediction horizon"
    if duplicates or excluded:
        notice += f" | aggregate exclusions: {duplicates} duplicates, {excluded} off-plan/invalid rows"
    fields = list(TRIAL_FIELDS)
    fields.extend(sorted({key for row in raw for key in row} - set(fields)))
    _write_csv(directory / "trials.csv", raw, fields)
    _write_csv(directory / "summary.csv", summary, list(summary[0]))
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        _comparison(directory, selected, summary, notice)
        _heatmap(directory, selected, notice)
        _examples(directory, root, selected, notice)
        combined_seed_families(root, selected)
        material_trajectories(root, selected)
        material_trajectories(root, selected, by_size=True)
        material_trajectories(root, selected, by_size=True, mpc_only=True)