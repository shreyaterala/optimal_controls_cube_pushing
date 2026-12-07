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
    *METRICS, "task_success", "fell_off_table", "rollout_path",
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
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, families, title in zip(axes, (("bezier", "base"), ("line",)),
                                   ("Base / Bezier alias", "Line")):
        notes: list[str] = []
        references: list[np.ndarray] = []
        for controller, color in zip(CONTROLLERS, COLORS):
            candidates = [r for family in families for r in rows
                          if r["traj_class"] == family and r["controller"] == controller
                          and r["seed"] == 1 and r["variant"] == "steel"]
            loaded = None
            problems = []
            for row in candidates:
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
            notes.append(f"{controller.upper()}: source {row['traj_class']}, seed 1")
        ax.set_title(f"{title} | seed 1 | standard steel")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.25)
        if references:
            ax.legend(fontsize=8, loc="best")
        else:
            ax.text(0.5, 0.5, "No usable seed-1 steel rollouts", transform=ax.transAxes, ha="center")
        ax.text(0, -0.16, "\n".join(notes), transform=ax.transAxes, va="top", fontsize=8)
    fig.suptitle("Example trajectories (including failed trials when a rollout is available)")
    fig.tight_layout(rect=(0, 0.22, 1, 0.94))
    _save(fig, directory, "example_trajectories", notice)


def generate_report(root: Path, rows: list[dict]) -> None:
    """Write three PNG/PDF figure pairs and two CSVs under ``root/report``.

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