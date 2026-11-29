"""Tracking errors between the cube and the reference trajectory.

These run on numbers (NumPy), outside the optimizer: the MPC uses ``closest_index`` to anchor its
reference window on the path, and the rollout is scored with ``cross_track_error``.
"""

import numpy as np


def closest_index(x_cur, gt_traj, start=0, window=None):
    """Index of the reference point closest to ``x_cur``.

    Searching only ``gt_traj[start : start + window]`` keeps the progress along the path monotonic,
    also when the path passes close to itself.
    """
    stop = len(gt_traj) if window is None else min(len(gt_traj), start + window)
    dists = np.linalg.norm(gt_traj[start:stop] - x_cur, axis=-1)
    return start + int(np.argmin(dists))


def closest_point(x_cur, gt_traj):
    """The reference point closest to ``x_cur``."""
    return gt_traj[closest_index(x_cur, gt_traj)]


def cross_track_error(x, gt_traj):
    """Distance from each point of ``x`` (T, 2) to the reference path (K, 2), as a polyline."""
    x = np.atleast_2d(x)
    a, b = gt_traj[:-1], gt_traj[1:]
    ab = b - a
    denom = np.maximum((ab**2).sum(axis=1), 1e-12)
    u = np.clip(((x[:, None, :] - a) * ab).sum(axis=2) / denom, 0.0, 1.0)
    proj = a + u[..., None] * ab
    return np.linalg.norm(x[:, None, :] - proj, axis=2).min(axis=1)


def mse_loss(x_cur, gt_traj):
    """Mean squared distance to the closest reference point."""
    return float(np.mean((x_cur - closest_point(x_cur, gt_traj)) ** 2))
