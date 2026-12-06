"""Classical non-adaptive PID baseline controller for planar cube pushing.

Drop-in counterpart to ``BASE_policy`` and ``LQR_policy`` (same ``mpc_step`` -> ``MPCSolution``
interface). Computes a 2D force vector directly from position, integral, and velocity tracking
errors without using an explicit physics model of mass or friction, projects the force onto the
unilateral push heading, and steers the heading within the pusher cone.
"""

import time

import numpy as np

from high_level.loss import closest_index
from high_level.mpc_base import MPCSolution


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class PID_policy:
    """Non-adaptive 2D PID force + proportional heading baseline for cube pushing."""

    def __init__(
        self,
        model,
        goal_trajectory,
        mass=0.05,
        friction=0.2,
        dt=1.0 / 30.0,
        kp=40.0,
        ki=60.0,
        kd=4.0,
        k_theta=4.0,
        force_max=3.0,
        integral_max=0.05,
        omega_max=0.8,
        cone_angle=np.deg2rad(40.0),
        anchor="path",
        max_lag=0.5,
    ):
        if goal_trajectory is None:
            raise ValueError("Goal trajectory is not set.")
        if anchor not in ("path", "time"):
            raise ValueError("anchor must be 'path' or 'time'.")

        self.goal_trajectory = goal_trajectory
        self.dt = float(dt)
        self.gravity = float(np.linalg.norm(model.opt.gravity))
        self.mass = float(mass)
        self.friction = float(friction)
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.k_theta = float(k_theta)
        self.force_max = float(force_max)
        self.integral_max = float(integral_max)
        self.omega_max = float(omega_max)
        self.cone_angle = float(cone_angle)
        self.anchor = anchor
        self.max_lag = float(max_lag)
        self.reset()

    def set_params(self, mass=None, friction=None):
        """Record estimates for logging; PID control gains remain non-adaptive."""
        if mass is not None:
            self.mass = float(mass)
        if friction is not None:
            self.friction = float(friction)

    def reset(self):
        self._ref_index = 0
        self._integral_error = np.zeros(2, dtype=float)
        self._last_time = None

    def _reference_point(self, cube_pos, t):
        traj = self.goal_trajectory
        if self.anchor == "path":
            window = int(round(1.0 / traj.dt))
            self._ref_index = closest_index(cube_pos, traj.pos, self._ref_index, window)
            t_ref = float(np.clip(traj.time[self._ref_index], t - self.max_lag, t))
        else:
            t_ref = float(t)
        t_look = min(t_ref + self.dt, traj.duration)
        pos_ref, vel_ref = traj.sample(t_look)
        if t_look >= traj.duration:
            vel_ref = np.zeros(2, dtype=float)
        heading_ref = traj.heading(t_look)
        return pos_ref, vel_ref, heading_ref, t_ref

    def at_goal(self, cube_pos, tol=2.0e-3):
        return bool(np.linalg.norm(self.goal_trajectory.goal - np.asarray(cube_pos)[:2]) < tol)

    def mpc_step(self, cube_pos, cube_vel, heading, t):
        """Compute PID pushing force, reference velocity, and heading turn rate."""
        start = time.perf_counter()
        p_now = np.asarray(cube_pos, dtype=float)[:2]
        v_now = np.asarray(cube_vel, dtype=float)[:2]
        theta = float(np.arctan2(heading[1], heading[0]))
        e_theta = np.array([np.cos(theta), np.sin(theta)])

        dt = self.dt if self._last_time is None else max(float(t - self._last_time), 1e-4)
        self._last_time = float(t)

        pos_ref, vel_ref, heading_ref, t_ref = self._reference_point(p_now, t)
        theta_ref = float(np.arctan2(heading_ref[1], heading_ref[0]))

        e_p = pos_ref - p_now
        e_v = vel_ref - v_now

        f_raw = self.kp * e_p + self.ki * self._integral_error + self.kd * e_v
        f_proj = float(np.dot(f_raw, e_theta))
        f_mag = float(np.clip(f_proj, 0.0, self.force_max))

        # Anti-windup: integrate position error when not saturated
        if 0.0 < f_proj < self.force_max or np.dot(e_p, self._integral_error) < 0.0:
            self._integral_error += e_p * dt
            i_norm = float(np.linalg.norm(self._integral_error))
            if i_norm > self.integral_max:
                self._integral_error *= self.integral_max / i_norm

        # Steer heading toward desired force direction, clamped to the pusher cone
        if np.linalg.norm(f_raw) > 1e-3:
            desired_dir = float(np.arctan2(f_raw[1], f_raw[0]))
        else:
            desired_dir = theta_ref
        cone_offset = float(np.clip(_wrap_angle(desired_dir - theta_ref), -self.cone_angle, self.cone_angle))
        theta_des = theta_ref + cone_offset
        omega = float(np.clip(self.k_theta * _wrap_angle(theta_des - theta), -self.omega_max, self.omega_max))

        solve_time = time.perf_counter() - start
        force = f_mag * np.array([e_theta[0], e_theta[1], 0.0])
        state_row = np.array([[p_now[0], p_now[1], v_now[0], v_now[1], theta]])
        ref_row = np.array([[pos_ref[0], pos_ref[1], vel_ref[0], vel_ref[1]]])
        return MPCSolution(
            force=force,
            velocity=np.array([vel_ref[0], vel_ref[1], 0.0]),
            heading_rate=omega,
            states=state_row,
            controls=np.array([[f_mag, omega]]),
            reference=ref_row,
            ref_time=t_ref,
            solve_time=solve_time,
            success=True,
        )
