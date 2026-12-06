"""Extended Kalman Filter (EKF) observer for planar cube position and velocity.

Estimates x = [px, py, vx, vy]^T from noisy 2D position measurements (e.g. webcam/ArUco)
and noisy contact-force measurements (e.g. FSR) using the implicit-Euler Coulomb-friction
cube dynamics shared with ``BASE_policy`` and ``LQR_policy``.
"""

import numpy as np


class CubeEKF:
    """4-state EKF for a sliding cube under measured force and smoothed Coulomb friction."""

    def __init__(
        self,
        init_pos_xy,
        init_vel_xy=(0.0, 0.0),
        mass: float = 0.05,
        friction: float = 0.2,
        gravity: float = 9.81,
        pos_noise_std: float = 0.003,
        force_noise_std: float = 0.15,
        process_pos_std: float = 5.0e-4,
        process_vel_std: float = 0.03,
        friction_eps: float = 2.0e-3,
    ):
        self.x = np.array(
            [float(init_pos_xy[0]), float(init_pos_xy[1]), float(init_vel_xy[0]), float(init_vel_xy[1])],
            dtype=float,
        )
        self.mass = max(float(mass), 1e-4)
        self.friction = max(float(friction), 1e-4)
        self.gravity = float(gravity)
        self.friction_eps = float(friction_eps)

        p_std = max(float(pos_noise_std), 1e-4)
        self.R = (p_std**2) * np.eye(2)
        self.force_noise_std = float(force_noise_std)
        self.Q_base = np.diag([process_pos_std**2, process_pos_std**2, process_vel_std**2, process_vel_std**2])
        self.P = np.diag([p_std**2, p_std**2, 0.05**2, 0.05**2])
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    def set_params(self, mass=None, friction=None) -> None:
        if mass is not None:
            self.mass = max(float(mass), 1e-4)
        if friction is not None:
            self.friction = max(float(friction), 1e-4)

    def _implicit_vel_step(self, v, force_xy, dt):
        """Solve v_next + dt * mu * g * v_next / sqrt(|v_next|^2 + eps^2) = v + (dt / m) * F."""
        mu_g = self.friction * self.gravity
        eps = self.friction_eps
        rhs = v + (dt / self.mass) * force_xy
        v_next = rhs.copy()
        for _ in range(4):
            s = np.sqrt(float(v_next[0] ** 2 + v_next[1] ** 2) + eps**2)
            res = v_next + dt * mu_g * v_next / s - rhs
            jac = np.eye(2) + (dt * mu_g / s) * (np.eye(2) - np.outer(v_next, v_next) / (s**2))
            v_next -= np.linalg.solve(jac, res)
        s = np.sqrt(float(v_next[0] ** 2 + v_next[1] ** 2) + eps**2)
        j_fric = (mu_g / s) * (np.eye(2) - np.outer(v_next, v_next) / (s**2))
        m_inv = np.linalg.inv(np.eye(2) + dt * j_fric)
        return v_next, m_inv

    def predict(self, force_xy, dt: float) -> np.ndarray:
        """Propagate state and covariance forward by ``dt`` under measured 2D contact force."""
        f_xy = np.asarray(force_xy, dtype=float)[:2]
        v_next, m_inv = self._implicit_vel_step(self.x[2:4], f_xy, dt)
        p_next = self.x[:2] + dt * v_next
        self.x = np.concatenate((p_next, v_next))

        F = np.eye(4)
        F[:2, 2:4] = dt * m_inv
        F[2:4, 2:4] = m_inv

        # Account for force-sensor noise propagating through (dt / m) * M
        sigma_a = self.force_noise_std / self.mass
        G = np.vstack(((dt**2) * m_inv, dt * m_inv))
        Q = self.Q_base + (sigma_a**2) * (G @ G.T)
        self.P = F @ self.P @ F.T + Q
        return self.x.copy()

    def update(self, pos_meas_xy) -> np.ndarray:
        """Fuse a noisy 2D position measurement using the Joseph-form covariance update."""
        z = np.asarray(pos_meas_xy, dtype=float)[:2]
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(4) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x.copy()

    def state(self, z: float = 0.015) -> tuple[np.ndarray, np.ndarray]:
        """Return (pos_3d, vel_6d) matching ``ResolvedRateController.get_object_state``."""
        pos = np.array([self.x[0], self.x[1], float(z)], dtype=float)
        vel = np.array([self.x[2], self.x[3], 0.0, 0.0, 0.0, 0.0], dtype=float)
        return pos, vel
