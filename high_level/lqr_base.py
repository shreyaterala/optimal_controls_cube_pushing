"""CasADi-based 5-state finite-horizon LTV-LQR controller for planar cube pushing.

Drop-in replacement for ``BASE_policy`` (same state, control, implicit-Euler cube model,
and ``MPCSolution`` interface). Uses CasADi symbolic automatic differentiation
(``ca.jacobian`` + implicit function theorem) to linearize the implicit-Euler dynamics
along the N-step reference window and evaluates the N-step backward Riccati recursion
inside a compiled ``ca.Function``.
"""

import time

import casadi as ca
import numpy as np

from high_level.loss import closest_index
from high_level.mpc_base import MPCSolution


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


class LQR_policy:
    """CasADi 5-state LTV-LQR trajectory tracker on a point-mass cube with Coulomb friction."""

    def __init__(
        self,
        model,
        goal_trajectory,
        mass,
        friction,
        dt=1.0 / 15.0,
        N=20,
        accel_max=None,
        speed_max=None,
        omega_max=0.8,
        cone_angle=np.deg2rad(40.0),
        Q=np.diag([1.0e4, 1.0e4]),
        Qv=np.diag([1.0e2, 1.0e2]),
        Qtheta=10.0,
        Qf=np.diag([5.0e4, 5.0e4]),
        R=(1.0e-4, 5.0e-2),
        anchor="path",
        max_lag=0.5,
        friction_eps=2.0e-3,
    ):
        if goal_trajectory is None:
            raise ValueError("Goal trajectory is not set.")
        if anchor not in ("path", "time"):
            raise ValueError("anchor must be 'path' or 'time'.")
        if mass <= 0 or friction <= 0:
            raise ValueError("mass and friction estimates must be positive.")

        self.goal_trajectory = goal_trajectory
        self.dt = float(dt)
        self.N = int(N)
        self.nx, self.nu = 5, 2
        self.anchor = anchor
        self.max_lag = float(max_lag)
        self.gravity = float(np.linalg.norm(model.opt.gravity))
        self.mass = float(mass)
        self.friction = float(friction)
        self.accel_max = accel_max
        peak_speed = float(np.linalg.norm(goal_trajectory.vel, axis=1).max())
        self.speed_max = 1.5 * peak_speed if speed_max is None else float(speed_max)
        self.omega_max = float(omega_max)
        self.cone_angle = float(cone_angle)
        self.friction_eps = float(friction_eps)

        self.Q_stage = np.zeros((5, 5), dtype=float)
        self.Q_stage[:2, :2] = np.asarray(Q, dtype=float)
        self.Q_stage[2:4, 2:4] = np.asarray(Qv, dtype=float)
        self.Q_stage[4, 4] = float(Qtheta)

        self.Q_term = self.Q_stage.copy()
        self.Q_term[:2, :2] = np.asarray(Qf, dtype=float)
        self.R = np.diag([float(R[0]), float(R[1])])

        self._build_casadi()
        self.reset()

    def _build_casadi(self):
        """Build CasADi symbolic functions for implicit-Euler AD linearization, Riccati, and rollout."""
        dt, g, eps, N = self.dt, self.gravity, self.friction_eps, self.N

        # 1. Implicit-Euler residual g(x_{k+1}, x_k, u_k, mu) = 0 and AD Jacobians
        x_k = ca.SX.sym("x_k", 5)
        x_next = ca.SX.sym("x_next", 5)
        u_k = ca.SX.sym("u_k", 2)
        mu_s = ca.SX.sym("mu")

        p_k, v_k, th_k = x_k[:2], x_k[2:4], x_k[4]
        p_next, v_next, th_next = x_next[:2], x_next[2:4], x_next[4]
        a_k, om_k = u_k[0], u_k[1]

        push = a_k * ca.vertcat(ca.cos(th_k), ca.sin(th_k))
        fric = mu_s * g * v_next / ca.sqrt(ca.sumsqr(v_next) + eps**2)
        res = ca.vertcat(
            p_next - p_k - dt * v_next,
            v_next - v_k - dt * (push - fric),
            th_next - th_k - dt * om_k,
        )
        # Implicit function theorem: A_d = -(dg/dx_{k+1})^{-1} (dg/dx_k), B_d = -(dg/dx_{k+1})^{-1} (dg/du_k)
        dg_dxnext = ca.jacobian(res, x_next)
        A_d = -ca.solve(dg_dxnext, ca.jacobian(res, x_k))
        B_d = -ca.solve(dg_dxnext, ca.jacobian(res, u_k))
        self._linearize_fn = ca.Function("linearize_step", [x_k, x_next, u_k, mu_s], [A_d, B_d])

        # 2. Unrolled N-step backward Riccati recursion as a single CasADi Function
        X_ref = ca.SX.sym("X_ref", 5, N + 1)
        U_ref = ca.SX.sym("U_ref", 2, N)
        mu_p = ca.SX.sym("mu_p")

        Q_stage = ca.DM(self.Q_stage)
        Q_term = ca.DM(self.Q_term)
        R_mat = ca.DM(self.R)

        A_syms, B_syms = [], []
        for k in range(N):
            # Floor a_ref in linearization so heading stays controllable from rest
            a_lin = ca.fmax(U_ref[0, k], 0.25 * mu_p * g)
            u_lin = ca.vertcat(a_lin, U_ref[1, k])
            Ak, Bk = self._linearize_fn(X_ref[:, k], X_ref[:, k + 1], u_lin, mu_p)
            A_syms.append(Ak)
            B_syms.append(Bk)

        P = Q_term
        K_syms = [None] * N
        for k in range(N - 1, -1, -1):
            Ak, Bk = A_syms[k], B_syms[k]
            BtP = Bk.T @ P
            Kk = ca.solve(R_mat + BtP @ Bk, BtP @ Ak)
            K_syms[k] = Kk
            P = Q_stage + Ak.T @ P @ (Ak - Bk @ Kk)

        K_stacked = ca.vertcat(*K_syms)  # (2*N, 5)
        self._riccati_fn = ca.Function("lqr_riccati", [X_ref, U_ref, mu_p], [K_stacked])

        # 3. Implicit-Euler velocity step (4 unrolled Newton iterations) as a CasADi Function
        v_in = ca.SX.sym("v_in", 2)
        th_in = ca.SX.sym("th_in")
        a_in = ca.SX.sym("a_in")
        mu_v = ca.SX.sym("mu_v")

        rhs = v_in + dt * a_in * ca.vertcat(ca.cos(th_in), ca.sin(th_in))
        v_cur = rhs
        v_sym = ca.SX.sym("v_sym", 2)
        f_vel = v_sym + dt * mu_v * g * v_sym / ca.sqrt(ca.sumsqr(v_sym) + eps**2)
        jf_vel = ca.jacobian(f_vel, v_sym)
        vel_newton = ca.Function("vel_newton", [v_sym, mu_v], [f_vel, jf_vel])
        for _ in range(4):
            fv, jv = vel_newton(v_cur, mu_v)
            v_cur = v_cur - ca.solve(jv, fv - rhs)
        self._vel_step_fn = ca.Function("vel_step", [v_in, th_in, a_in, mu_v], [v_cur])

    def set_params(self, mass=None, friction=None):
        """Update the cube estimates; the next solve uses them immediately."""
        if mass is not None:
            self.mass = float(mass)
        if friction is not None:
            self.friction = float(friction)

    def reset(self):
        self._ref_index = 0

    def reference_window(self, cube_pos, t):
        """Reference states (N + 1, 4), headings (N + 1, 2) and anchor time."""
        traj = self.goal_trajectory
        if self.anchor == "path":
            window = int(round(1.0 / traj.dt))
            self._ref_index = closest_index(cube_pos, traj.pos, self._ref_index, window)
            t_ref = float(np.clip(traj.time[self._ref_index], t - self.max_lag, t))
        else:
            t_ref = t
        times = t_ref + self.dt * np.arange(self.N + 1)
        pos, vel = traj.sample(times)
        vel[times >= traj.duration] = 0.0
        headings = np.array([traj.heading(time) for time in times])
        return np.hstack((pos, vel)), headings, t_ref

    def at_goal(self, cube_pos, tol=2.0e-3):
        return bool(np.linalg.norm(self.goal_trajectory.goal - np.asarray(cube_pos)[:2]) < tol)

    def mpc_step(self, cube_pos, cube_vel, heading, t):
        """Compute CasADi LTV-LQR force, predicted velocity, and heading rate."""
        start = time.perf_counter()
        theta = float(np.arctan2(heading[1], heading[0]))
        x_now = np.array([*np.asarray(cube_pos, dtype=float)[:2], *np.asarray(cube_vel, dtype=float)[:2], theta])
        speed = float(np.linalg.norm(x_now[2:4]))
        if speed > 0.95 * self.speed_max:
            x_now[2:4] *= 0.95 * self.speed_max / speed

        reference, headings, t_ref = self.reference_window(x_now[:2], t)
        theta_ref = np.unwrap(np.arctan2(headings[:, 1], headings[:, 0]))
        theta_ref += 2.0 * np.pi * np.round((theta - theta_ref[0]) / (2.0 * np.pi))

        friction_accel = self.friction * self.gravity
        a_max = 3.0 * friction_accel if self.accel_max is None else float(self.accel_max)

        X_ref = np.vstack((reference.T, theta_ref))  # (5, N + 1)
        U_ref = np.zeros((2, self.N))
        for k in range(self.N):
            v_k = reference[k, 2:4]
            v_next_ref = reference[k + 1, 2:4]
            v_dot_ref = (v_next_ref - v_k) / self.dt
            s_ref = np.sqrt(float(v_next_ref[0] ** 2 + v_next_ref[1] ** 2) + self.friction_eps**2)
            e_ref = np.array([np.cos(theta_ref[k]), np.sin(theta_ref[k])])
            a_ff = float(np.clip(np.dot(v_dot_ref + friction_accel * v_next_ref / s_ref, e_ref), 0.0, a_max))
            omega_ff = float(np.clip((theta_ref[k + 1] - theta_ref[k]) / self.dt, -self.omega_max, self.omega_max))
            U_ref[:, k] = (a_ff, omega_ff)

        K_stacked = np.asarray(self._riccati_fn(X_ref, U_ref, self.friction), dtype=float)

        X_plan = np.zeros((self.N + 1, 5))
        U_plan = np.zeros((self.N, 2))
        X_plan[0] = x_now
        for k in range(self.N):
            K_k = K_stacked[2 * k : 2 * (k + 1), :]
            dx = X_plan[k] - X_ref[:, k]
            dx[4] = _wrap_angle(dx[4])
            u_raw = U_ref[:, k] - K_k @ dx
            a_k = float(np.clip(u_raw[0], 0.0, a_max))
            omega_k = float(np.clip(u_raw[1], -self.omega_max, self.omega_max))
            theta_next = X_plan[k, 4] + self.dt * omega_k
            theta_clamped = float(np.clip(theta_next, theta_ref[k + 1] - self.cone_angle, theta_ref[k + 1] + self.cone_angle))
            omega_k = float(np.clip((theta_clamped - X_plan[k, 4]) / self.dt, -self.omega_max, self.omega_max))

            U_plan[k] = (a_k, omega_k)
            v_next = np.asarray(self._vel_step_fn(X_plan[k, 2:4], X_plan[k, 4], a_k, self.friction), dtype=float).ravel()
            v_speed = float(np.linalg.norm(v_next))
            if v_speed > self.speed_max:
                v_next *= self.speed_max / v_speed
            X_plan[k + 1, :2] = X_plan[k, :2] + self.dt * v_next
            X_plan[k + 1, 2:4] = v_next
            X_plan[k + 1, 4] = X_plan[k, 4] + self.dt * omega_k

        solve_time = time.perf_counter() - start
        force = self.mass * U_plan[0, 0] * np.array([np.cos(theta), np.sin(theta), 0.0])
        return MPCSolution(
            force=force,
            velocity=np.array([*X_plan[1, 2:4], 0.0]),
            heading_rate=float(U_plan[0, 1]),
            states=X_plan,
            controls=np.column_stack((self.mass * U_plan[:, 0], U_plan[:, 1])),
            reference=reference,
            ref_time=t_ref,
            solve_time=solve_time,
            success=True,
        )
