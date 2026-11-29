"""Baseline nonlinear MPC for pushing a cube along a reference trajectory.

The prediction model is the cube sliding on the table under the pusher's force; the arm is not in it.
The cube's mass and friction are estimates supplied by the caller, never read from the simulation:

    state    x = [px, py, vx, vy, theta]   cube centre and velocity, pusher heading
    control  u = [a, omega]                pushing force per unit mass along the heading, heading rate
    dynamics m * dv/dt = F * [cos(theta), sin(theta)] - mu * m * g * v / sqrt(|v|^2 + eps^2),   F = m * a
             dp/dt = v,   dtheta/dt = omega

The pusher sits behind the cube and pushes along its heading, so the force can only push (a >= 0)
and changes direction only as fast as the gripper can swing around the cube (|omega| <= omega_max).

The problem is transcribed by multiple shooting: states and controls are both decision variables and
the dynamics tie them together as equality constraints. Coulomb friction makes the model stiff (a
sliding cube stops within milliseconds), so the velocity update is implicit Euler.

Each call to ``mpc_step`` solves the problem from the measured cube state and returns the first
force of the plan, the cube velocity the plan predicts, and the whole plan for logging.
"""

import time
from dataclasses import dataclass

import casadi as ca
import numpy as np

from high_level.loss import closest_index


@dataclass
class MPCSolution:
    force: np.ndarray           # (3,) world-frame force to apply to the cube now [N]
    velocity: np.ndarray        # (3,) cube velocity the plan predicts one model step ahead [m/s]
    heading_rate: float         # rate at which the push direction should turn now [rad/s]
    states: np.ndarray          # (N + 1, 5) planned [px, py, vx, vy, theta]
    controls: np.ndarray        # (N, 2) planned [force magnitude in N, heading rate in rad/s]
    reference: np.ndarray       # (N + 1, 4) reference window the plan tracks
    ref_time: float             # time on the reference the window is anchored at [s]
    solve_time: float           # wall-clock seconds
    success: bool               # False: the solver did not converge and its last iterate was used


class BASE_policy:
    """Trajectory-tracking NMPC on a point-mass cube with Coulomb friction.

    model: the MuJoCo model; only gravity is read from it.
    goal_trajectory: a ``Trajectory`` (see ``trajectory_library``).
    mass, friction: estimates of the cube's mass [kg] and sliding friction coefficient. An online
        estimator refines them through ``set_params``.
    dt: model step [s]. The controller may run faster; only the first control of each plan is used.
    N: horizon length in model steps.
    accel_max: bound on the specific force F / m [m/s^2]; default 3x the friction deceleration.
    speed_max: bound on the planned cube speed [m/s]; default 1.5x the reference's peak speed.
    omega_max: bound on the heading rate [rad/s].
    cone_angle: the heading stays within this angle [rad] of the reference's direction of travel,
        which rules out plans that would need the pusher on the other side of the cube.
    Q, Qv: position [1/m^2] and velocity [1/(m/s)^2] tracking weights (2x2).
    Qf: terminal position weight (2x2).
    R: weights on [specific force, heading rate]; Rd: weight on the change of specific force.
    anchor: "path" re-anchors the reference window at the point of the path closest to the cube
        (path following: a late cube is not asked to catch up by more than ``max_lag`` seconds),
        "time" follows the clock.
    """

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
        Qf=np.diag([5.0e4, 5.0e4]),
        R=(1.0e-4, 5.0e-2),
        Rd=1.0e-3,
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
        self.Q, self.Qv, self.Qf = (np.asarray(w, dtype=float) for w in (Q, Qv, Qf))
        self.R, self.Rd = tuple(float(w) for w in R), float(Rd)
        self.friction_eps = float(friction_eps)
        self._build()
        self.reset()

    # ------------------------------------------------------------------ problem
    def _build(self):
        N, dt, g, eps = self.N, self.dt, self.gravity, self.friction_eps
        opti = ca.Opti()
        X = opti.variable(self.nx, N + 1)        # column k is the state at step k
        U = opti.variable(self.nu, N)            # [F/m in m/s^2 (well scaled for any cube), heading rate]
        x0 = opti.parameter(self.nx)
        ref = opti.parameter(4, N + 1)
        theta_ref = opti.parameter(N + 1)        # direction of travel of the reference, unwrapped
        a_prev = opti.parameter()
        mu = opti.parameter()
        a_max = opti.parameter()

        cost = 0
        opti.subject_to(X[:, 0] == x0)
        for k in range(N):
            p, v, theta = X[:2, k], X[2:4, k], X[4, k]
            p_next, v_next, theta_next = X[:2, k + 1], X[2:4, k + 1], X[4, k + 1]
            a, omega = U[0, k], U[1, k]
            push = a * ca.vertcat(ca.cos(theta), ca.sin(theta))
            friction = mu * g * v_next / ca.sqrt(ca.sumsqr(v_next) + eps**2)
            opti.subject_to(v_next == v + dt * (push - friction))
            opti.subject_to(p_next == p + dt * v_next)
            opti.subject_to(theta_next == theta + dt * omega)
            opti.subject_to(opti.bounded(0.0, a, a_max))
            opti.subject_to(opti.bounded(-self.omega_max, omega, self.omega_max))
            opti.subject_to(ca.sumsqr(v_next) <= self.speed_max**2)
            opti.subject_to(opti.bounded(-self.cone_angle, theta_next - theta_ref[k + 1], self.cone_angle))

            e_p = p_next - ref[:2, k + 1]
            e_v = v_next - ref[2:, k + 1]
            weight = self.Qf if k == N - 1 else self.Q
            d_a = a - (a_prev if k == 0 else U[0, k - 1])
            cost += e_p.T @ weight @ e_p + e_v.T @ self.Qv @ e_v
            cost += self.R[0] * a**2 + self.R[1] * omega**2 + self.Rd * d_a**2
        opti.minimize(cost)
        opti.solver(
            "ipopt",
            {"print_time": False, "error_on_fail": False},
            {"print_level": 0, "sb": "yes", "max_iter": 100, "tol": 1e-6, "acceptable_tol": 1e-4,
             "warm_start_init_point": "yes", "mu_init": 1e-3},
        )
        self.opti, self.X, self.U = opti, X, U
        self.p_x0, self.p_ref, self.p_theta_ref, self.p_a_prev = x0, ref, theta_ref, a_prev
        self.p_mu, self.p_a_max = mu, a_max

    def set_params(self, mass=None, friction=None):
        """Update the cube estimates; the next solve uses them (nothing is rebuilt)."""
        if mass is not None:
            self.mass = float(mass)
        if friction is not None:
            self.friction = float(friction)

    def reset(self):
        self._ref_index = 0
        self._a_prev = 0.0
        self._X_guess = None
        self._U_guess = None

    # ------------------------------------------------------------------ reference
    def reference_window(self, cube_pos, t):
        """Reference states (N + 1, 4), headings (N + 1, 2) and the reference time the window starts at."""
        traj = self.goal_trajectory
        if self.anchor == "path":
            # Closest point ahead of the previous anchor, searched over a short window so that the
            # progress is monotonic. The anchor never runs ahead of the clock and never falls more
            # than `max_lag` behind it: a cube that is stuck sees the reference move away and the
            # planned force grows until it moves.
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

    # ------------------------------------------------------------------ solve
    def mpc_step(self, cube_pos, cube_vel, heading, t):
        """Plan from the measured cube state and the current push direction.

        cube_pos, cube_vel: measured cube position and velocity (the first two components are used).
        heading: current push direction, a unit xy vector.
        t: seconds since the push started.
        """
        theta = float(np.arctan2(heading[1], heading[0]))
        x_now = np.array([*np.asarray(cube_pos, dtype=float)[:2], *np.asarray(cube_vel, dtype=float)[:2], theta])
        # The measured speed can exceed the planning bound (a bump); the plan starts from a feasible state.
        speed = np.linalg.norm(x_now[2:4])
        if speed > 0.95 * self.speed_max:
            x_now[2:4] *= 0.95 * self.speed_max / speed
        reference, headings, t_ref = self.reference_window(x_now[:2], t)
        # Reference direction as an angle, continuous along the horizon and on the same turn as theta.
        theta_ref = np.unwrap(np.arctan2(headings[:, 1], headings[:, 0]))
        theta_ref += 2 * np.pi * np.round((theta - theta_ref[0]) / (2 * np.pi))

        friction_accel = self.friction * self.gravity
        opti = self.opti
        opti.set_value(self.p_x0, x_now)
        opti.set_value(self.p_ref, reference.T)
        opti.set_value(self.p_theta_ref, theta_ref)
        opti.set_value(self.p_a_prev, self._a_prev)
        opti.set_value(self.p_mu, self.friction)
        opti.set_value(self.p_a_max, 3.0 * friction_accel if self.accel_max is None else self.accel_max)

        if self._X_guess is None:
            # Cold start: follow the reference with the force that balances friction.
            self._X_guess = np.vstack((reference.T, theta_ref))
            self._U_guess = np.vstack((np.full(self.N, friction_accel), np.diff(theta_ref) / self.dt))
        self._X_guess[:, 0] = x_now
        opti.set_initial(self.X, self._X_guess)
        opti.set_initial(self.U, self._U_guess)

        start = time.perf_counter()
        try:
            solution = opti.solve()
            X, U = solution.value(self.X), solution.value(self.U)
            success = bool(solution.stats()["success"])
        except RuntimeError:
            X, U = opti.debug.value(self.X), opti.debug.value(self.U)
            success = False
        solve_time = time.perf_counter() - start
        if not (np.all(np.isfinite(U)) and np.all(np.isfinite(X))):
            X, U, success = self._X_guess, self._U_guess, False
        U[0] = np.maximum(U[0], 0.0)

        # Warm start of the next solve: the plan shifted by one step.
        self._X_guess = np.hstack((X[:, 1:], X[:, -1:]))
        self._U_guess = np.hstack((U[:, 1:], U[:, -1:]))
        self._a_prev = float(U[0, 0])

        force = self.mass * U[0, 0] * np.array([np.cos(theta), np.sin(theta), 0.0])
        return MPCSolution(
            force=force,
            velocity=np.array([*X[2:4, 1], 0.0]),
            heading_rate=float(U[1, 0]),
            states=X.T.copy(),
            controls=np.column_stack((self.mass * U[0], U[1])),
            reference=reference,
            ref_time=t_ref,
            solve_time=solve_time,
            success=success,
        )
