"""Online estimate of the cube's mass and friction from how it responds to the measured push force.

The MPC's cube model, summed over a segment of ``n`` control steps (impulse = change of momentum):

    m * (v_end - v_start)  =  dt * sum(F_k)  -  c * g * dt * sum(v_hat_k),        c = mu * m

``F_k`` is the measured force of the gripper on the cube, averaged over step k, and ``v_hat_k`` the
cube's direction of motion in that step. Summing over a segment avoids differentiating the velocity:
only the velocity at the two ends of the segment enters, against the impulse accumulated in between.

The equation is linear in theta = [m, c]. Every segment in a sliding window contributes its x and y
components, and theta is the regularized least-squares solution

    minimize  sum ||dt*sum(F) - m*(v_end - v_start) - c*g*dt*sum(v_hat)||^2  +  lam * ||(theta - theta_prev) / theta_prev||^2

The fit runs only when the current estimates explain the window badly (relative residual above
``threshold``), so good estimates are left alone.

Identifiability: at steady sliding speed v_end = v_start, the mass column vanishes and the data only
determine c (the friction force c*g). The mass is determined by accelerations, which are brief here,
so expect c to converge quickly and the split into m and mu = c/m to stay close to the initial guess.
"""

from collections import deque

import numpy as np


class ParameterEstimator:
    """Sliding-window least squares for the cube's mass and friction coefficient.

    mass, friction: initial guesses.
    dt: control period [s].
    segment: number of control steps each momentum balance is summed over.
    window: number of control steps kept.
    threshold: relative residual of the window above which the estimates are refitted.
    regularization: weight that keeps the estimates near their previous values, relative to the data.
    min_speed: a step counts as sliding when the cube's mean speed over it exceeds this [m/s].
    max_change: largest factor by which one fit may change an estimate.
    """

    def __init__(self, mass, friction, dt, gravity=9.81, segment=6, window=60, threshold=0.15,
                 regularization=0.05, min_speed=5.0e-3, max_change=2.0):
        self.mass = float(mass)
        self.friction = float(friction)
        self.dt = float(dt)
        self.gravity = float(gravity)
        self.segment = int(segment)
        self.threshold = float(threshold)
        self.regularization = float(regularization)
        self.min_speed = float(min_speed)
        self.max_change = float(max_change)
        self._steps = deque(maxlen=int(window))
        self.residual = 0.0

    def add(self, vel_start, vel_end, displacement, force):
        """Record one control step.

        vel_start, vel_end: cube velocity (xy) at the start and at the end of the step.
        displacement: cube displacement (xy) over the step.
        force: measured gripper-on-cube force (xy), averaged over the step.
        """
        mean_velocity = np.asarray(displacement, dtype=float)[:2] / self.dt
        speed = np.linalg.norm(mean_velocity)
        sliding = speed > self.min_speed
        direction = mean_velocity / speed if sliding else np.zeros(2)
        self._steps.append((np.array(vel_start[:2], dtype=float), np.array(vel_end[:2], dtype=float),
                            direction, np.array(force[:2], dtype=float), sliding))

    def _regression(self):
        """Rows of A @ [m, c] = b: one momentum balance per segment, x and y components."""
        steps = list(self._steps)
        rows, rhs = [], []
        for start in range(0, len(steps) - self.segment + 1, self.segment):
            chunk = steps[start : start + self.segment]
            if not all(step[4] for step in chunk):
                continue                    # the cube stuck in this segment: friction is then only bounded
            dv = chunk[-1][1] - chunk[0][0]
            friction_impulse = self.gravity * self.dt * sum(step[2] for step in chunk)
            impulse = self.dt * sum(step[3] for step in chunk)
            rows.append(np.column_stack((dv, friction_impulse)))
            rhs.append(impulse)
        if len(rows) < 3:
            return None, None
        return np.vstack(rows), np.concatenate(rhs)

    def update(self):
        """Refit the estimates if they explain the recent data badly. Returns True when they changed."""
        A, b = self._regression()
        if A is None:
            return False
        theta = np.array([self.mass, self.mass * self.friction])
        scale = np.linalg.norm(b)
        if scale < 1e-9:
            return False
        self.residual = float(np.linalg.norm(A @ theta - b) / scale)
        if self.residual < self.threshold:
            return False

        # Regularized least squares in relative coordinates x = theta / theta_prev (well scaled).
        A_rel = A * theta
        lam = self.regularization * scale**2
        x = np.linalg.solve(A_rel.T @ A_rel + lam * np.eye(2), A_rel.T @ b + lam * np.ones(2))
        x = np.clip(x, 1.0 / self.max_change, self.max_change)
        mass, coupling = theta * x
        self.mass, self.friction = float(mass), float(coupling / mass)
        return True
