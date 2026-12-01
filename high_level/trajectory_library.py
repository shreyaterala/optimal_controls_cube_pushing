"""Random reference trajectories for the cube, validated in the robot's configuration space.

The reference is a planar path for the cube centre. It starts at the cube's current position, ends at
a random goal on the table and is time-parameterized, so the MPC gets a position and a velocity
reference at every instant.

A path is accepted only if the robot can execute it: for every waypoint the pusher pose behind the cube
(gripper site on the push line, pad normal along the path tangent) is solved by inverse kinematics, and
the resulting joint configuration must reach the pose, respect the joint limits and be collision-free.
That is the configuration-space check: the path lives in task space, its feasibility in joint space.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


@dataclass
class Trajectory:
    """Time-parameterized planar reference for the cube centre, sampled every ``dt`` seconds."""

    time: np.ndarray        # (K,) seconds from the start of the push
    pos: np.ndarray         # (K, 2) cube centre xy in the world frame [m]
    vel: np.ndarray         # (K, 2) reference velocity [m/s]
    dt: float

    @property
    def duration(self) -> float:
        return float(self.time[-1])

    @property
    def start(self) -> np.ndarray:
        return self.pos[0]

    @property
    def goal(self) -> np.ndarray:
        return self.pos[-1]

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.pos, axis=0), axis=1).sum())

    def heading(self, t: float = 0.0) -> np.ndarray:
        """Unit tangent of the path at time ``t`` (the velocity is zero at both ends)."""
        index = int(np.clip(np.searchsorted(self.time, t), 0, len(self.time) - 2))
        ahead = self.pos[index + 1 :] - self.pos[index]
        dist = np.linalg.norm(ahead, axis=1)
        far = np.flatnonzero(dist > 1e-4)
        if len(far) == 0:                       # at the goal: look back instead
            back = self.pos[index] - self.pos[:index]
            dist = np.linalg.norm(back, axis=1)
            far = np.flatnonzero(dist > 1e-4)
            return back[far[-1]] / dist[far[-1]]
        return ahead[far[0]] / dist[far[0]]

    def sample(self, t) -> tuple[np.ndarray, np.ndarray]:
        """Reference position and velocity at times ``t``; held at the goal after the end."""
        t = np.clip(np.asarray(t, dtype=float), 0.0, self.time[-1])
        pos = np.stack([np.interp(t, self.time, self.pos[:, i]) for i in range(2)], axis=-1)
        vel = np.stack([np.interp(t, self.time, self.vel[:, i]) for i in range(2)], axis=-1)
        return pos, vel


class TrajectoryGenerator:
    """Sample random cube paths the SO-101 can push along.

    traj_class: "base" / "bezier" (a quartic Bezier that leaves the start along a given heading and
        bends towards a random goal) or "line" (a straight segment).
    model, data: the simulation. ``data`` is only read; all checks run on a private scratch copy.
    num_points: waypoints of the path that are checked in the configuration space.
    num_trials: candidate goals tried before giving up.
    tol: inverse-kinematics position tolerance and allowed penetration depth [m].
    dt: sampling period of the returned reference (the control period).
    speed: peak reference speed of the cube [m/s].
    standoff: cube centre minus gripper site along the push direction while pushing [m].
    push_height: height of the gripper site above the table while pushing [m].
    approach_back, approach_lift: the gripper first goes to a point ``approach_back`` further behind
        the cube and ``approach_lift`` above the push height, then descends; both poses are checked.
    """

    def __init__(
        self,
        traj_class,
        model,
        num_points,
        num_trials,
        tol,
        data=None,
        dt=1.0 / 30.0,
        speed=0.1, # 0.03
        standoff=0.03,
        push_height=0.02,
        approach_back=0.03,
        approach_lift=0.035,
        length_range=(0.08, 0.32), # 0.08, 0.16
        max_turn=np.deg2rad(50.0),
        min_radius=0.08,
        table_margin=0.05,
        joint_margin=np.deg2rad(3.0),
        joint_names=ARM_JOINTS,
        site_name="gripperframe",
        cube_body="cube",
    ):
        if traj_class not in ("base", "bezier", "line"):
            raise ValueError(f"Unknown traj_class {traj_class!r}; expected 'base', 'bezier' or 'line'.")
        self.traj_class = "bezier" if traj_class == "base" else traj_class
        self.model = model
        self.sim_data = data
        self.data = mujoco.MjData(model)                 # scratch copy for IK and collision checks
        self.num_points = int(num_points)
        self.num_trials = int(num_trials)
        self.tol = float(tol)
        self.dt = float(dt)
        self.speed = float(speed)
        self.standoff = float(standoff)
        self.push_height = float(push_height)
        self.approach_back = float(approach_back)
        self.approach_lift = float(approach_lift)
        self.length_range = length_range
        self.max_turn = float(max_turn)
        self.min_radius = float(min_radius)
        self.joint_margin = float(joint_margin)

        # A gripper frame is a site, not a body.
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        if self.site_id < 0:
            raise ValueError(f"Site {site_name!r} not found in the model.")
        self.cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cube_body)
        if self.cube_id < 0:
            raise ValueError(f"Body {cube_body!r} not found in the model.")
        joints = [model.joint(name) for name in joint_names]
        self.qpos_ids = np.array([joint.qposadr[0] for joint in joints])
        self.dof_ids = np.array([joint.dofadr[0] for joint in joints])
        self.limits = np.array([joint.range for joint in joints])
        self.cube_qadr = int(model.jnt_qposadr[model.body_jntadr[self.cube_id]])

        # Geoms of the arm: every body below the arm's root.
        arm_root = model.body_rootid[model.jnt_bodyid[joints[0].id]]
        self.arm_geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == arm_root)
        self.cube_geoms = np.flatnonzero(model.geom_bodyid == self.cube_id)

        # The cube must stay on the table top.
        table = model.geom("table")
        self.xy_low = table.pos[:2] - table.size[:2] + table_margin
        self.xy_high = table.pos[:2] + table.size[:2] - table_margin
        self.base_xy = model.body(arm_root).pos[:2].copy()

    # ------------------------------------------------------------------ configuration space
    def _sync(self):
        """Copy the simulation state into the scratch data (HOME pose of the model otherwise)."""
        if self.sim_data is not None:
            self.data.qpos[:] = self.sim_data.qpos
        else:
            mujoco.mj_resetData(self.model, self.data)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def solve_ik(self, target, normal, q_init, iterations=200, damping=1e-2):
        """Damped least-squares IK: site at ``target`` with its pad normal (site z-axis) along ``normal``.

        Position takes three task dimensions and the pad normal two, which uses the arm's five joints.
        Returns (q, position error, normal misalignment in rad).
        """
        model, data = self.model, self.data
        jac_pos = np.zeros((3, model.nv))
        jac_rot = np.zeros((3, model.nv))
        q = np.array(q_init, dtype=float)
        seed = np.eye(3)[np.argmin(np.abs(normal))]
        tangent_one = np.cross(normal, seed)
        tangent_one /= np.linalg.norm(tangent_one)
        tangent_two = np.cross(normal, tangent_one)
        basis = np.column_stack((tangent_one, tangent_two))
        for _ in range(iterations):
            data.qpos[self.qpos_ids] = q
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            pos_error = target - data.site_xpos[self.site_id]
            current = data.site_xmat[self.site_id].reshape(3, 3)[:, 2]
            rot_error = np.cross(current, normal)
            angle = np.arctan2(np.linalg.norm(rot_error), np.dot(current, normal))
            if np.linalg.norm(pos_error) < 0.2 * self.tol and angle < 1e-2:
                break
            mujoco.mj_jacSite(model, data, jac_pos, jac_rot, self.site_id)
            jacobian = np.vstack((jac_pos[:, self.dof_ids], basis.T @ jac_rot[:, self.dof_ids]))
            error = np.concatenate((pos_error, basis.T @ rot_error))
            step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping**2 * np.eye(5), error)
            q = np.clip(q + np.clip(step, -0.2, 0.2), self.limits[:, 0], self.limits[:, 1])
        data.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(model, data)
        pos_error = np.linalg.norm(target - data.site_xpos[self.site_id])
        current = data.site_xmat[self.site_id].reshape(3, 3)[:, 2]
        angle = np.arctan2(np.linalg.norm(np.cross(current, normal)), np.dot(current, normal))
        return q, float(pos_error), float(angle)

    def check_c_space(self, q, cube_xy=None):
        """True if the arm configuration ``q`` is inside the joint limits and collision-free.

        Contacts with the cube are ignored (touching it is the task), and so are contacts that do not
        involve the arm (the cube resting on the table). A contact counts as a collision only when it
        penetrates by more than ``tol``.
        """
        model, data = self.model, self.data
        if np.any(q < self.limits[:, 0] + self.joint_margin) or np.any(q > self.limits[:, 1] - self.joint_margin):
            return False
        data.qpos[self.qpos_ids] = q
        if cube_xy is not None:
            data.qpos[self.cube_qadr : self.cube_qadr + 2] = cube_xy
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        for contact in data.contact[: data.ncon]:
            geoms = (contact.geom1, contact.geom2)
            if not np.isin(geoms, self.arm_geoms).any() or np.isin(geoms, self.cube_geoms).any():
                continue
            if contact.dist < -self.tol:
                return False
        return True

    def pusher_pose(self, cube_xy, direction):
        """Gripper-site target and pad normal for pushing a cube at ``cube_xy`` along ``direction``."""
        normal = np.array([direction[0], direction[1], 0.0])
        target = np.array([cube_xy[0], cube_xy[1], self.push_height]) - self.standoff * normal
        return target, normal

    def approach_poses(self, cube_xy, direction):
        """Gripper-site targets that bring the pusher behind a cube: above and behind it, then down."""
        target, normal = self.pusher_pose(cube_xy, direction)
        low = target - self.approach_back * normal
        high = low + np.array([0.0, 0.0, self.approach_lift])
        return [high, low], normal

    def is_reachable(self, path):
        """Check the approach and every waypoint of a path (M, 2) in the configuration space."""
        if np.any(path < self.xy_low) or np.any(path > self.xy_high):
            return False
        tangents = np.gradient(path, axis=0)
        tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
        q = self.data.qpos[self.qpos_ids].copy()
        targets, normal = self.approach_poses(path[0], tangents[0])
        for target in targets:
            q, pos_error, angle = self.solve_ik(target, normal, q)
            if pos_error > self.tol or angle > np.deg2rad(5.0) or not self.check_c_space(q):
                return False
        for cube_xy, tangent in zip(path, tangents):
            target, normal = self.pusher_pose(cube_xy, tangent)
            q, pos_error, angle = self.solve_ik(target, normal, q)      # warm start: stay on one IK branch
            if pos_error > self.tol or angle > np.deg2rad(5.0):
                return False
            if not self.check_c_space(q, cube_xy):
                return False
        return True

    # ------------------------------------------------------------------ path sampling
    def _candidate(self, start, heading, rng, shrink):
        """One random path (M, 2) from ``start``; ``heading`` is the initial direction or None."""
        low, high = self.length_range
        distance = rng.uniform(low, low + shrink * (high - low))
        if heading is None:
            # Any direction, as long as the goal stays on the table; prefer pushing away from the base.
            outward = start - self.base_xy
            outward_angle = np.arctan2(outward[1], outward[0])
            angle = outward_angle + rng.uniform(-np.pi / 2, np.pi / 2)
            heading = np.array([np.cos(angle), np.sin(angle)])
        heading = heading / np.linalg.norm(heading)
        u = np.linspace(0.0, 1.0, max(self.num_points, 4))[:, None]
        if self.traj_class == "line":
            return start + u * distance * heading

        turn = rng.uniform(-self.max_turn, self.max_turn) * shrink
        cos, sin = np.cos(turn), np.sin(turn)
        to_goal = np.array([cos * heading[0] - sin * heading[1], sin * heading[0] + cos * heading[1]])
        goal = start + distance * to_goal
        # The path leaves along `heading` and arrives rotated by twice the chord angle (a circular-arc-like bend).
        cos2, sin2 = np.cos(2 * turn), np.sin(2 * turn)
        arrival = np.array([cos2 * heading[0] - sin2 * heading[1], sin2 * heading[0] + cos2 * heading[1]])
        p1 = start + distance / 4 * heading
        p3 = goal - distance / 4 * arrival
        p2 = 0.5 * (p1 + p3)
        return (
            (1 - u) ** 4 * start
            + 4 * (1 - u) ** 3 * u * p1
            + 6 * (1 - u) ** 2 * u**2 * p2
            + 4 * (1 - u) * u**3 * p3
            + u**4 * goal
        )

    @staticmethod
    def _min_radius(path):
        d1 = np.gradient(path, axis=0)
        d2 = np.gradient(d1, axis=0)
        curvature = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(
            np.linalg.norm(d1, axis=1) ** 3, 1e-12
        )
        return 1.0 / max(curvature.max(), 1e-9)

    def _time_parameterize(self, path):
        """Minimum-jerk motion along the path: rest to rest, peak speed ``self.speed``."""
        segments = np.linalg.norm(np.diff(path, axis=0), axis=1)
        arc = np.concatenate(([0.0], np.cumsum(segments)))
        length = arc[-1]
        duration = 1.875 * length / self.speed            # min-jerk peak speed is 1.875 L / T
        steps = int(np.ceil(duration / self.dt))
        time = np.arange(steps + 1) * self.dt
        tau = np.clip(time / duration, 0.0, 1.0)
        s = length * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
        s_dot = length / duration * (30 * tau**2 - 60 * tau**3 + 30 * tau**4)
        pos = np.stack([np.interp(s, arc, path[:, i]) for i in range(2)], axis=1)
        tangent = np.gradient(path, arc, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        direction = np.stack([np.interp(s, arc, tangent[:, i]) for i in range(2)], axis=1)
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        return Trajectory(time=time, pos=pos, vel=s_dot[:, None] * direction, dt=self.dt)

    def generate_trajectory(self, start=None, heading=None, rng_key=None):
        """Return a reachable random :class:`Trajectory` for the cube.

        start: cube xy at the start of the push; the cube's position in the simulation by default.
        heading: initial push direction (xy); random by default.
        rng_key: seed or ``numpy.random.Generator``; ``None`` draws a fresh trajectory each call.
        """
        rng = rng_key if isinstance(rng_key, np.random.Generator) else np.random.default_rng(rng_key)
        self._sync()
        if start is None:
            start = self.data.xpos[self.cube_id][:2]
        start = np.array(start, dtype=float)[:2]          # a copy, not a view into MuJoCo's buffer
        q_start = self.data.qpos[self.qpos_ids].copy()

        for trial in range(self.num_trials):
            # Later trials shorten and straighten the path, so a feasible one is found near the workspace edge.
            shrink = 1.0 - 0.7 * trial / max(self.num_trials - 1, 1)
            path = self._candidate(start, heading, rng, shrink)
            if self.traj_class == "bezier" and self._min_radius(path) < self.min_radius:
                continue
            self.data.qpos[self.qpos_ids] = q_start
            if self.is_reachable(path):
                return self._time_parameterize(path)
        raise RuntimeError(
            f"No reachable trajectory found from {np.round(start, 3)} in {self.num_trials} trials; "
            "the start is probably at the edge of the workspace."
        )
