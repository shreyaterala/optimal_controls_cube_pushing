"""Closed loop: trajectory generator -> MPC (force on the cube) -> resolved-rate controller -> MuJoCo.

Each control step (30 Hz):
  1. measure the cube state and the gripper-on-cube contact force,
  2. the MPC plans from that state and returns the force to apply, the cube velocity it predicts
     and the rate at which the push direction should turn,
  3. the gripper pad is kept behind the cube on the push line,
  4. ``ResolvedRateController`` turns (force, predicted velocity, contact point) into joint targets,
  5. the physics advances one control period,
  6. optionally, the mass and friction used by the MPC are refitted to the measured response.

Run ``python main.py --cube steel --seed 0`` (add ``--estimate --mass 0.05 --friction 0.2`` to start
from wrong parameters and estimate them online).
"""

import argparse
import os
import warnings
from pathlib import Path

# os.environ.setdefault("MUJOCO_GL", "egl")          # headless rendering; the viewer is not used here
warnings.filterwarnings("ignore", message="Attaching a spec with an empty prefix")

import mujoco
import numpy as np

from force_controller import ResolvedRateController
from high_level.ekf import CubeEKF
from high_level.estimator import ParameterEstimator
from high_level.loss import cross_track_error
from high_level.lqr_base import LQR_policy
from high_level.mpc_base import BASE_policy
from high_level.pid_base import PID_policy
from high_level.trajectory_library import TrajectoryGenerator
from tabletop_env.env import CUBE_VARIANTS, JOINTS, make_push_env
from archive.testing import _move_to_home

ARM_JOINTS = JOINTS[:-1]                         # the five arm joints; the last one is the gripper jaw

_SCENES = {}


def init_scene(cube=None, seed=None, rebuild=False):
    """Reset the push scene and return (robot_env, world, model, data).

    cube: one of CUBE_VARIANTS (or None to randomly select one).
    seed: fixes the randomized cube placement and joint noise.
    rebuild: close and recreate the env (needed after editing env.py or the XML).
    """
    if cube is None:
        cube = str(np.random.default_rng().choice(sorted(CUBE_VARIANTS)))
    if rebuild and cube in _SCENES:
        _SCENES.pop(cube).close()
    if cube not in _SCENES:
        _SCENES[cube] = make_push_env(n_envs=1, variants=[cube])[f"so101_push_{cube}"][0]
    robot_env = _SCENES[cube].envs[0].unwrapped
    robot_env.reset(seed=seed)
    world = robot_env._ensure_world()
    _move_to_home(world, robot_env.initial_joints)   # let the arm settle at HOME
    return robot_env, world, world.model, world.data


def close_scenes():
    """Release every renderer. Only needed at the end of the session."""
    for vec_env in _SCENES.values():
        vec_env.close()
    _SCENES.clear()


class ContactSensor:
    """Force the robot applies to the cube, summed over their MuJoCo contacts (world frame)."""

    def __init__(self, model, data, cube_geom="cube_geom", robot_root="base"):
        self.model, self.data = model, data
        self.cube_geom = model.geom(cube_geom).id
        root = model.body(robot_root).id
        self.robot_geoms = np.flatnonzero(model.body_rootid[model.geom_bodyid] == model.body_rootid[root])

    def force(self):
        """Return (force on the cube [N], whether the robot touches the cube)."""
        total, touching = np.zeros(3), False
        wrench = np.zeros(6)
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.geom1 == self.cube_geom and contact.geom2 in self.robot_geoms:
                sign = -1.0                              # the wrench acts on geom2, here the robot
            elif contact.geom2 == self.cube_geom and contact.geom1 in self.robot_geoms:
                sign = 1.0
            else:
                continue
            touching = True
            mujoco.mj_contactForce(self.model, self.data, index, wrench)
            total += sign * contact.frame.reshape(3, 3).T @ wrench[:3]
        return total, touching

    def step(self, nstep):
        """Advance the physics ``nstep`` steps; return the mean force and the fraction of steps in contact.

        The contact is stiff and the cube light, so within one control period the pad and the cube
        separate and meet again several times. A single sample is either zero or a spike; the mean
        over the period is the force that actually accelerates the cube.
        """
        mean, contact = np.zeros(3), 0.0
        for _ in range(nstep):
            mujoco.mj_step(self.model, self.data)
            force, touching = self.force()
            mean += force / nstep
            contact += touching / nstep
        return mean, contact


def random_trajectory(generator, data, rng):
    """A random reachable reference that starts square to one of the cube's side faces.

    The pusher is a flat pad. Starting along a face normal puts the pad flat on that face, which keeps
    the cube from spinning; pushed on a corner it slides off sideways.
    """
    rotation = data.body("cube").xmat.reshape(3, 3)
    normals = [sign * rotation[:2, axis] / np.linalg.norm(rotation[:2, axis]) for axis in (0, 1) for sign in (1, -1)]
    for index in rng.permutation(4):
        try:
            return generator.generate_trajectory(heading=normals[index], rng_key=rng)
        except RuntimeError:
            continue
    raise RuntimeError("No reachable trajectory from any face of the cube.")


def approach_cube(world, controller, sensor, generator, direction, frames=None, camera="front"):
    """Bring the gripper behind the cube on the push line and advance until the pad touches the cube.

    The arm is driven by the low-level controller the whole way (no teleporting), so the cube is at
    rest and unpenetrated when the push starts. Returns the cube centre minus the gripper site along
    ``direction`` at first contact.
    """
    model, data = world.model, world.data
    control_dt = model.opt.timestep * world.substeps

    def cube_pos():
        return controller.get_object_state("cube")[0]

    def step_towards(target):
        controller.step(np.zeros(3), dt=control_dt, position_reference=target,
                        motion_direction=normal, track_position_reference=True)
        _, contact = sensor.step(world.substeps)
        if frames is not None:
            frames.append(world.render(camera))
        return contact > 0

    controller.reset()
    targets, normal = generator.approach_poses(cube_pos()[:2], direction)
    for target, tolerance in zip(targets, (0.004, 0.002)):         # above and behind the cube, then down
        for _ in range(int(6.0 / control_dt)):
            step_towards(target)
            if np.linalg.norm(target - data.site_xpos[controller.site_id]) < tolerance:
                break
        else:
            raise TimeoutError(f"Gripper did not reach {np.round(target, 3)} within 6 s.")

    # Creep forward until the pad touches the cube.
    target = targets[-1].copy()
    for _ in range(int(2.0 * generator.approach_back / 0.01 / control_dt)):
        target += 0.01 * control_dt * normal
        if step_towards(target):
            return float(normal @ (cube_pos() - data.site_xpos[controller.site_id]))
    raise RuntimeError("The gripper did not make contact with the cube.")


def main(
    cube=None,
    seed=0,
    mass=None,                # the MPC's estimate of the cube mass [kg]; None: the true value
    friction=None,            # the MPC's estimate of the sliding friction; None: the true value
    estimate=False,           # refine the MPC's mass and friction online from the measured push force
    traj_class="base",
    settle_time=1.0,          # seconds the loop keeps running after the reference ends
    goal_tolerance=1.0e-3,    # the push ends when the cube is this close to the goal line [m]
    force_filter=0.3,         # low-pass factor of the contact-force measurement (1: no filtering)
    force_gain=0.005,         # low-level admittance [m/s per N]
    position_gain=8.0,        # low-level gain that keeps the pad centred behind the cube [1/s]
    track=False,              # low level also holds the gripper on the contact point along the push line
    gripper_open=1.4,         # jaw opening [rad]: the cube is pushed with the flat pad of the fixed jaw
    standoff=-0.006,          # cube centre minus gripper site along the push line, pad on the cube [m]
    push_height=0.012,        # height of the gripper site above the table while pushing [m]
    camera="front",
    record=True,
    explore_end=0.45,         # fraction of path for fixed-window exploration (when stop_on_converge=False)
    explore_amp=0.5,          # speed modulation amplitude (< 1.0)
    explore_cycles=2.0,       # modulation cycles over the exploration window
    stop_on_converge=True,    # when estimating, modulate speed online until mass & friction converge
    converge_tol=0.02,        # relative change tolerance for parameter convergence
    converge_patience=10,     # consecutive steps within converge_tol before stopping exploration
    policy="mpc",             # high-level controller: "mpc" (NMPC), "lqr" (5-state LTV-LQR), or "pid"
    horizon_steps=20,          # prediction horizon in control steps for MPC/LQR; unused by PID
    pos_noise=0.003,          # std dev [m] of Gaussian ArUco/webcam XY position noise (~3 mm at 640x480, 0.45 m)
    force_noise=0.15,         # std dev [N] of Gaussian force noise from SO-101 STS3215 torque error (~0.04 Nm / 0.27 m)
    use_ekf=True,             # run CubeEKF observer on noisy position/force measurements
):
    """Push the cube along a random reference with the MPC; return (rollout dict, frames)."""
    if cube is None:
        cube = str(np.random.default_rng().choice(sorted(CUBE_VARIANTS)))
    print(f"Selected cube variant: {cube}")
    robot_env, world, model, data = init_scene(cube, seed=seed)
    control_dt = model.opt.timestep * world.substeps
    mass = CUBE_VARIANTS[cube]["mass"] if mass is None else mass
    friction = CUBE_VARIANTS[cube]["friction"][0] if friction is None else friction

    # Open the jaw so that the fixed jaw's pad is the pusher, and let it settle.
    data.ctrl[model.actuator("gripper").id] = gripper_open
    mujoco.mj_step(model, data, nstep=int(0.5 / model.opt.timestep))

    # Reference for the cube, from where it is now to a random reachable goal.
    online_explore = bool(estimate and stop_on_converge)
    generator = TrajectoryGenerator(traj_class=traj_class, model=model, data=data, num_points=20,
                                    num_trials=25, tol=1e-3, dt=control_dt, standoff=standoff,
                                    push_height=push_height,
                                    explore_range=(0.05, float(explore_end)),
                                    explore_amp=0.0 if online_explore else float(explore_amp),
                                    explore_cycles=float(explore_cycles))
    trajectory = random_trajectory(generator, data, np.random.default_rng(seed))
    world.set_path(trajectory.pos)

    controller = ResolvedRateController(
        model,
        data,
        joint_names=ARM_JOINTS,
        site_name="gripperframe",
        force_gain=force_gain,
        damping=0.01,
        position_gain=position_gain,
        max_cartesian_speed=0.08,
        max_joint_speed=1.5,
    )
    sensor = ContactSensor(model, data)
    frames = [world.render(camera)] if record else []

    # Low level first: get behind the cube, facing along the start of the path, and touch it.
    direction = trajectory.heading(0.0)
    offset = approach_cube(world, controller, sensor, generator, direction, frames if record else None, camera)

    if policy == "mpc":
        mpc = BASE_policy(model, trajectory, mass=mass, friction=friction, N=horizon_steps)
    elif policy == "lqr":
        mpc = LQR_policy(model, trajectory, mass=mass, friction=friction, N=horizon_steps)
    elif policy == "pid":
        mpc = PID_policy(model, trajectory, mass=mass, friction=friction)
    else:
        raise ValueError(f"Unknown policy {policy!r}; expected 'mpc', 'lqr', or 'pid'.")
    estimator = ParameterEstimator(mass, friction, control_dt, gravity=mpc.gravity) if estimate else None
    cube_qadr = model.jnt_qposadr[model.body("cube").jntadr[0]]
    cube_pos0, _ = controller.get_object_state("cube")
    noise_rng = np.random.default_rng(None if seed is None else seed + 1000)
    ekf = (
        CubeEKF(
            cube_pos0[:2],
            mass=mass,
            friction=friction,
            gravity=mpc.gravity,
            pos_noise_std=pos_noise,
            force_noise_std=force_noise,
        )
        if use_ekf
        else None
    )

    keys = ("time", "force_cmd", "force_meas", "vel_pred", "direction", "q_cmd", "q", "ee_pos", "cube_pos",
            "cube_quat", "cube_vel", "obs_pos", "ref_pos", "ref_time", "contact", "solve_time", "solved",
            "mass_est", "friction_est")
    log = {key: [] for key in keys}
    force_meas, raw_force, noisy_force, contact = np.zeros(3), np.zeros(3), np.zeros(3), 0.0
    prev_obs_pos, prev_obs_vel = cube_pos0.copy(), np.zeros(6)
    goal_heading = trajectory.heading(trajectory.duration)
    done = False
    t_start = data.time
    t_ref = 0.0
    excitation_gain = 1.0 if online_explore else 0.0
    converged = not online_explore
    stable_steps = 0
    min_samples = estimator.segment * 3 if estimator is not None else 0
    prev_m, prev_mu = mpc.mass, mpc.friction

    n_steps = int(np.ceil((trajectory.duration + settle_time) / control_dt))
    for step_idx in range(n_steps):
        t = data.time - t_start
        true_pos, true_vel = controller.get_object_state("cube")
        meas_pos_xy = true_pos[:2] + (noise_rng.normal(0.0, pos_noise, size=2) if pos_noise > 0.0 else 0.0)

        if ekf is not None:
            if step_idx > 0:
                ekf.predict(noisy_force[:2], control_dt)
            ekf.update(meas_pos_xy)
            obs_pos, obs_vel = ekf.state(z=true_pos[2])
        else:
            obs_pos = np.array([meas_pos_xy[0], meas_pos_xy[1], true_pos[2]], dtype=float)
            if step_idx > 0:
                v_fd = (obs_pos[:2] - prev_obs_pos[:2]) / control_dt
                obs_vel = np.array([v_fd[0], v_fd[1], 0.0, 0.0, 0.0, 0.0], dtype=float)
            else:
                obs_vel = np.zeros(6, dtype=float)

        # Estimator: compare the observed cube response over the previous step with the measured force.
        if estimator is not None and step_idx > 0 and not done:
            estimator.add(prev_obs_vel, obs_vel, obs_pos - prev_obs_pos, noisy_force)
            if estimator.update():
                mpc.set_params(mass=estimator.mass, friction=estimator.friction)
                if ekf is not None:
                    ekf.set_params(mass=estimator.mass, friction=estimator.friction)

        force_meas += force_filter * (noisy_force - force_meas)
        # A pusher cannot bring the cube back: the push is over once the cube passes the goal line.
        done = done or float((obs_pos[:2] - trajectory.goal) @ goal_heading) > -goal_tolerance

        if online_explore and not converged and len(estimator._steps) >= min_samples:
            rel_dm = abs(mpc.mass - prev_m) / max(prev_m, 1e-6)
            rel_dmu = abs(mpc.friction - prev_mu) / max(prev_mu, 1e-6)
            if rel_dm < converge_tol and rel_dmu < converge_tol and estimator.residual < estimator.threshold:
                stable_steps += 1
                if stable_steps >= converge_patience:
                    converged = True
            else:
                stable_steps = 0
            prev_m, prev_mu = mpc.mass, mpc.friction
        if converged and excitation_gain > 0.0:
            excitation_gain = max(0.0, excitation_gain - control_dt / 0.3)

        if online_explore:
            rate = 1.0 + excitation_gain * explore_amp * np.sin(2.0 * np.pi * explore_cycles * min(t / max(trajectory.duration, 1e-6), 1.0))
            t_ref = min(t_ref + control_dt * rate, trajectory.duration)
        else:
            t_ref = t

        # High level: plan the force on the cube and how the push direction should turn.
        plan = mpc.mpc_step(obs_pos, obs_vel, direction, t_ref)
        if done:
            plan.force[:], plan.velocity[:], plan.heading_rate = 0.0, 0.0, 0.0
        turn = plan.heading_rate * control_dt
        direction = np.array([np.cos(turn) * direction[0] - np.sin(turn) * direction[1],
                              np.sin(turn) * direction[0] + np.cos(turn) * direction[1]])
        normal = np.array([direction[0], direction[1], 0.0])
        contact_point = np.array([obs_pos[0], obs_pos[1], generator.push_height]) - offset * normal

        # Low level: v = v_pred + k_F (F_des - F_meas) along the push line, position hold across it.
        q_cmd = controller.step(
            plan.force,
            dt=control_dt,
            position_reference=contact_point,
            motion_direction=normal,
            predicted_velocity=plan.velocity,
            track_position_reference=track,
            measured_force=(force_meas @ normal) * normal,
        )
        raw_force, contact = sensor.step(world.substeps)
        noisy_force = raw_force + (
            np.array([*noise_rng.normal(0.0, force_noise, size=2), 0.0]) if force_noise > 0.0 else 0.0
        )
        prev_obs_pos, prev_obs_vel = obs_pos.copy(), obs_vel.copy()

        log["time"].append(t)
        log["force_cmd"].append(plan.force)
        log["force_meas"].append(noisy_force)
        log["vel_pred"].append(plan.velocity)
        log["direction"].append(normal)
        log["q_cmd"].append(q_cmd)
        log["q"].append(data.qpos[controller.qpos_ids].copy())
        log["ee_pos"].append(data.site_xpos[controller.site_id].copy())
        log["cube_pos"].append(data.qpos[cube_qadr : cube_qadr + 3].copy())
        log["cube_quat"].append(data.qpos[cube_qadr + 3 : cube_qadr + 7].copy())
        log["cube_vel"].append(true_vel)
        log["obs_pos"].append(obs_pos)
        log["ref_pos"].append(trajectory.sample(t)[0])
        log["ref_time"].append(plan.ref_time)
        log["contact"].append(contact)
        log["solve_time"].append(plan.solve_time)
        log["solved"].append(plan.success)
        log["mass_est"].append(mpc.mass)
        log["friction_est"].append(mpc.friction)
        if record:
            frames.append(world.render(camera))

    rollout = {key: np.asarray(value) for key, value in log.items()}
    rollout["trajectory_time"] = trajectory.time
    rollout["trajectory_pos"] = trajectory.pos
    rollout["trajectory_vel"] = trajectory.vel
    rollout["cube_pos0"] = cube_pos0
    rollout["control_dt"] = control_dt
    rollout["controller_horizon_steps"] = int(mpc.N) if hasattr(mpc, "N") else -1
    rollout["cube"] = cube
    rollout["mass_true"] = CUBE_VARIANTS[cube]["mass"]
    rollout["friction_true"] = CUBE_VARIANTS[cube]["friction"][0]
    rollout["cross_track_error"] = cross_track_error(rollout["cube_pos"][:, :2], trajectory.pos)
    rollout["goal_error"] = float(np.linalg.norm(rollout["cube_pos"][-1, :2] - trajectory.goal))
    return rollout, frames


def summarize(rollout):
    error = rollout["cross_track_error"] * 1e3
    m_est = float(rollout["mass_est"][-1])
    m_true = float(rollout["mass_true"])
    m_err = m_est - m_true
    m_rel = abs(m_err) / max(m_true, 1e-9) * 100.0
    mu_est = float(rollout["friction_est"][-1])
    mu_true = float(rollout["friction_true"])
    mu_err = mu_est - mu_true
    mu_rel = abs(mu_err) / max(mu_true, 1e-9) * 100.0
    return (f"path error mean {error.mean():.1f} mm, max {error.max():.1f} mm | "
            f"goal error {rollout['goal_error'] * 1e3:.1f} mm | "
            f"contact {rollout['contact'].mean() * 100:.0f}% of the time | "
            f"MPC solve {np.median(rollout['solve_time']) * 1e3:.0f} ms median, "
            f"{rollout['solved'].mean() * 100:.0f}% converged | "
            f"model m {m_est:.4f} kg (true {m_true:.4f}, err {m_err:+.4f} kg / {m_rel:.1f}%), "
            f"mu {mu_est:.3f} (true {mu_true:.3f}, err {mu_err:+.3f} / {mu_rel:.1f}%), "
            f"mu*m {m_est * mu_est:.4f} (true {m_true * mu_true:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cube", default=None, choices=sorted(CUBE_VARIANTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mass", type=float, default=None, help="MPC mass estimate [kg] (default: true value)")
    parser.add_argument("--friction", type=float, default=None, help="MPC friction estimate (default: true value)")
    parser.add_argument("--estimate", action="store_true", help="estimate mass and friction online")
    parser.add_argument("--traj", default="bezier", choices=("base", "bezier", "line"))
    parser.add_argument("--controller", default="mpc", choices=("mpc", "lqr", "pid"), help="high-level controller")
    parser.add_argument("--horizon-steps", type=int, default=20, help="prediction horizon for MPC/LQR (PID has no horizon)")
    parser.add_argument("--explore-end", type=float, default=0.45, help="end of fixed exploration window in [0, 1]")
    parser.add_argument("--explore-amp", type=float, default=0.5, help="speed modulation amplitude (< 1.0)")
    parser.add_argument("--explore-cycles", type=float, default=2.0, help="accel/decel cycles during exploration")
    parser.add_argument("--no-stop-on-converge", action="store_true", help="use fixed explore-end window instead of stopping on convergence")
    parser.add_argument("--converge-tol", type=float, default=0.02, help="relative parameter change tolerance for convergence")
    parser.add_argument("--pos-noise", type=float, default=0.003, help="Gaussian std dev [m] for ArUco/webcam XY position noise")
    parser.add_argument("--force-noise", type=float, default=0.15, help="Gaussian std dev [N] for force noise from SO-101 STS3215 torque error")
    parser.add_argument("--no-ekf", action="store_true", help="disable the CubeEKF observer and use raw finite differences")
    parser.add_argument("--out", type=Path, default=Path("rollouts"))
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    try:
        rollout, frames = main(cube=args.cube, seed=args.seed, mass=args.mass, friction=args.friction,
                               estimate=args.estimate,
                               traj_class=args.traj, record=not args.no_video,
                               explore_end=args.explore_end, explore_amp=args.explore_amp,
                               explore_cycles=args.explore_cycles,
                               stop_on_converge=not args.no_stop_on_converge,
                               converge_tol=args.converge_tol,
                               policy=args.controller,
                               horizon_steps=args.horizon_steps,
                               pos_noise=args.pos_noise,
                               force_noise=args.force_noise,
                               use_ekf=not args.no_ekf)
    finally:
        close_scenes()
    print(summarize(rollout))
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.controller}_{rollout['cube']}_seed{args.seed}"
    np.savez(args.out / f"{stem}.npz", **rollout)
    if frames:
        import imageio

        imageio.mimwrite(args.out / f"{stem}.mp4", frames, fps=round(1 / rollout["control_dt"]))
    print(f"saved {args.out / stem}.npz" + ("" if args.no_video else " and .mp4"))
