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
from high_level.estimator import ParameterEstimator
from high_level.loss import cross_track_error
from high_level.mpc_base import BASE_policy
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
    generator = TrajectoryGenerator(traj_class=traj_class, model=model, data=data, num_points=20,
                                    num_trials=25, tol=1e-3, dt=control_dt, standoff=standoff,
                                    push_height=push_height)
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

    mpc = BASE_policy(model, trajectory, mass=mass, friction=friction)
    estimator = ParameterEstimator(mass, friction, control_dt, gravity=mpc.gravity) if estimate else None
    cube_qadr = model.jnt_qposadr[model.body("cube").jntadr[0]]
    cube_pos0, _ = controller.get_object_state("cube")

    keys = ("time", "force_cmd", "force_meas", "vel_pred", "direction", "q_cmd", "q", "ee_pos", "cube_pos",
            "cube_quat", "cube_vel", "ref_pos", "ref_time", "contact", "solve_time", "solved",
            "mass_est", "friction_est")
    log = {key: [] for key in keys}
    force_meas, raw_force, contact = np.zeros(3), np.zeros(3), 0.0
    goal_heading = trajectory.heading(trajectory.duration)
    done = False
    t_start = data.time

    n_steps = int(np.ceil((trajectory.duration + settle_time) / control_dt))
    for _ in range(n_steps):
        t = data.time - t_start
        cube_pos, cube_vel = controller.get_object_state("cube")
        force_meas += force_filter * (raw_force - force_meas)
        # A pusher cannot bring the cube back: the push is over once the cube passes the goal line.
        done = done or float((cube_pos[:2] - trajectory.goal) @ goal_heading) > -goal_tolerance

        # High level: plan the force on the cube and how the push direction should turn.
        plan = mpc.mpc_step(cube_pos, cube_vel, direction, t)
        if done:
            plan.force[:], plan.velocity[:], plan.heading_rate = 0.0, 0.0, 0.0
        turn = plan.heading_rate * control_dt
        direction = np.array([np.cos(turn) * direction[0] - np.sin(turn) * direction[1],
                              np.sin(turn) * direction[0] + np.cos(turn) * direction[1]])
        normal = np.array([direction[0], direction[1], 0.0])
        contact_point = np.array([cube_pos[0], cube_pos[1], generator.push_height]) - offset * normal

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

        # Estimator: compare the cube's response over this step with what the model explains.
        if estimator is not None and not done:
            new_pos, new_vel = controller.get_object_state("cube")
            estimator.add(cube_vel, new_vel, new_pos - cube_pos, raw_force)
            if estimator.update():
                mpc.set_params(mass=estimator.mass, friction=estimator.friction)

        log["time"].append(t)
        log["force_cmd"].append(plan.force)
        log["force_meas"].append(raw_force)
        log["vel_pred"].append(plan.velocity)
        log["direction"].append(normal)
        log["q_cmd"].append(q_cmd)
        log["q"].append(data.qpos[controller.qpos_ids].copy())
        log["ee_pos"].append(data.site_xpos[controller.site_id].copy())
        log["cube_pos"].append(data.qpos[cube_qadr : cube_qadr + 3].copy())
        log["cube_quat"].append(data.qpos[cube_qadr + 3 : cube_qadr + 7].copy())
        log["cube_vel"].append(cube_vel)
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
    rollout["cube"] = cube
    rollout["mass_true"] = CUBE_VARIANTS[cube]["mass"]
    rollout["friction_true"] = CUBE_VARIANTS[cube]["friction"][0]
    rollout["cross_track_error"] = cross_track_error(rollout["cube_pos"][:, :2], trajectory.pos)
    rollout["goal_error"] = float(np.linalg.norm(rollout["cube_pos"][-1, :2] - trajectory.goal))
    return rollout, frames


def summarize(rollout):
    error = rollout["cross_track_error"] * 1e3
    return (f"path error mean {error.mean():.1f} mm, max {error.max():.1f} mm | "
            f"goal error {rollout['goal_error'] * 1e3:.1f} mm | "
            f"contact {rollout['contact'].mean() * 100:.0f}% of the time | "
            f"MPC solve {np.median(rollout['solve_time']) * 1e3:.0f} ms median, "
            f"{rollout['solved'].mean() * 100:.0f}% converged | "
            f"model m {rollout['mass_est'][-1]:.3f} kg, mu {rollout['friction_est'][-1]:.2f}, "
            f"mu*m {rollout['mass_est'][-1] * rollout['friction_est'][-1]:.4f} "
            f"(true {rollout['mass_true'] * rollout['friction_true']:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cube", default=None, choices=sorted(CUBE_VARIANTS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mass", type=float, default=None, help="MPC mass estimate [kg] (default: true value)")
    parser.add_argument("--friction", type=float, default=None, help="MPC friction estimate (default: true value)")
    parser.add_argument("--estimate", action="store_true", help="estimate mass and friction online")
    parser.add_argument("--traj", default="base", choices=("base", "bezier", "line"))
    parser.add_argument("--out", type=Path, default=Path("rollouts"))
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()

    try:
        rollout, frames = main(cube=args.cube, seed=args.seed, mass=args.mass, friction=args.friction,
                               estimate=args.estimate,
                               traj_class=args.traj, record=not args.no_video)
    finally:
        close_scenes()
    print(summarize(rollout))
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"mpc_{rollout['cube']}_seed{args.seed}"
    np.savez(args.out / f"{stem}.npz", **rollout)
    if frames:
        import imageio

        imageio.mimwrite(args.out / f"{stem}.mp4", frames, fps=round(1 / rollout["control_dt"]))
    print(f"saved {args.out / stem}.npz" + ("" if args.no_video else " and .mp4"))
