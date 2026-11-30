import mujoco
import mujoco.viewer
import numpy as np
from tabletop_env.env import CUBE_VARIANTS, make_push_env


def main(cube: str | None = None):
    if cube is None:
        cube = str(np.random.default_rng().choice(list(CUBE_VARIANTS)))
    print(f"Selected cube variant: {cube}")

    # Load the single-cube push scene with that cube.
    envs = make_push_env(
        n_envs=1,
        variants=[cube],
    )

    # Access the SO-101 environment
    vec_env = envs[f"so101_push_{cube}"][0]
    robot_env = vec_env.envs[0].unwrapped

    # Initialize the simulation and robot
    robot_env.reset()

    # Access the MuJoCo model and physics state
    world = robot_env._ensure_world()
    model = world.model
    data = world.data

    print("SO-101 simulation running!")
    print("Bodies:", model.nbody)
    print("Joints:", model.njnt)
    print("Actuators:", model.nu)

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            while viewer.is_running():
                mujoco.mj_step(model, data, nstep=world.substeps)
                viewer.sync()
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
