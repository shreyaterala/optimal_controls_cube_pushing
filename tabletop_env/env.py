# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""EnvHub environment: an SO-101 arm picking cubes on a MuJoCo tabletop.

The arm is MuJoCo Menagerie's ``robotstudio_so101`` (bundled in this repository, Apache-2.0),
attached at the scene's ``so101_mount`` site. Objects, lights, cameras and physics options live in
``so101_tabletop.xml``. Each reset restores the XML state and applies seeded offsets (``randomize``).

State and actions use the units of LeRobot's ``so101_follower`` with ``use_degrees=True``: degrees
for the arm joints and 0-100 for the gripper. Actions are absolute joint position targets at 30 fps.
The task is to put all four cubes in the green box: each step's reward is the fraction of cubes in
the box, the episode succeeds (and terminates) when all of them are in, and is truncated after
``episode_length`` steps.
"""

import xml.etree.ElementTree as ET  # nosec B405
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

REPO_ID = "lerobot/so101-tabletop-mujoco"
# Not resolved: in the Hugging Face cache, repository files are symlinks into blobs/ named by hash.
HERE = Path(__file__).absolute().parent
# Bundled from MuJoCo Menagerie at commit 0059d4335f8156206f63a35662313385f7ad6d74.
MENAGERIE_MODEL = "robotstudio_so101"
SCENE_FILE = "so101_tabletop.xml"
# One cube pushed onto a flat target; its physics come from CUBE_VARIANTS.
PUSH_SCENE_FILE = "so101_push.xml"
MOUNT_SITE = "so101_mount"
INSTRUCTION_TEXT = "instruction"
# The arm's 3D-printed parts: turquoise like the LeRobot kits instead of Menagerie's yellow.
# The motors stay dark.
ARM_COLOR = (0.30, 0.62, 0.68)

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
# Arm folded above the table, gripper half open, in the units of the observation and action.
HOME = (0.0, -60.0, 60.0, 35.0, 0.0, 0.0)
JOINT_NAMES = [f"{joint}.pos" for joint in JOINTS]

# How the LeRobot simulator server describes this environment (ignored in-process).
LEROBOT_SIM = {
    "fps": 30,
    "control_mode": "position",
    "semantics": "so101-joint-degrees-v1",
    "state_names": JOINT_NAMES,
    "action_names": JOINT_NAMES,
}
# Cube bodies the task tracks; each scene defines a subset (the tabletop four, the push scene one).
CUBE_BODIES = ("red_cube", "green_cube", "blue_cube", "yellow_cube", "cube")
# The geom and body whose size, mass, friction and material a cube variant sets.
CUBE_GEOM = "cube_geom"
CUBE_BODY = "cube"
# Base cube side length (3 cm) and sized variants, all smaller than the SO-101 jaw inner length (~4.84 cm).
DEFAULT_CUBE_SIZE = 0.03
CUBE_SIZES: dict[str, float] = {
    "small": 0.02,
    "": 0.03,
    "large": 0.04,
}
_BASE_CUBE_MATERIALS: dict[str, dict[str, Any]] = {
    "wood": {"mass": 0.016, "friction": (0.6, 0.01, 0.001), "material": "red_wood"},
    "steel": {"mass": 0.21, "friction": (0.4, 0.005, 0.0001), "material": "steel"},
    "rubber": {"mass": 0.03, "friction": (1.2, 0.03, 0.003), "material": "rubber"},
    "ice": {"mass": 0.025, "friction": (0.05, 0.001, 0.0001), "material": "ice"},
}
# Physical cube variants across materials and sizes: side length in m, volume-scaled mass in kg,
# friction as (sliding, torsional, rolling), and a material the scene defines.
# The cube geom's priority makes its friction set the table contact.
CUBE_VARIANTS: dict[str, dict[str, Any]] = {
    f"{mat}_{suffix}" if suffix else mat: {
        "size": size,
        "mass": round(props["mass"] * (size / DEFAULT_CUBE_SIZE) ** 3, 6),
        "friction": props["friction"],
        "material": props["material"],
    }
    for mat, props in _BASE_CUBE_MATERIALS.items()
    for suffix, size in CUBE_SIZES.items()
}
BOX_BODY = "box"
# A cube is in the box when its center is within the box's inner footprint (in the box frame) and
# below 6 cm: resting on the box floor or on another cube, not held above the box.
BOX_INNER_HALF = 0.045
IN_BOX_MAX_HEIGHT = 0.06


def repo_root() -> Path:
    """Directory holding the scene and the arm model.

    LeRobot's in-process loader downloads ``env.py`` alone, into ``snapshots/<commit>/`` of the Hub
    cache; fetch the rest of that same commit. A local checkout or a full snapshot needs nothing.
    """
    if (HERE / SCENE_FILE).is_file():
        return HERE
    from huggingface_hub import snapshot_download

    revision = HERE.name if HERE.parent.name == "snapshots" else None
    return Path(snapshot_download(REPO_ID, revision=revision))


def build_model(scene: Path, root: Path, cube: Mapping[str, Any] | None = None) -> mujoco.MjModel:
    """Compile the scene with the Menagerie arm attached at its mount site and the cube variant applied.

    The variant is set on the geom before compiling, so MuJoCo recomputes the cube's inertia from its mass.
    """
    spec = mujoco.MjSpec.from_file(str(scene))
    if cube is not None:
        unknown = set(cube) - {"size", "mass", "friction", "material"}
        if unknown:
            raise ValueError(f"Unknown cube keys {sorted(unknown)}; expected size, mass, friction, material")
        geom = spec.geom(CUBE_GEOM)
        if geom is None:
            raise ValueError(f"cube is set, but scene {scene.name} has no {CUBE_GEOM!r} geom")
        if "size" in cube:
            raw_size = cube["size"]
            if np.ndim(raw_size) == 0:
                half_size = [float(raw_size) / 2.0] * 3
            else:
                half_size = [float(value) / 2.0 for value in raw_size]
                if len(half_size) != 3:
                    raise ValueError(f"cube size must be a scalar or 3-element sequence, got {raw_size!r}")
            if any(h <= 0 for h in half_size):
                raise ValueError(f"cube size must be positive, got {raw_size!r}")
            geom.size = half_size
            cube_body = spec.body(CUBE_BODY)
            if cube_body is not None:
                cube_body.pos[2] = half_size[2]
        if "mass" in cube:
            geom.mass = float(cube["mass"])
        if "friction" in cube:
            geom.friction = [float(value) for value in cube["friction"]]
        if "material" in cube:
            if spec.material(cube["material"]) is None:
                raise ValueError(f"cube material {cube['material']!r} is not defined in {scene.name}")
            geom.material = cube["material"]
    arm = mujoco.MjSpec.from_file(str(root / MENAGERIE_MODEL / "so101.xml"))
    for material in arm.materials:
        if not material.name.startswith("sts3215"):
            material.rgba = [*ARM_COLOR, 1.0]
    # Attaching drops the arm's tuned physics options; keep them unless the scene sets its own.
    if ET.parse(scene).getroot().find("option") is None:  # nosec B314
        for name in dir(arm.option):
            if not name.startswith("_"):
                setattr(spec.option, name, getattr(arm.option, name))
    if spec.site(MOUNT_SITE) is not None:
        spec.attach(arm, site=MOUNT_SITE, prefix="")
    else:
        spec.attach(arm, frame=spec.worldbody.add_frame(), prefix="")
    return spec.compile()


@dataclass
class _BodyNoise:
    """Seeded offsets around one body's XML pose: free bodies move through qpos, static ones directly."""

    body: int
    qadr: int | None
    pos_range: np.ndarray
    yaw_range: float
    footprint: float


def _vector(cfg: Mapping, key: str) -> np.ndarray:
    value = np.asarray(cfg.get(key, (0.0, 0.0, 0.0)), dtype=np.float64)
    if value.shape != (3,):
        raise ValueError(f"randomize {key!r} must be three half-ranges (x, y, z), got {value.tolist()}")
    return value


class _World:
    """Compiled model, physics state, renderer and reset randomization of one SO-101 world."""

    def __init__(
        self,
        scene: Path,
        root: Path,
        fps: int,
        height: int,
        width: int,
        randomize: Mapping,
        camera_fovy: Mapping[str, float],
        cube: Mapping[str, Any] | None = None,
    ):
        self.model = build_model(scene, root, cube)
        # The control period must be a whole number of physics steps.
        self.substeps = max(1, round(1 / (fps * self.model.opt.timestep)))
        self.model.opt.timestep = 1 / (fps * self.substeps)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height, width)
        self.qadr = np.array([self.model.joint(name).qposadr[0] for name in JOINTS])
        self.cube_bodies = [
            body
            for body in (mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) for name in CUBE_BODIES)
            if body >= 0
        ]
        if not self.cube_bodies:
            raise ValueError(f"the task needs at least one of the bodies {CUBE_BODIES}")
        self.box_body = self._id(mujoco.mjtObj.mjOBJ_BODY, BOX_BODY, "the task")
        self.actuators = np.array([self.model.actuator(name).id for name in JOINTS])
        self.lo, self.hi = self.model.actuator_ctrlrange[self.actuators].T.copy()
        text = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXT, INSTRUCTION_TEXT)
        self.instruction = ""
        if text >= 0:
            start, size = self.model.text_adr[text], self.model.text_size[text]
            self.instruction = self.model.text_data[start : start + size - 1].decode()

        unknown = set(randomize) - {"joints", "bodies", "cameras"}
        if unknown:
            raise ValueError(f"Unknown randomize keys {sorted(unknown)}; expected joints, bodies, cameras")
        self.joint_noise = float(randomize.get("joints", 0.0))
        self.bodies = [self._body_noise(name, cfg) for name, cfg in (randomize.get("bodies") or {}).items()]
        self.cameras = {
            self._id(mujoco.mjtObj.mjOBJ_CAMERA, name, "randomize.cameras"): _vector(cfg, "pos")
            for name, cfg in (randomize.get("cameras") or {}).items()
        }
        for name, fovy in camera_fovy.items():
            self.model.cam_fovy[self._id(mujoco.mjtObj.mjOBJ_CAMERA, name, "camera_fovy")] = fovy
        self.body_pos0 = self.model.body_pos.copy()
        self.body_quat0 = self.model.body_quat.copy()
        self.cam_pos0 = self.model.cam_pos.copy()
        randomized = {noise.body for noise in self.bodies}
        # Free bodies left at their XML pose are still obstacles for the randomized ones.
        self.fixed_free = [
            body
            for body in range(1, self.model.nbody)
            if self._free_qadr(body) is not None and body not in randomized
        ]
        self.path_points: np.ndarray | None = None

    def _id(self, kind: mujoco.mjtObj, name: str, section: str) -> int:
        index = mujoco.mj_name2id(self.model, kind, name)
        if index < 0:
            raise ValueError(f"{section} names {name!r}, which this scene does not define")
        return index

    def _free_qadr(self, body: int) -> int | None:
        model = self.model
        if (
            model.body_jntnum[body] == 1
            and model.jnt_type[model.body_jntadr[body]] == mujoco.mjtJoint.mjJNT_FREE
        ):
            return int(model.jnt_qposadr[model.body_jntadr[body]])
        return None

    def _body_noise(self, name: str, cfg: Mapping) -> _BodyNoise:
        unknown = set(cfg) - {"pos", "yaw"}
        if unknown:
            raise ValueError(f"Unknown randomize keys {sorted(unknown)} for body {name!r}; expected pos, yaw")
        body = self._id(mujoco.mjtObj.mjOBJ_BODY, name, "randomize.bodies")
        qadr = self._free_qadr(body)
        if qadr is None and (self.model.body_jntnum[body] or self.model.body_parentid[body] != 0):
            raise ValueError(
                f"Randomized body {name!r} must have a freejoint or be a static child of the world"
            )
        return _BodyNoise(body, qadr, _vector(cfg, "pos"), float(cfg.get("yaw", 0.0)), self._footprint(body))

    def _footprint(self, body: int) -> float:
        """Radius of the body's footprint on the table, from its geoms' bounding boxes."""
        radius = 0.0
        for geom in np.flatnonzero(self.model.geom_bodyid == body):
            center, half = self.model.geom_aabb[geom, :3], self.model.geom_aabb[geom, 3:]
            corner = np.abs(self.model.geom_pos[geom, :2] + center[:2]) + half[:2]
            radius = max(radius, float(np.linalg.norm(corner)))
        return radius

    def _xy(self, body: int) -> np.ndarray:
        qadr = self._free_qadr(body)
        return self.data.qpos[qadr : qadr + 2] if qadr is not None else self.model.body_pos[body, :2]

    def reset(self, rng: np.random.Generator, initial_joints: np.ndarray) -> None:
        """Restore the XML state, then apply seeded joint, body and camera offsets."""
        self.path_points = None
        model, data = self.model, self.data
        model.body_pos[:], model.body_quat[:], model.cam_pos[:] = (
            self.body_pos0,
            self.body_quat0,
            self.cam_pos0,
        )
        mujoco.mj_resetData(model, data)
        joints = initial_joints + rng.uniform(-self.joint_noise, self.joint_noise, len(JOINTS))
        data.qpos[self.qadr] = self.to_ctrl(joints)
        data.ctrl[self.actuators] = data.qpos[self.qadr]

        placed = [(self._xy(body).copy(), self._footprint(body)) for body in self.fixed_free]
        for noise in self.bodies:
            for _ in range(100):
                self._place(noise, rng)
                xy = self._xy(noise.body).copy()
                if all(np.linalg.norm(xy - other) > noise.footprint + radius for other, radius in placed):
                    break
            else:
                raise ValueError(f"Could not place body {model.body(noise.body).name!r} without overlap")
            placed.append((xy, noise.footprint))
        for camera, pos_range in self.cameras.items():
            model.cam_pos[camera] = self.cam_pos0[camera] + rng.uniform(-pos_range, pos_range)
        mujoco.mj_forward(model, data)

    def _place(self, noise: _BodyNoise, rng: np.random.Generator) -> None:
        offset = rng.uniform(-noise.pos_range, noise.pos_range)
        yaw = rng.uniform(-noise.yaw_range, noise.yaw_range)
        turn = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        if noise.qadr is not None:
            a = noise.qadr
            self.data.qpos[a : a + 3] = self.model.qpos0[a : a + 3] + offset
            mujoco.mju_mulQuat(self.data.qpos[a + 3 : a + 7], turn, self.model.qpos0[a + 3 : a + 7])
        else:
            self.model.body_pos[noise.body] = self.body_pos0[noise.body] + offset
            mujoco.mju_mulQuat(self.model.body_quat[noise.body], turn, self.body_quat0[noise.body])

    def to_ctrl(self, values: np.ndarray) -> np.ndarray:
        """Convert degrees and the 0-100 gripper opening to actuator radians."""
        ctrl = np.deg2rad(values.astype(np.float64))
        ctrl[5] = self.lo[5] + values[5] / 100 * (self.hi[5] - self.lo[5])
        return np.clip(ctrl, self.lo, self.hi)

    def joint_state(self) -> np.ndarray:
        """Joint positions in the units of ``to_ctrl``."""
        q = self.data.qpos[self.qadr]
        state = np.rad2deg(q)
        state[5] = (q[5] - self.lo[5]) / (self.hi[5] - self.lo[5]) * 100
        return state.astype(np.float32)

    def cubes_in_box(self) -> int:
        """Number of cubes resting in the box."""
        center, rotation = self.data.xpos[self.box_body], self.data.xmat[self.box_body].reshape(3, 3)
        local = (self.data.xpos[self.cube_bodies] - center) @ rotation
        inside = np.all(np.abs(local[:, :2]) < BOX_INNER_HALF, axis=1) & (local[:, 2] < IN_BOX_MAX_HEIGHT)
        return int(inside.sum())

    def set_path(self, points: np.ndarray | None) -> None:
        """Set 2D (N, 2) tabletop waypoints to overlay in rendered frames, or None to clear."""
        if points is None:
            self.path_points = None
        else:
            pts = np.asarray(points, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] < 2:
                raise ValueError(f"path points must have shape (N, >=2), got {pts.shape}")
            self.path_points = pts[:, :2].copy()

    def _render_path(self) -> None:
        if self.path_points is None or len(self.path_points) < 2:
            return
        scn = self.renderer.scene
        rgba = np.array([0.15, 0.80, 0.35, 0.9], dtype=np.float32)
        rot = np.eye(3, dtype=np.float64).flatten()
        for idx in range(len(self.path_points) - 1):
            if scn.ngeom >= scn.maxgeom:
                return
            p0 = np.array([self.path_points[idx, 0], self.path_points[idx, 1], 0.002], dtype=np.float64)
            p1 = np.array([self.path_points[idx + 1, 0], self.path_points[idx + 1, 1], 0.002], dtype=np.float64)
            geom = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), rot, rgba)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.002, p0, p1)
            scn.ngeom += 1
        if scn.ngeom < scn.maxgeom:
            goal = self.path_points[-1]
            mujoco.mjv_initGeom(
                scn.geoms[scn.ngeom],
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                np.array([0.012, 0.001, 0.0], dtype=np.float64),
                np.array([goal[0], goal[1], 0.001], dtype=np.float64),
                rot,
                rgba,
            )
            scn.ngeom += 1

    def render(self, camera: str) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=camera)
        self._render_path()
        return self.renderer.render().copy()


class SO101Env(gym.Env):
    """SO-101 joint position control in an MJCF scene, observed through the scene's named cameras."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        scene: str | Path | None = None,
        fps: int = 30,
        episode_length: int = 3600,
        observation_height: int = 480,
        observation_width: int = 640,
        cameras: Mapping[str, str] | None = None,
        instruction: str | None = None,
        initial_joints: Sequence[float] = HOME,
        randomize: Mapping[str, Any] | None = None,
        camera_fovy: Mapping[str, float] | None = None,
        cube: str | Mapping[str, Any] | None = None,
    ):
        super().__init__()
        # None: the repository's tabletop scene, located on first use.
        self.scene = Path(scene) if scene is not None else None
        self.task = "so101_tabletop"
        self.fps = fps
        self._max_episode_steps = episode_length
        self._steps = 0
        self.height = observation_height
        self.width = observation_width
        # Observation key -> MJCF camera name.
        self.cameras = dict(cameras or {"front": "front", "wrist": "wrist_cam"})
        self.instruction = instruction
        self.initial_joints = np.asarray(initial_joints, dtype=np.float32)
        if self.initial_joints.shape != (len(JOINTS),):
            raise ValueError(f"initial_joints needs one value per joint {JOINTS}")
        self.randomize = dict(randomize or {})
        # MJCF camera name -> vertical field of view in degrees, e.g. to widen the arm's wrist_cam.
        self.camera_fovy = dict(camera_fovy or {})
        # A CUBE_VARIANTS name, "random", or a {size, mass, friction, material} mapping;
        # None randomly selects a variant for the push scene and keeps the tabletop scene's cubes.
        if cube == "random" or (
            cube is None and self.scene is not None and self.scene.name == PUSH_SCENE_FILE
        ):
            cube = str(np.random.default_rng().choice(list(CUBE_VARIANTS)))
        self.cube_name = cube if isinstance(cube, str) else None
        if isinstance(cube, str):
            if cube not in CUBE_VARIANTS:
                raise ValueError(f"Unknown cube variant {cube!r}; expected one of {sorted(CUBE_VARIANTS)}")
            cube = CUBE_VARIANTS[cube]
        self.cube = dict(cube) if cube is not None else None
        self._world: _World | None = None

        image = spaces.Box(0, 255, (self.height, self.width, 3), np.uint8)
        self.observation_space = spaces.Dict(
            {
                "agent_pos": spaces.Box(-360.0, 360.0, (len(JOINTS),), np.float32),
                "pixels": spaces.Dict(dict.fromkeys(self.cameras, image)),
            }
        )
        self.action_space = spaces.Box(-360.0, 360.0, (len(JOINTS),), np.float32)

    @property
    def task_description(self) -> str:
        """The configured instruction, else the scene's ``<custom><text name="instruction">``."""
        if self.instruction is not None:
            return self.instruction
        return self._ensure_world().instruction

    def _ensure_world(self) -> _World:
        """Build the world on first use, so async workers each own their GL context."""
        if self._world is None:
            root = repo_root()
            self._world = _World(
                self.scene or root / SCENE_FILE,
                root,
                self.fps,
                self.height,
                self.width,
                self.randomize,
                self.camera_fovy,
                self.cube,
            )
        return self._world

    def render(self, camera: str | None = None) -> np.ndarray:
        """Render one observation camera, the first one by default."""
        key = camera or next(iter(self.cameras))
        return self._ensure_world().render(self.cameras.get(key, key))

    def _obs(self, world: _World) -> dict[str, Any]:
        return {
            "agent_pos": world.joint_state(),
            "pixels": {key: world.render(camera) for key, camera in self.cameras.items()},
        }

    def reset(self, seed: int | None = None, **kwargs) -> tuple[dict[str, Any], dict[str, Any]]:
        """Restore the scene's XML state and apply the seeded randomization."""
        world = self._ensure_world()
        super().reset(seed=seed)
        world.reset(self.np_random, self.initial_joints)
        self._steps = 0
        return self._obs(world), {"is_success": False}

    def step(self, action: np.ndarray) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Hold the joint targets for one control period."""
        world = self._ensure_world()
        action = np.asarray(action)
        if action.shape != self.action_space.shape:
            raise ValueError(f"Expected action of shape {self.action_space.shape}, got {action.shape}")
        world.data.ctrl[world.actuators] = world.to_ctrl(action)
        mujoco.mj_step(world.model, world.data, nstep=world.substeps)
        self._steps += 1
        in_box = world.cubes_in_box()
        success = in_box == len(world.cube_bodies)
        truncated = self._steps >= self._max_episode_steps
        info = {"is_success": success, "cubes_in_box": in_box}
        return self._obs(world), in_box / len(world.cube_bodies), success, truncated, info

    def close(self) -> None:
        if self._world is not None:
            self._world.renderer.close()
            self._world = None


# Seeded reset randomization of the tabletop scene.
DEFAULTS: dict[str, Any] = {
    "cameras": {"front": "front", "wrist": "wrist_cam"},
    "randomize": {
        "joints": 2.0,
        "bodies": {
            "box": {"pos": [0.03, 0.015, 0.0]},
            "red_cube": {"pos": [0.06, 0.14, 0.0], "yaw": 3.1416},
            "green_cube": {"pos": [0.06, 0.14, 0.0], "yaw": 3.1416},
            "blue_cube": {"pos": [0.06, 0.14, 0.0], "yaw": 3.1416},
            "yellow_cube": {"pos": [0.06, 0.14, 0.0], "yaw": 3.1416},
        },
        "cameras": {"front": {"pos": [0.01, 0.01, 0.01]}},
    },
}


def make_env(n_envs: int = 1, use_async_envs: bool = False, **kwargs: Any) -> dict[str, dict[int, Any]]:
    """EnvHub entry point: ``{"so101_tabletop": {0: vector_env}}``; ``kwargs`` override ``SO101Env``'s."""
    factory = partial(SO101Env, **{**DEFAULTS, **kwargs})
    vector_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    return {"so101_tabletop": {0: vector_cls([factory] * n_envs)}}


# Seeded reset randomization of the push scene: the cube starts somewhere in front of the target.
PUSH_DEFAULTS: dict[str, Any] = {
    "cameras": {"front": "front", "wrist": "wrist_cam"},
    "randomize": {
        "joints": 2.0,
        "bodies": {"cube": {"pos": [0.04, 0.04, 0.0], "yaw": 3.1416}},
        "cameras": {"front": {"pos": [0.01, 0.01, 0.01]}},
    },
}


def make_push_env(
    n_envs: int = 1,
    use_async_envs: bool = False,
    variants: Sequence[str] | None = None,
    **kwargs: Any,
) -> dict[str, dict[int, Any]]:
    """One push scene per cube variant: ``{"so101_push_<variant>": {0: vector_env}}``.

    ``variants`` names entries of ``CUBE_VARIANTS`` (all by default); ``kwargs`` override ``SO101Env``'s.
    """
    vector_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    envs = {}
    for name in variants or CUBE_VARIANTS:
        config = {**PUSH_DEFAULTS, "scene": repo_root() / PUSH_SCENE_FILE, "cube": name, **kwargs}
        envs[f"so101_push_{name}"] = {0: vector_cls([partial(SO101Env, **config)] * n_envs)}
    return envs
