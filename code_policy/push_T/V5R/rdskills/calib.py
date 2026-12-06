"""Robot, camera and table calibration: everything a real robot would get from its URDF, hand-eye and camera calibration.

Frames: env frame x to the robot's right, y away from it, z up. Cameras use OpenGL axes (look down -z, x right, y up in the image).
Values are RoboDojo's published robot/camera configuration (Assets/Robots/x5, env_cfg/camera/camera_config.yml, env_cfg/robot/dual_x5.yml);
on a real robot they come from calibration. Object assets are NOT used anywhere in this package.
"""

from __future__ import annotations

import math
import os

import numpy as np

def _resolve_robodojo_root() -> str:
    env = os.environ.get("ROBODOJO_ROOT")
    if env:
        return env
    try:
        import importlib.util
        spec = importlib.util.find_spec("XPolicyLab")
        if spec:
            if spec.origin:
                cand = os.path.dirname(os.path.dirname(os.path.abspath(spec.origin)))
            elif spec.submodule_search_locations:
                cand = os.path.dirname(os.path.abspath(next(iter(spec.submodule_search_locations))))
            else:
                cand = ""
            if cand and os.path.isfile(os.path.join(cand, "Assets/Robots/x5/X5A.urdf")):
                return cand
    except Exception:
        pass
    cur = os.path.dirname(os.path.abspath(__file__))
    for _ in range(6):
        for sub in ("Assets/Robots/x5/X5A.urdf", "RoboDojo/Assets/Robots/x5/X5A.urdf"):
            if os.path.isfile(os.path.join(cur, sub)):
                return cur if sub.startswith("Assets") else os.path.join(cur, "RoboDojo")
        cur = os.path.dirname(cur)
    return "."


def _resolve_x5_urdf(root: str) -> str:
    explicit = os.environ.get("RDSK_X5_URDF")
    if explicit:
        return explicit
    candidates = [os.path.join(root, "Assets/Robots/x5/X5A.urdf")]
    shared = os.environ.get("RDSK_ROBODOJO_SHARED")
    if shared:
        candidates.append(os.path.join(shared, "Assets/Robots/x5/X5A.urdf"))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "X5A.urdf"))
    candidates.append(os.path.join("Assets", "Robots", "x5", "X5A.urdf"))
    for cand in candidates:
        if os.path.exists(cand):
            return cand
    return candidates[0]


ROBODOJO_ROOT = _resolve_robodojo_root()
X5_URDF = _resolve_x5_urdf(ROBODOJO_ROOT)

# table (a calibrated surface)
TABLE_Z = 0.765
TABLE_XY = ((-0.70, 0.70), (-0.60, 0.50))  # the table top, loose (1.4 x 1.1 m centred at (0, -0.05))

# the head camera's stand between the arms (part of the rig): boxes (lo, hi) the arms must not hit
STAND_BOXES = (((-0.15, -0.52, 0.765), (0.15, -0.40, 0.80)), ((-0.04, -0.51, 0.765), (0.04, -0.43, 1.36)))


def static_obstacles(step=0.03):
    """Sample points on the rig's fixed structure (camera stand), (N, 3)."""
    import numpy as np

    out = []
    for lo, hi in STAND_BOXES:
        ax = [np.linspace(lo[k], hi[k], max(2, int(math.ceil((hi[k] - lo[k]) / step)) + 1)) for k in range(3)]
        out.append(np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3))
    return np.concatenate(out)


# arms
ARM_BASE_POS = ((-0.3, -0.45, 0.765), (0.3, -0.45, 0.765))  # left (arm 0), right (arm 1)
ARM_BASE_QUAT = (0.7071068, 0.0, 0.0, 0.7071068)  # yaw +90 deg: arm x-axis points to +y (into the table)
EE_LINK = "link6"
TCP_OFFSET = (0.145, 0.0, 0.0)  # gripper_bias along link6 x (approach axis); fingers open along link6 y
Q_LO = (-2.0, 0.0, 0.0, -2.1, -1.5, -math.pi)  # where the links stop each other
Q_HI = (2.0, 2.9, 3.0, 1.7, 1.5, math.pi)
Q_HOME = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
WIDE_TCP = (0.30, -0.30, 1.12)  # observation pose (right arm; left mirrored), home rotation: hands up and back, wrist cameras over the table
Q_CLEAR = (0.0, 0.0, 0.0, 1.2, 0.0, 0.0)  # hands pitched up behind the table edge: nothing of the arms in the head camera's view

# gripper (ARX X5 two-finger)
TIP = 0.0126  # fingertip below the TCP along the approach axis
OPEN_GAP = 0.089  # fingertip gap at full opening (command 1.0)
FINGER_LEN = 0.085  # fingertip to cross beam
PAD_H = 0.022  # contact zone above the fingertip
BEAM_HALF = (0.09, 0.03)  # cross beam half sizes (along the closing axis, across it)
FINGER_THICK = 0.012
GRIPPER_SCALE = (-0.01, 0.044)  # RoboDojo normalises the finger joint with this range: command c -> joint -0.01 + 0.054 c


def open_cmd(half_gap: float) -> float:
    """Gripper command for a fingertip half gap (finger joint = -0.01 + 0.054 cmd; fingertip half gap ~ joint + 0.0005)."""
    return float(min(1.0, max(0.0, (half_gap + 0.0095) / 0.054)))


def gap_of_reading(reading: float) -> float:
    """Approximate finger gap (at the pads) for a gripper reading (RoboDojo's command clamped near the finger position)."""
    return 2.0 * (0.054 * reading + 0.0015)


def reading_for(width: float) -> float:
    """The gripper reading expected with something `width` m thick between the pads (inverse of gap_of_reading)."""
    return (0.5 * width - 0.0015) / 0.054


# cameras
IMAGE_SHAPE = (480, 640)
HEAD_K = (288.1325, 288.1325, 320.0, 240.0)
_c30, _s30 = math.cos(math.radians(30)), math.sin(math.radians(30))
HEAD_E = np.array([[1, 0, 0, 0], [0, _c30, -_s30, -0.41], [0, _s30, _c30, 1.308], [0, 0, 0, 1]], dtype=np.float64)
WRIST_K = (397.0413, 397.0413, 320.0, 240.0)
CAM_NAMES = ("cam_head", "cam_left_wrist", "cam_right_wrist")
WRIST_NAMES = ("cam_left_wrist", "cam_right_wrist")
# wrist camera to env at zero joints (hand-eye calibration); the camera moves with link6 (mount 8.65 cm along link6 +z)
E_HOME = {
    0: np.array([[1.0, -0.000147, 0.000255, -0.299555], [0.000295, 0.50003, -0.866008, -0.267458], [0.0, 0.866008, 0.50003, 0.97244], [0, 0, 0, 1]]),
    1: np.array([[1.0, -0.000147, 0.000255, 0.300446], [0.000295, 0.50003, -0.866008, -0.267458], [0.0, 0.866008, 0.50003, 0.97244], [0, 0, 0, 1]]),
}

def oblique_contact(height):
    """Measured forward/lateral offsets and gap shielding of both closed-tip orientations on the X5 robot."""
    table=np.load(os.path.join(os.path.dirname(__file__),"data","x5_oblique_contact.npy"),allow_pickle=False)
    return table[int(np.clip(math.floor(height*1000)-1,0,len(table)-1))]


def closed_cheek_table():
    """Closed X5 finger surfaces measured offline from the robot collision model in this package's calibration frame."""
    with np.load(os.path.join(os.path.dirname(__file__), "data", "x5_closed_cheek.npz"), allow_pickle=False) as table:
        return table["geometry"], table["intervals"]


def distal_finger_calibration():
    """[src:model] Distal pad, proximal hull and separation from the closed finger channel."""
    with np.load(os.path.join(os.path.dirname(__file__),"data","x5_distal_contact.npz"),allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def distal_sweep_calibration():
    """[src:model] Closed distal material and finger-channel projections at each camera-measured working depth."""
    with np.load(os.path.join(os.path.dirname(__file__),"data","x5_distal_sweep.npz"),allow_pickle=False) as data:
        return {k:data[k] for k in data.files}
