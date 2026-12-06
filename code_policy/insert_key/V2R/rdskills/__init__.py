"""rdskills: a real-robot-feasible skill library for the RoboDojo dual ARX X5 rig.

Deploy-time inputs are only what a real robot has: RGB from the fixed head camera and the two wrist cameras, joint states, EE pose,
the instruction text, the robot model (URDF), camera and table calibration, and generic pretrained models (SAM 3, metric depth).
Nothing here reads the benchmark's object meshes, textures, asset metadata, simulator physics or task configs. `rdskills.dev` is the
development side (simulator truth for labels and held-out evaluation) and is never imported by a deployed policy.
"""

__version__ = "0.1"
