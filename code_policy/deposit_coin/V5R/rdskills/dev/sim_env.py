"""Build RoboDojo's own eval env in this process (no policy server) for development tools: the same setup as the eval client, plus
optional ground-truth depth and camera extrinsics in the observations (development labels only: the official eval has neither).

Copied from shared/robodojo_rl/tools/official_env.py (make_env) and extended. Import after AppLauncher has started, with the
RoboDojo overlay root as cwd / on sys.path (env.global_configs locates ROOT_DIR from its own file).
"""

import importlib
import os

from omegaconf import OmegaConf

from env.global_configs import *  # noqa: F403
from env.global_configs import BENCHMARK, ROOT_DIR
import src.eval_client.eval_env as eval_env
from utils.load_file import load_yaml
from utils.pipeline_utils import process_config, process_randomization, resolve_random_task_num_envs

task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")

CAMS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


class NoPolicy:
    def __init__(self, **kwargs):
        pass

    def call(self, **kwargs):
        return None

    def close(self):
        pass


class InProcess:
    """Stands in for RoboDojo's websocket client: forwards the eval loop's calls to a policy object in this process."""

    def __init__(self, model):
        self.model = model

    def call(self, func_name=None, obs=None, **kwargs):
        fn = getattr(self.model, func_name, None)
        if fn is None:
            return None
        return fn() if obs is None else fn(obs)

    def close(self):
        pass


def make_env(app, task_name, num_envs=10, seed=100, env_cfg_type="arx_x5", name="rdsk", depth=False, extrinsics=False):
    """Returns (env, number of envs). `seed` picks the layout directory, as in the official eval.
    depth=True adds a ground-truth distance_to_image_plane annotator to every camera (obs['vision'][cam]['depth'], float32 metres);
    extrinsics=True adds obs['vision'][cam]['extrinsic_matrix'] (camera-to-world, world = env origin added)."""
    os.environ.setdefault("ROBODOJO_RUN_ID", f"{name}_{os.getpid()}")
    bench = os.path.join(ROOT_DIR, "task", BENCHMARK)
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, env_cfg_type + ".yml"))  # noqa: F405
    eval_cfg.update(task_name=task_name, num_envs=num_envs, device_id=0, eval_batch=True, policy_name=name, additional_info=name, seed=seed,
                    physx_monitor_enabled=False)
    if depth:
        eval_cfg.setdefault("observation", {}).setdefault("vision", {})["depth"] = True
        eval_cfg["observation"]["vision"]["approximate_depth"] = False
    if extrinsics:
        eval_cfg.setdefault("observation", {}).setdefault("vision", {})["extrinsic_matrix"] = True
        eval_cfg["observation"]["vision"]["intrinsic_matrix"] = True
    deploy_cfg = {"policy_name": name, "port": 1, "host": "localhost", "protocol": "ws", "policy_server_url": "ws://localhost:1",
                  "evaluation_id": os.environ["ROBODOJO_RUN_ID"], "trial_id": name, "action_case_id": name, "repeat_index": None}
    cfg = OmegaConf.create({
        **{k: load_yaml(os.path.join(ENV_CONFIG_PATH, k, eval_cfg["config"][k] + ".yml")) for k in ("sim", "scene", "camera", "robot")},  # noqa: F405
        "task_env": load_yaml(task_registry.task_config_path(os.path.join(bench, "config"), task_name)),
        "eval_cfg": eval_cfg,
        "deploy_cfg": deploy_cfg,
    })
    if depth:
        for cam in CAMS:
            OmegaConf.update(cfg, f"camera.annotator.{cam}.distance_to_image_plane_capture", {"type": "distance_to_image_plane", "device": "cpu"}, force_add=True)
    n = resolve_random_task_num_envs(task_name, num_envs, cfg.sim)
    eval_cfg["num_envs"] = n
    OmegaConf.update(cfg, "sim.scene.num_envs", n, force_add=True)
    OmegaConf.update(cfg, "eval_cfg.num_envs", n, force_add=True)
    cfg = process_randomization(cfg)
    cfg, _ = process_config(cfg, task_name=task_name)
    OmegaConf.update(cfg, "camera.default_frequency", eval_cfg["observation"].get("collect_freq", 0), force_add=True)
    cfg.sim.seed = [0 for _ in range(n)]
    eval_env.WsModelClient = NoPolicy
    return eval_env.create_eval_env(cfg, app), n
