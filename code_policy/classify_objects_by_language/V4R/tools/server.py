"""The rdskills policy server: RGB, joints and the instruction in, joint targets out, for adapter/Leap_OS_Preview/model.py (the XPolicyLab
forwarder). No simulator in this process and nothing task-specific: the same server, started the same way, for every task.

  python tools/server.py --port 29100
"""

import argparse
from multiprocessing.connection import Listener
import os
import random
import sys
import time
import traceback

SK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SK)
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)
from adapter.Leap_OS_Preview.wire import pack, unpack  # noqa: E402
from rdskills.policy import Policy  # noqa: E402


def _apply_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_cfg(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("config payload must be a dict")
    env_cfg_type = cfg.get("env_cfg_type")
    if env_cfg_type != "arx_x5":
        raise ValueError(f"Unsupported env_cfg_type {env_cfg_type!r}; only 'arx_x5' is supported")
    action_type = cfg.get("action_type")
    if action_type != "joint":
        raise ValueError(f"Unsupported action_type {action_type!r}; only 'joint' is supported")
    seed = cfg.get("seed")
    if seed is not None:
        if isinstance(seed, bool):
            raise ValueError(f"Invalid seed {seed!r}; expected an integer")
        seed = int(seed)
        _apply_seed(seed)
    return {"env_cfg_type": env_cfg_type, "action_type": action_type, "seed": seed}


parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=29100)
parser.add_argument("--warm", action="store_true", help="load SAM 3 before serving (the first perception call is then fast)")
parser.add_argument("--env_cfg_type", type=str, default=None, help="Robot/env config type (only 'arx_x5' supported)")
parser.add_argument("--action_type", type=str, default=None, help="Action space (only 'joint' supported)")
parser.add_argument("--seed", type=int, default=None, help="Optional random seed")
args = parser.parse_args()

startup_cfg = _validate_cfg({
    "env_cfg_type": args.env_cfg_type if args.env_cfg_type is not None else "arx_x5",
    "action_type": args.action_type if args.action_type is not None else "joint",
    "seed": args.seed,
})
policy = Policy(startup_cfg)
if args.warm:
    from rdskills.seg import segmenter

    segmenter()


def now():
    return time.strftime("%H:%M:%S")


def dump_logs():
    for i, rec in policy.logs().items():
        print(f"[run] env {i} steps {rec['steps']} instr {rec['instruction']!r} result {rec['result']} log {rec['log']}", flush=True)


with Listener(("127.0.0.1", args.port), authkey=b"rdskills") as listener:
    print(f"[rd_server] serving on {args.port}", flush=True)
    while True:
        conn = listener.accept()
        print(f"[rd_server] {now()} connection accepted", flush=True)
        n_calls = 0
        try:
            while True:
                cmd, *rest = unpack(conn.recv())
                n_calls += 1
                if cmd == "reset" or (cmd == "act" and (n_calls < 12 or n_calls % 400 == 0)):
                    print(f"[rd_server] {now()} call {n_calls} {cmd} {rest[0] if cmd == 'act' else ''}", flush=True)
                if cmd == "config":
                    try:
                        cfg = rest[0] if rest else {}
                        if not isinstance(cfg, dict):
                            raise ValueError("config payload must be a dict")
                        for key, cli_val in (("env_cfg_type", args.env_cfg_type), ("action_type", args.action_type)):
                            hs_val = cfg.get(key)
                            if cli_val is not None and hs_val is not None and hs_val != cli_val:
                                raise ValueError(f"Handshake {key}={hs_val!r} conflicts with CLI --{key}={cli_val!r}")
                        hs_seed = cfg.get("seed")
                        if hs_seed is not None:
                            if isinstance(hs_seed, bool):
                                raise ValueError(f"Invalid seed {hs_seed!r}; expected an integer")
                            hs_seed_int = int(hs_seed)
                            if args.seed is not None and hs_seed_int != args.seed:
                                raise ValueError(f"Handshake seed={hs_seed!r} conflicts with CLI --seed={args.seed!r}")
                        validated = _validate_cfg(cfg)
                        if validated["seed"] is None and args.seed is not None:
                            validated["seed"] = args.seed
                        if validated["env_cfg_type"] != policy.cfg.get("env_cfg_type"):
                            policy = Policy(validated)
                        else:
                            policy.cfg.update(validated)
                        conn.send(None)
                    except (ValueError, TypeError) as exc:
                        conn.send(pack({"__error__": str(exc)}))
                elif cmd == "update":
                    policy.update_obs_batch(rest[0])
                    conn.send(None)
                elif cmd == "act":
                    try:
                        acts = policy.get_action_batch(rest[0])
                    except Exception:  # e.g. CUDA out of memory on a shared card: hold still, try again at the next call
                        traceback.print_exc()
                        torch.cuda.empty_cache()
                        ids = rest[0] or policy._running
                        acts = [policy._send(policy.agents[i].tq, policy.agents[i].tg) for i in ids]
                    conn.send(pack(acts))
                elif cmd == "reset":
                    dump_logs()
                    policy.reset()
                    conn.send(None)
        except EOFError:
            dump_logs()  # the last batch has no reset after it
            print(f"[rd_server] {now()} connection closed after {n_calls} calls", flush=True)
            conn.close()
