"""RoboDojo's own eval loop and scoring around the rdskills policy, in one process (no policy server). Development only: held-out layout
seeds (>= 100), never the public 0-2. The policy gets exactly what the official eval gives (RGB, joints, instruction); simulator truth
is read here only to print labels beside the policy's estimates.

  bash tools/run_inproc.sh <task> <gpu> tools/eval_inproc.py --task_name <task or task_random> --seed 101 --first 0 --num_envs 10 --batches 1 --tag x

One batch per process is the safe way (use --first to move on): from the second batch on the collision shapes of static Geometry objects
(a tube rack) stay where the first batch had them (acct2-insert_tubes: 10/10 then 0/9 on the same code), and GPU memory grows with every
reset (a fourth batch ran out of device memory).
"""

import argparse
import json
import os
import sys
import time

from isaaclab.app import AppLauncher

sys.path.insert(0, os.getcwd())
SK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SK)

parser = argparse.ArgumentParser()
parser.add_argument("--task_name", required=True)
parser.add_argument("--num_envs", type=int, default=10)
parser.add_argument("--seed", type=int, default=100)
parser.add_argument("--first", type=int, default=0)
parser.add_argument("--batches", type=int, default=1)  # keep 1: later batches reuse the first batch's instructions and static colliders
parser.add_argument("--tag", required=True)
parser.add_argument("--dump", action="store_true", help="save the images and estimates of every look (offline perception work)")
parser.add_argument("--frames", type=int, default=0, help="save a head+wrist frame strip every this many steps")
parser.add_argument("--script", default="", help="development: run this script for every env instead of the one the instruction selects (file.py:function)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.batches > 1:
    sys.exit("eval_inproc: one batch per process (use --first to move on). From the second batch on the policy keeps the first batch's "
             "instructions and static colliders stay where the first batch had them, so the numbers are wrong.")

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # noqa: E402

add_zero_delay_kit_args(args)
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(4)

from rdskills import calib  # noqa: E402
from rdskills.dev import truth as T  # noqa: E402
from rdskills.dev.sim_env import InProcess, make_env  # noqa: E402
from rdskills.policy import Policy  # noqa: E402

OUT = os.path.join(SK, "outputs", "inproc", args.tag)
os.makedirs(OUT, exist_ok=True)


def main():
    env, n = make_env(app, args.task_name, args.num_envs, args.seed, name="Leap_OS_Preview")
    seeds = [args.first + i for i in range(n)]
    truth0, traces = {}, {}

    def hook(event, ag, payload):
        """Development records: truth beside the estimate; image dumps."""
        i = ag.i
        if event == "estimate":
            est = payload["est"]
            best = None
            for o in truth0.get(i, []):
                ft = T.footprint_truth(o)
                if ft is None or o.get("label") == "camera_stand":
                    continue
                d = float(np.hypot(est.centre[0] - ft["cx"], est.centre[1] - ft["cy"]))
                if best is None or d < best[0]:
                    best = (d, o["inst"], ft)
            if best is not None:
                d, inst, ft = best
                ag.note("truth", {"nearest": inst, "label": next((o.get("label") for o in truth0[i] if o["inst"] == inst), None), "xy_err_mm": round(1000 * d, 1),
                                  "h_err_mm": round(1000 * (est.height - ft["height"]), 1), "size_true": [round(ft["long"], 3), round(ft["short"], 3)],
                                  "height_true": round(ft["height"], 3)})
        if event == "all":  # the true pose of every movable object (x, y, z, tilt of its own z axis from the vertical in degrees)
            objs = [o for o in truth0.get(i, []) if o.get("label") != "camera_stand" and o.get("type") in ("Rigid", "Dynamic")]
            if objs:
                P = T.poses(env, i, [o["inst"] for o in objs])
                rows = []
                for o, p in zip(objs, P):
                    w, x, y, z = p[3:]
                    tilt = float(np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1))))
                    rows.append((o["inst"], round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3), round(tilt, 1)))
                ag.note("truth_all", payload.get("tag", ""), rows)
        if event == "pose":  # a script's planar pose estimate: log the true pose of the nearest movable object beside it
            c = np.asarray(payload["c"], dtype=float)
            objs = [o for o in truth0.get(i, []) if o.get("label") != "camera_stand" and o.get("type") in ("Rigid", "Dynamic")]
            if objs:
                P = T.poses(env, i, [o["inst"] for o in objs])
                k = int(np.nanargmin(np.hypot(P[:, 0] - c[0], P[:, 1] - c[1])))
                w, x, y, z = P[k, 3:]
                yaw = float(np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
                ag.note("truth_pose", objs[k]["inst"], [round(float(P[k, 0]), 4), round(float(P[k, 1]), 4)], round(yaw, 1), round(float(P[k, 2]), 4),
                        [round(float(v), 4) for v in P[k, 3:]])
        if args.dump and event in ("see", "look"):
            folder = os.path.join(OUT, "dump")
            os.makedirs(folder, exist_ok=True)
            rec = {"rgb": payload["rgb"]}
            if event == "look":
                rec["E"] = payload["cam"].E
                if payload["view"] is not None:
                    rec["mask"] = payload["view"].mask
                    if payload["view"].unknown is not None:
                        rec["unknown"] = payload["view"].unknown
                for k, v in (payload.get("extra") or {}).items():  # whatever else a skill hands over for offline work
                    rec["x_" + k] = np.asarray(v)
            else:
                rec["masks"] = np.array([f.mask for f in payload["found"][:6]]) if payload["found"] else np.zeros((0, 480, 640), bool)
            np.savez_compressed(os.path.join(folder, f"s{args.seed}_{seeds[i]:03d}_t{ag.t:04d}_{event}{'_' + payload.get('kind', '') if event == 'look' else ''}.npz"), **rec)

    def step_cb(pol, ids):
        for i in ids:
            ag = pol.agents[i]
            if i not in truth0:
                truth0[i] = T.objects(env, i)
            if args.frames and ag.t % args.frames == 0 and ag.vision is not None:
                from PIL import Image

                folder = os.path.join(OUT, "frames")
                os.makedirs(folder, exist_ok=True)
                ims = [np.asarray(ag.vision[c]["color"]) for c in calib.CAM_NAMES]
                Image.fromarray(np.concatenate(ims, 1)).resize((960, 240)).save(os.path.join(folder, f"lay{seeds[i]:03d}_t{ag.t:04d}.jpg"), quality=80)

    cfg = {"env_cfg_type": "arx_x5", "hook": hook, "step_cb": step_cb}
    if args.script:  # skill development outside any task's own script (the official route never does this)
        import importlib.util

        path, fn_name = args.script.split(":")
        spec = importlib.util.spec_from_file_location("dev_script", os.path.join(SK, path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        fn = getattr(mod, fn_name)

        def forced(ctx):
            ctx.note("script (forced, development)", args.script)
            return fn(ctx)

        cfg["planner"] = forced
    policy = Policy(cfg)
    env.model_client = InProcess(policy)
    report = []
    for b in range(args.batches):
        seeds[:] = [args.first + b * n + i for i in range(n)]
        truth0.clear()
        t0 = time.time()
        env.reset(seed=seeds)
        print(f"[inproc] batch {b} layouts {seeds[0]}-{seeds[-1]} reset {time.time() - t0:.0f}s running {env.get_running_env_idx_list()}", flush=True)
        t0 = time.time()
        try:
            env.run_eval()
        except Exception:
            import traceback

            traceback.print_exc()
        print(f"[inproc] batch {b} took {time.time() - t0:.0f}s; {sum(env.take_action_cnt)} env-steps", flush=True)
        try:
            scores = env.reward_manager.get_score() if hasattr(env, "get_score") else None
        except Exception:
            scores = None
        logs = policy.logs()
        for i in range(n):
            if i not in logs:
                continue
            unstable = i in list(getattr(env, "unstable_envs", []))
            sc = 100.0 if env.success[i] else (float(scores[i]) if scores is not None else 0.0)
            rec = {"layout": seeds[i], "success": bool(env.success[i]), "score": sc, "unstable": unstable, "steps": int(env.take_action_cnt[i]), **logs[i]}
            report.append(rec)
            print(f"[result] layout {seeds[i]} success {rec['success']} score {sc:.0f}{' UNSTABLE' if unstable else ''} steps {rec['steps']} "
                  f"instr {rec['instruction']!r} result {rec['result']}", flush=True)
            for r in rec["log"]:
                print(f"[log] layout {seeds[i]} {r}", flush=True)
        json.dump({"args": {k: v for k, v in vars(args).items() if k != "kit_args"}, "report": report},
                  open(os.path.join(OUT, f"result_{args.task_name}_s{args.seed}_{args.first:03d}.json"), "w"), default=str)
    ok = [r for r in report if not r["unstable"]]
    print(f"[inproc] {args.tag} {args.task_name} seed {args.seed} first {args.first}: success {sum(r['success'] for r in ok)}/{len(ok)} "
          f"mean score {np.mean([r['score'] for r in ok]) if ok else 0:.1f}", flush=True)


try:
    main()
    code = 0
except BaseException:
    import traceback

    traceback.print_exc()
    code = 1
sys.stdout.flush()
os._exit(code)
