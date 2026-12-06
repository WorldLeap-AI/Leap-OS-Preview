"""The rdskills policy server: RGB, joints and the instruction in, joint targets out, for adapter/RdSkill/model.py (the XPolicyLab
forwarder). No simulator in this process and nothing task-specific: the same server, started the same way, for every task.

  python tools/server.py --port 29100
"""

import argparse
from multiprocessing.connection import Listener
import os
import sys
import time
import traceback

SK = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SK)
import torch  # noqa: E402

torch.set_num_threads(4)
from rdskills.policy import Policy  # noqa: E402
from XPolicyLab.policy.RdSkill.wire import pack, unpack  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=29100)
parser.add_argument("--warm", action="store_true", help="load SAM 3 before serving (the first perception call is then fast)")
args = parser.parse_args()

policy = Policy({"env_cfg_type": "arx_x5"})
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
                if cmd == "update":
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
