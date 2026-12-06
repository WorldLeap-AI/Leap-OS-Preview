#!/usr/bin/env python3
"""Register a real-robot-track version of a task in /root/robodojo/tasks.json as the entry "<task>@skills" (policy Leap_OS_Preview, gpuq owner and
ports = the task's own unless given, results in skills/overlays/<task>/eval_result). The task's own entry (mesh-expert track) is never touched.

  flock /root/robodojo/tasks.json.lock python3 tools/register.py <task> <version> [--cwd DIR] [--current] [--note TEXT] [--mem N]
                                                               [--owner OWNER] [--port-base N]
then:  python3 /root/robodojo/eval_official.py --task <task>@skills --version <version> [--episodes 2 --seeds 0]
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("task")
ap.add_argument("version")
ap.add_argument("--cwd", default="/root/robodojo/skills")
ap.add_argument("--current", action="store_true")
ap.add_argument("--note", default="")
ap.add_argument("--mem", type=int, default=26)
ap.add_argument("--timeout", type=int, default=14400)
ap.add_argument("--owner", default=None, help="gpuq owner of the eval jobs (default: the task's own owner in tasks.json, i.e. the task name)")
ap.add_argument("--port-base", type=int, default=None, help="default: the task's own port_base in tasks.json")
a = ap.parse_args()

p = "/root/robodojo/tasks.json"
d = json.load(open(p))
src = d["tasks"][a.task]
key = f"{a.task}@skills"
t = d["tasks"].get(key)
if t is None:
    t = d["tasks"][key] = {"dimension": src["dimension"], "modes": dict(src["modes"]), "short": src["short"], "policy": "Leap_OS_Preview",
                           "result_root": f"/root/robodojo/skills/overlays/{a.task}/eval_result/RoboDojo", "current": a.version, "versions": {},
                           "owner": a.owner or src.get("owner", a.task), "port_base": a.port_base or src.get("port_base", 29000),
                           "track": "real-robot (rdskills shared skill library: RGB + joints + instruction only; no asset meshes, no config facts)"}
if a.owner:
    t["owner"] = a.owner
if a.port_base:
    t["port_base"] = a.port_base
code = "" if os.path.abspath(a.cwd) == "/root/robodojo/skills" else f"CODE={a.cwd} "
t["versions"][a.version] = {
    "cwd": "/root/robodojo/skills", "mem": {m: a.mem for m in t["modes"]}, "timeout": a.timeout,
    "cmd": f"mkdir -p logs/official; {code}GPU=$GPUQ_GPU SEED={{seed}} PORT=$PORT TASK={{task_mode}} NUM_ENVS=10 RUN={{run}} bash {a.cwd}/tools/eval_official.sh > logs/official/{{run}}_launcher.log 2>&1",
    "note": "real-robot track. " + a.note}
if a.current:
    t["current"] = a.version
json.dump(d, open(p + ".tmp", "w"), indent=1, ensure_ascii=False)
os.replace(p + ".tmp", p)
print(key, a.version, "registered; current =", t["current"])
