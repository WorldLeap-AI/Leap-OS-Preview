#!/usr/bin/env python3
"""Register a real-robot-track version for officials on RoboDojo VERIFIED (v1.1) — main session, 2026-12-03.
Adds / updates the entry "<task>@v11" in /root/robodojo/tasks.json (the "<task>@skills" entry, i.e. the old-version board, is not touched):
results in skills/overlays_v11/<task>/eval_result, launcher skills/tools/eval_official_v11.sh (the library's, with CODE = the frozen version).

  flock /root/robodojo/tasks.json.lock python3 tools/register_v11.py <task> <version> [--cwd DIR] [--note TEXT] [--mem N] [--owner OWNER]
then:  python3 /root/robodojo/eval_official.py --task <task>@v11 --version <version>
"""
import argparse, json, os

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("version")
ap.add_argument("--cwd", default=None, help="frozen version folder (default: skills/versions/<task>_<version>)")
ap.add_argument("--note", default="")
ap.add_argument("--mem", type=int, default=26)
ap.add_argument("--timeout", type=int, default=14400)
ap.add_argument("--owner", default="v11_official")
a = ap.parse_args()
cwd = os.path.abspath(a.cwd or f"/root/robodojo/skills/versions/{a.task}_{a.version}")
assert os.path.isfile(os.path.join(cwd, "MD5SUMS")) and os.path.isdir(os.path.join(cwd, "rdskills")), f"not a frozen version folder: {cwd}"
p = "/root/robodojo/tasks.json"
d = json.load(open(p))
src = d["tasks"][a.task + "@skills"]
key = a.task + "@v11"
t = d["tasks"].get(key)
if t is None:
    t = d["tasks"][key] = {"dimension": src["dimension"], "modes": dict(src["modes"]), "short": src["short"], "policy": "Leap_OS_Preview",
                           "result_root": f"/root/robodojo/skills/overlays_v11/{a.task}/eval_result/RoboDojo", "current": a.version, "versions": {},
                           "owner": a.owner, "port_base": src.get("port_base", 29000),
                           "track": "real-robot on RoboDojo Verified (v1.1: code 87c8315, assets 2026.12.01), rdskills"}
t["owner"] = a.owner
t["versions"][a.version] = {
    "cwd": "/root/robodojo/skills", "mem": {m: a.mem for m in t["modes"]}, "timeout": a.timeout,
    "cmd": f"mkdir -p logs/official_v11; CODE={cwd} GPU=$GPUQ_GPU SEED={{seed}} PORT=$PORT TASK={{task_mode}} NUM_ENVS=10 RUN={{run}} bash /root/robodojo/skills/tools/eval_official_v11.sh > logs/official_v11/{{run}}_launcher.log 2>&1",
    "note": "RoboDojo Verified. " + a.note}
json.dump(d, open(p + ".tmp", "w"), indent=1, ensure_ascii=False)
os.replace(p + ".tmp", p)
print(key, a.version, "registered; current =", t["current"], "; owner", t["owner"])
