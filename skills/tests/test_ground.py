"""Every known instruction must be claimed by at most one script (development check; the instructions are what RoboDojo puts in
obs["instruction"], one example per task in tests/instructions.json; the task names here are only labels for the report).

  CUDA_VISIBLE_DEVICES= PYTHONPATH=/root/robodojo/skills:<any RoboDojo>/XPolicyLab python tests/test_ground.py [--task T --script NAME]
exit code 1 on a clash, on a script module that failed to import, or (with --task/--script) when T's instruction is not handled by
rdskills/scripts/NAME.py alone."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rdskills import ground  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--task")
ap.add_argument("--script")
a = ap.parse_args()
scripts = ground.load()
ins = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "instructions.json")))
bad = 0
if scripts.FAILED:
    print("FAILED TO IMPORT:", scripts.FAILED)
    bad += 1
print("script modules:", scripts.LOADED)
for task, text in sorted(ins.items()):
    m = ground.matches(text)
    who = [f"{o[1].split('.')[-1]}.{o[0]}" for o in m]
    flag = "CLASH" if len(m) > 1 else ("" if m else "(no script yet)")
    bad += len(m) > 1
    print(f"{task:32s} {who} {flag}")
    if a.task == task and (len(m) != 1 or m[0][1].split(".")[-1] != (a.script or task)):
        print(f"  -> {task} must be handled by rdskills/scripts/{a.script or task}.py alone")
        bad += 1
print("OK" if not bad else f"{bad} PROBLEM(S)")
sys.exit(1 if bad else 0)
