#!/usr/bin/env python3
"""Build this repo from kt4: the code policy of every version counted on the RoboDojo Verified (v1.1) board, and the skill library.

Usage (on kt4): python3 export/export.py <empty staging dir>
export/auto_push.sh runs it daily at 04:23, syncs the staging dir into the repo (export/ and .git are kept), commits and pushes.

Counted versions are read from the board's data (BOARD, rebuilt every 15 min by tasks/main_merge/build_v11_board.py), real track.
Each version is checked before it is kept; any failure stops the export, so nothing is committed that day:
  - the board shows one version for all modes of the task;
  - it is the version registered in tasks.json: "<task>@v11" current, or "<task>@skills" current when the task has no @v11 entry;
  - skills/versions/<task>_<version> exists, holds no symlinks, and the copy matches its MD5SUMS. FROZEN is the one file allowed
    to differ: reg_v11.sh rewrites it after the byte copy from the NAS.
Tasks the board does not mark complete are left out and listed in README.md.
"""
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

BOARD = Path('/root/projects/robodojo_dash/site_v11/data')
BOARD_URL = 'http://117.23.60.82:18090/v11/'
RD = Path('/root/robodojo')
SK = RD / 'skills'
SKILL_PARTS = ('rdskills', 'adapter', 'tools', 'tests')
SKILL_DOCS = ('README.md', 'PORTING.md')
SKIP_DIRS = {'__pycache__', '.pytest_cache'}
LIB_SKIP_DIRS = SKIP_DIRS | {'logs', 'outputs'}
MAX_BYTES = 10_000_000
DIMS = ['Generalization', 'Precision', 'Long-Horizon', 'Memory', 'Open']
OUT = Path(sys.argv[1])
errors = []


def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def is_backup(name):
    return '.bak' in name or name.endswith(('.orig', '~', '.swp')) or name == '.DS_Store'


def copy_tree(src, dst, library):
    """Copy src to dst file by file. A version folder is copied whole; the library leaves out logs, outputs and backup files."""
    n = 0
    for dp, dns, fns in os.walk(src):
        for d in dns:
            if os.path.islink(os.path.join(dp, d)):
                errors.append(f'symlink {os.path.join(dp, d)}')
        dns[:] = sorted(d for d in dns if d not in (LIB_SKIP_DIRS if library else SKIP_DIRS)
                        and not os.path.islink(os.path.join(dp, d)))
        for f in sorted(fns):
            p = Path(dp) / f
            if f.endswith('.pyc') or (library and is_backup(f)):
                continue
            if p.is_symlink():
                errors.append(f'symlink {p}')
                continue
            if p.stat().st_size > MAX_BYTES:
                errors.append(f'over 10 MB: {p}')
                continue
            q = dst / p.relative_to(src)
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, q)
            n += 1
    return n


def md5sums_mismatch(d):
    """Files of d that do not match d/MD5SUMS (FROZEN excepted)."""
    bad = []
    for line in (d / 'MD5SUMS').read_text().splitlines():
        if not line.strip():
            continue
        h, rel = line.split(None, 1)
        rel = os.path.normpath(rel[1:] if rel.startswith('*') else rel)
        if rel == 'FROZEN' or '__pycache__' in rel.split(os.sep) or rel.endswith('.pyc'):
            continue
        p = d / rel
        if not p.is_file() or md5(p) != h:
            bad.append(rel)
    return bad


tj = json.load(open(RD / 'tasks.json'))['tasks']
meta = json.load(open(BOARD / 'meta.json'))
by_task = {}
for r in csv.DictReader(open(BOARD / 'tasks.csv', newline='', encoding='utf-8')):
    if r['track'] == 'real':
        by_task.setdefault(r['task'], []).append(r)
if len(by_task) < 40:
    errors.append(f'the board lists only {len(by_task)} real-track tasks')

kept, left_out = [], []
for task in sorted(by_task):
    rs = by_task[task]
    vers = {r['version'] for r in rs}
    if any(r['status'] != '初代专家策略已完成' for r in rs) or '' in vers:
        left_out.append(f'{task}（看板状态：{rs[0]["status"]}，版本 {", ".join(sorted(v for v in vers if v)) or "—"}）')
        continue
    if len(vers) != 1:
        errors.append(f'{task}: modes counted with different versions {sorted(vers)}')
        continue
    v = vers.pop()
    key = task + '@v11' if task + '@v11' in tj else task + '@skills'
    want = (tj.get(key) or {}).get('current')
    if v != want:
        errors.append(f'{task}: the board counts {v}, but tasks.json {key} current is {want}')
        continue
    src = SK / 'versions' / f'{task}_{v}'
    if not (src / 'MD5SUMS').is_file():
        errors.append(f'{task}: no frozen folder {src}')
        continue
    dst = OUT / 'code_policy' / task / v
    n = copy_tree(src, dst, library=False)
    bad = md5sums_mismatch(dst)
    if bad:
        errors.append(f'{task} {v}: files differ from MD5SUMS: {", ".join(bad[:5])}')
        continue
    kept.append({'task': task, 'version': v, 'rows': rs, 'files': n, 'md5': md5(dst / 'MD5SUMS'), 'key': key})

n_skills = sum(copy_tree(SK / p, OUT / 'skills' / p, library=True) for p in SKILL_PARTS)
for f in SKILL_DOCS:
    shutil.copy2(SK / f, OUT / 'skills' / f)

if errors:
    print('export stopped, nothing to commit:')
    print('\n'.join('  ' + e for e in errors))
    sys.exit(1)


def dim_order(k):
    d = k['rows'][0]['dimension']
    return (DIMS.index(d) if d in DIMS else len(DIMS), k['task'])


README = r'''# Leap-OS Preview

Our policies for the {{N}} tasks of RoboDojo Verified (v1.1). Each task has one policy folder. All of them are built from one
skill library and connect to RoboDojo through the same XPolicyLab policy, `RdSkill`.

## Repository layout

```
code_policy/<task>/<version>/   the policy for <task>, used for every mode of the task (one folder per task)
    rdskills/                   policy code: the task script in rdskills/scripts/, the skill modules it uses, small data files
    adapter/RdSkill/            XPolicyLab policy that forwards observations to the policy server (the same in every folder)
    tools/server.py             the policy server; the other files in tools/ are our own launch helpers
    FROZEN, MD5SUMS             freeze record and checksums of the folder
skills/                         development copy of the skill library; not used to run the policies
export/                         scripts that rebuild this repository; not used to run the policies
```

The policy uses only what the RoboDojo eval client sends: the head and two wrist RGB images, joint positions, end-effector
poses and the instruction text. The instruction selects the task script (`rdskills/ground.py`), and the script returns joint
targets (`action_type: joint`). The policy also reads the robot model and camera configuration that RoboDojo publishes
(`Assets/Robots/x5`, `env_cfg/`) and uses two pretrained models, SAM 3 and Depth Anything V2.

| Task | RoboDojo task names (modes) | Folder |
|---|---|---|
{{TABLE}}

## How to run

### Requirements

- **RoboDojo Verified v1.1** (code `87c8315`, assets 2026.12.01) with Isaac Sim 5.1, installed as usual. `RD` below is its root.
  The eval client runs in this environment, as for any policy.
- **Python for the policy server**: Python 3.11 with CUDA PyTorch, numpy, scipy, opencv-python-headless and transformers 5.x
  (SAM 3 needs it). We used the Isaac Sim environment's torch 2.7.0+cu128, numpy 1.26.0, scipy 1.15.3 and
  opencv-python-headless 4.11.0.86, plus transformers 5.22.1, tokenizers 0.23.3, huggingface_hub 1.33.0 and safetensors 0.8.0
  installed with `pip install --target $LIBS` and put first on `PYTHONPATH`.
- **Python for the XPolicyLab policy server**: XPolicyLab's usual policy-server environment (websockets 14 or newer).
- **Model weights**, not in this repository:
  - SAM 3: `facebook/sam3` on Hugging Face (gated access; transformers format; we used revision
    `3c879f39826c281e95690f02c7821c4de09afae7`). `RDSK_SAM3` points to its folder.
  - Depth Anything V2 Metric Indoor Large: `depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf` (revision
    `d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f`), in the folder `$RDSK_WEIGHTS/depth_anything_v2_metric_indoor_large`.
    It is loaded on first use, and not every task uses it.
- **GPU**: one GPU per run holds the policy server and the simulator, about 26 GB.

### Install the adapter (once)

```bash
cp -r code_policy/{{FIRST}}/adapter/Leap_OS_Preview $RD/XPolicyLab/policy/Leap_OS_Preview   # identical in every task folder
```

### One run

A run is one task folder, one RoboDojo task name and one seed. Example: make_toast, standard mode, seed 0. For the random mode,
use `TASK=make_toast_random` with the same folder.

```bash
REPO=/path/to/Leap-OS-Preview; RD=/path/to/RoboDojo
SERVER_PY=/path/to/server/python; XPL_PY=/path/to/xpolicylab/python; LIBS=/path/to/transformers5/libs
CODE=$REPO/code_policy/make_toast/{{TOAST}}; TASK=make_toast; SEED=0; GPU=0
PORT=21400; RD_PORT=21500   # any two free ports

# 1. policy server, started from the task's folder; wait until it prints "[rd_server] serving on 21500"
cd $CODE
CUDA_VISIBLE_DEVICES=$GPU ROBODOJO_ROOT=$RD RDSK_SAM3=/path/to/sam3 RDSK_WEIGHTS=/path/to/weights \
  PYTHONPATH=$LIBS:$RD:$RD/XPolicyLab:$CODE $SERVER_PY -u tools/server.py --port $RD_PORT --warm &

# 2. XPolicyLab policy server with the RdSkill config
cd $RD/XPolicyLab
PYTHONPATH=$RD:$RD/XPolicyLab $XPL_PY setup_policy_server.py --config_path policy/Leap_OS_Preview/deploy.yml --overrides \
  port=$PORT host=localhost bench_name=RoboDojo task_name=$TASK env_cfg_type=arx_x5 seed=$SEED action_type=joint rd_port=$RD_PORT &

# 3. RoboDojo's eval client (the one `scripts/robodojo.sh client` runs), in the Isaac Sim environment
cd $RD
bash scripts/eval_policy.sh --root_dir $RD --task_name $TASK --env_cfg_type arx_x5 --device_id $GPU \
  --policy_name Leap_OS_Preview --port $PORT --seed $SEED

# 4. stop both servers before the next run
kill %1 %2
```

Results are written to `$RD/eval_result/RoboDojo/$TASK/Leap_OS_Preview/arx_x5/`.

- Start the policy server again for every run. It loads the task scripts of the folder it is started from, so each task needs
  its own folder.
- Leave the other `RDSK_*` environment variables unset. They are development switches; the defaults are the submitted behaviour.
- Our results use seeds 0, 1 and 2 with the client's default number of episodes. A run took 0.9 hours (median) and at most
  3.8 hours on one RTX 5090.
'''
rows = []
for k in sorted(kept, key=lambda k: k['task'].lower()):
    modes = (tj.get(k['key']) or {}).get('modes') or {}
    names = ', '.join(modes[m] for m in ('standard', 'random') if m in modes) or k['task']
    rows.append(f"| {k['task']} | {names} | `code_policy/{k['task']}/{k['version']}` |")
toast = next((k['version'] for k in kept if k['task'] == 'make_toast'), '<version>')
text = README.replace('{{N}}', str(len(kept))).replace('{{TABLE}}', '\n'.join(rows)).replace('{{TOAST}}', toast)
first = min(kept, key=lambda k: k['task'].lower()) if kept else None
text = text.replace('{{FIRST}}', f"{first['task']}/{first['version']}" if first else '<task>/<version>')
if left_out:
    text = text.replace('\n## How to run', '\nNot included yet (no complete version): ' + ', '.join(t.split('（')[0] for t in left_out)
                        + '.\n\n## How to run', 1)
readme_name = 'README.md' if '--write-readme' in sys.argv[2:] else 'README.generated.md'
(OUT / readme_name).write_text(text, encoding='utf-8')
(OUT / '.gitignore').write_text('__pycache__/\n*.pyc\n.pytest_cache/\n.DS_Store\n._*\n')
print(f'kept {len(kept)} counted versions ({sum(k["files"] for k in kept)} files), skills {n_skills} files; left out {len(left_out)}')
for k in sorted(kept, key=dim_order):
    print(f'  {k["task"]} {k["version"]} ({k["key"]}) {k["files"]} files md5(MD5SUMS) {k["md5"][:8]}')
