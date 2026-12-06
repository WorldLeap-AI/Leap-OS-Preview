#!/usr/bin/env bash
# Freeze the working copy as a version: versions/<V>/{rdskills,adapter,tools} + MD5SUMS. The working copy stays editable.
#   bash tools/freeze.sh V1R                         the whole library with every script (one system for every task)
#   bash tools/freeze.sh <task>_V1R --scripts <task>  a task's own snapshot: the library + only that task's script(s)
#                                                    (comma list; "_<name>*.py" helpers of the listed scripts are kept too),
#                                                    so other agents' unfinished scripts are not part of it.
#                                                    Refused (exit 3) if tools/check_script.py fails on a listed script.
set -euo pipefail
V=$1; shift || true
SCRIPTS=""
[ "${1:-}" = "--scripts" ] && SCRIPTS=$2
SK=/root/robodojo/skills; D=$SK/versions/$V
[ -e "$D" ] && { echo "$D exists (versions are never overwritten: pick a new name, e.g. ${V}b)"; exit 2; }
# a task's snapshot must pass the static audit first (real-robot rules, open-source rules, no appearance words in prompts)
for s in ${SCRIPTS//,/ }; do
  python3 "$SK/tools/check_script.py" "$s" || { echo "not frozen: tools/check_script.py $s fails (fix the lines above; see PORTING.md section 6)"; exit 3; }
done
mkdir -p "$D/tools"
cp -r "$SK/rdskills" "$SK/adapter" "$D/"
find "$D" -name __pycache__ -type d -prune -exec rm -rf {} +
if [ -n "$SCRIPTS" ]; then
  for f in "$D"/rdskills/scripts/*.py; do
    b=$(basename "$f" .py); keep=0
    [ "$b" = "__init__" ] && keep=1
    for s in ${SCRIPTS//,/ }; do
      [ "$b" = "$s" ] && keep=1
      case "$b" in _"$s"*) keep=1 ;; esac
    done
    [ $keep = 1 ] || rm "$f"
  done
fi
cp "$SK/tools/server.py" "$SK/tools/eval_official.sh" "$SK/tools/make_overlay.sh" "$D/tools/"
(cd "$D" && find . -type f ! -name MD5SUMS | sort | xargs md5sum > MD5SUMS)
date "+frozen %F %T scripts=${SCRIPTS:-all}" > "$D/FROZEN"
echo "frozen $D ($(wc -l < "$D/MD5SUMS") files; scripts: $(ls "$D"/rdskills/scripts | grep -v __init__ | tr '\n' ' '))"
