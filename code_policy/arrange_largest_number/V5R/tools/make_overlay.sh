#!/usr/bin/env bash
# Private, writable RoboDojo root on top of a task's RoboDojo copy that we only read:
#   bash make_overlay.sh <task RoboDojo copy> <dst>
# Every top-level entry is a symlink except
#   env/          real dir of symlinks: global_configs.py locates ROOT_DIR from its own path, so results go to <dst>/eval_result
#   eval_result/  ours
#   XPolicyLab/   real dir of symlinks, with policy/ a real dir of symlinks + our own forwarder policy/Leap_OS_Preview (adapter/Leap_OS_Preview)
# Safe to rerun: refreshes the forwarder and converts an older overlay whose XPolicyLab was one symlink.
set -euo pipefail
SRC=$(cd "$1" && pwd); DST=$2
SK=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$DST/eval_result" "$DST/env"
[ -L "$DST/XPolicyLab" ] && rm "$DST/XPolicyLab"
mkdir -p "$DST/XPolicyLab/policy"
for e in $(ls -A "$SRC"); do
  case "$e" in env|eval_result|XPolicyLab) continue ;; esac
  [ -e "$DST/$e" ] || ln -s "$SRC/$e" "$DST/$e"
done
for e in $(ls -A "$SRC/env" | grep -v __pycache__); do
  [ -e "$DST/env/$e" ] || ln -s "$SRC/env/$e" "$DST/env/$e"
done
for e in $(ls -A "$SRC/XPolicyLab" | grep -v __pycache__); do
  case "$e" in policy) continue ;; esac
  [ -e "$DST/XPolicyLab/$e" ] || ln -s "$(readlink -f "$SRC/XPolicyLab/$e")" "$DST/XPolicyLab/$e"
done
for e in $(ls -A "$SRC/XPolicyLab/policy" | grep -v __pycache__); do
  case "$e" in Leap_OS_Preview) continue ;; esac
  [ -e "$DST/XPolicyLab/policy/$e" ] || ln -s "$(readlink -f "$SRC/XPolicyLab/policy/$e")" "$DST/XPolicyLab/policy/$e"
done
# setup_policy_server.py must be a real file: python puts the script's RESOLVED directory first on sys.path, and XPolicyLab.py there
# would make `XPolicyLab` the source copy (without our policy/Leap_OS_Preview)
if [ -L "$DST/XPolicyLab/setup_policy_server.py" ] || [ ! -e "$DST/XPolicyLab/setup_policy_server.py" ]; then
  rm -f "$DST/XPolicyLab/setup_policy_server.py"
  cp -L "$SRC/XPolicyLab/setup_policy_server.py" "$DST/XPolicyLab/setup_policy_server.py"
fi
mkdir -p "$DST/XPolicyLab/policy/Leap_OS_Preview"
cp "${SK_ADAPTER:-$SK/adapter}"/Leap_OS_Preview/* "$DST/XPolicyLab/policy/Leap_OS_Preview/"
echo "overlay $DST -> $SRC"
