#!/usr/bin/env bash
# Run daily at 04:23 from root's crontab on kt4 (log: /root/logs/solve_robodojo_autopush.log):
# rebuild the repo from the v11 board's counted versions and the skill library (export/export.py), commit if anything changed,
# push with the deploy key. Nothing is committed if the export finds an inconsistency, a file is over 10 MB, or secret_scan.sh
# finds anything; the log says why.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ts() { date '+%F %T %Z'; }

exec 9>/tmp/solve_robodojo_autopush.lock
flock -n 9 || { echo "$(ts) previous run still going, skipped"; exit 0; }
cd "$REPO" || exit 1

STAGE=$(mktemp -d /tmp/solve_robodojo_stage.XXXXXX)
trap 'rm -rf "$STAGE"' EXIT
if ! python3 export/export.py "$STAGE" > /tmp/solve_robodojo_export.out 2>&1; then
  echo "$(ts) export failed, nothing committed:"; tail -20 /tmp/solve_robodojo_export.out; exit 1
fi
# everything except .git and export/ comes from the staging dir
rsync -a --delete --exclude=/.git --exclude=/export/ --exclude=/README.md --exclude=/eval_result/ --exclude=/website/ "$STAGE/" "$REPO/"

git add -A
if ! git diff --cached --quiet; then
  big=$(git diff --cached --name-only --diff-filter=AM -z | xargs -0 -r stat -c '%s %n' 2>/dev/null | awk '$1 > 10000000')
  if [ -n "$big" ]; then
    echo "$(ts) not committed, files over 10 MB:"; echo "$big"; git reset -q; exit 1
  fi
  if ! bash export/secret_scan.sh; then
    echo "$(ts) not committed, secret scan found something (locations above)"; git reset -q; exit 1
  fi
  n=$(git diff --cached --name-only | wc -l)
  git commit -q -m "Auto snapshot from kt4, $(date '+%F %H:%M %Z')" -m "$n files changed." \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  echo "$(ts) committed $(git rev-parse --short HEAD), $n files"
fi

git fetch -q origin 2>/dev/null
ahead=$(git rev-list --count origin/main..main 2>/dev/null || echo 1)
if [ "$ahead" -gt 0 ]; then
  if git push -q origin main 2>/tmp/solve_robodojo_push.err; then
    echo "$(ts) pushed $(git rev-parse --short HEAD) ($ahead commit(s))"
  else
    echo "$(ts) push failed:"; tail -5 /tmp/solve_robodojo_push.err; exit 1
  fi
else
  echo "$(ts) nothing to push"
fi
