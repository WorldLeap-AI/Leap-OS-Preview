#!/usr/bin/env bash
# Scan this repo's working tree for secrets. Prints file:line and the kind of match, never the value.
# Exit 0 if nothing found, 1 otherwise.
cd "$(dirname "$0")/.." || exit 2
declare -A PAT=(
  [hf_token]='hf_[A-Za-z0-9]{30,}'
  [github_token]='(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})'
  [aliyun_ak]='LTAI[A-Za-z0-9]{12,}'
  [aws_ak]='AKIA[0-9A-Z]{16}'
  [private_key]='-----BEGIN [A-Z ]*PRIVATE KEY-----'
  [openai_anthropic]='sk-(ant-)?[A-Za-z0-9_-]{32,}'
  [wandb]='WANDB_API_KEY *= *[^ $]{8,}'
  [generic_assign]='(api[_-]?key|secret|passw(or)?d|access[_-]?key|auth[_-]?token)["'"'"' ]*[:=] *["'"'"'][^"'"'"' ]{12,}["'"'"']'
  [url_with_password]='[a-z]+://[^/ :@]+:[^/ @]{6,}@'
)
total=0
for k in "${!PAT[@]}"; do
  hits=$(grep -rInE --exclude-dir=.git --exclude=secret_scan.sh "${PAT[$k]}" . 2>/dev/null | cut -d: -f1,2)
  [ -z "$hits" ] && continue
  n=$(printf "%s\n" "$hits" | wc -l)
  total=$((total + n))
  echo "secret_scan: $k $n hit(s)"
  printf "%s\n" "$hits" | head -20 | sed 's/^/    /'
done
[ "$total" -eq 0 ]
