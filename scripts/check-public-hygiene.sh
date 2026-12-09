#!/usr/bin/env bash
# Fails when the staged diff (default), the whole checkout (--tree), or every commit (--history) contains something
# that must not reach the public repo: private or Tailscale addresses, local machine paths, credential-shaped
# strings, and the owner's private list of names, kept outside this repository: one extended regular expression per
# line, # for comments, read from $PUBLIC_HYGIENE_PATTERNS (default ~/.config/public-hygiene/patterns). Without that
# list the check fails. Contributors without the owner's list set PUBLIC_HYGIENE_PATTERNS=none to apply the built-in
# patterns only. CLAUDE.md lists the rules. Run before every commit and before the first push; nothing can be
# unpublished afterwards.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
SELF=scripts/check-public-hygiene.sh
PRIVATE="${PUBLIC_HYGIENE_PATTERNS:-$HOME/.config/public-hygiene/patterns}"
if [ "$PRIVATE" = none ]; then
  echo "check-public-hygiene: built-in patterns only (PUBLIC_HYGIENE_PATTERNS=none)"
elif [ ! -r "$PRIVATE" ] || ! grep -qvE '^[[:space:]]*(#|$)' "$PRIVATE"; then
  echo "check-public-hygiene: FAIL: no private pattern list at $PRIVATE" \
    "(set PUBLIC_HYGIENE_PATTERNS, or PUBLIC_HYGIENE_PATTERNS=none for the built-in patterns only)"; exit 2
fi
PATS=(
  '(^|[^0-9.])10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}'
  '(^|[^0-9.])192\.168\.[0-9]{1,3}\.[0-9]{1,3}'
  '(^|[^0-9.])172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}'
  '(^|[^0-9.])100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}'
  '/Users/[A-Za-z]'
  '/Volumes/'
  '/home/[a-z]'
  '/private/tmp/'
  '(^|[^A-Za-z0-9])ghp_[A-Za-z0-9]{30,}'
  '(^|[^A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}'
  '(^|[^A-Za-z0-9])gho_[A-Za-z0-9]{30,}'
  '(^|[^A-Za-z0-9])hf_[A-Za-z0-9]{30,}'
  '(^|[^A-Za-z0-9])sk-[A-Za-z0-9_-]{30,}'
  'AKIA[0-9A-Z]{16}'
  'BEGIN [A-Z ]*PRIVATE KEY'
  'xox[bpa]-[A-Za-z0-9-]{20,}'
)
if [ "$PRIVATE" != none ]; then
  while IFS= read -r l; do PATS+=("$l"); done < <(grep -vE '^[[:space:]]*(#|$)' "$PRIVATE")
fi
RE=$(IFS='|'; echo "${PATS[*]}")
# Exempt: the docker bridge gateway (172.17.0.1 is the same on every host), and lines carrying a hygiene-ok marker
# with a reason (fictional addresses inside frozen benchmark prompts).
# 10.0.0.5 is the fictional address in the frozen R156 agentic-ruler prompt; its text is not edited.
EXEMPT='172\.17\.0\.1|hygiene-ok|10\.0\.0\.5'
hits=0
case "${1:-}" in
  --history)
    out=$(git log --all -p -U0 --format='COMMIT %H' -- . ':(exclude)scripts/check-public-hygiene.sh' ':(exclude)CLAUDE.md' \
      | grep -aE "$RE" | grep -avE "$EXEMPT" | head -200)
    [ -n "$out" ] && { echo "$out"; hits=1; }
    ;;
  --tree)
    while IFS= read -r -d '' f; do
      [ "$f" = "$SELF" ] || [ "$f" = "CLAUDE.md" ] && continue
      grep -aInE "$RE" -- "$f" | grep -avE "$EXEMPT" | sed "s|^|$f:|" | grep -a . && hits=1
    done < <(git ls-files -z)
    ;;
  *)
    out=$(git diff --cached -U0 --diff-filter=AM -- . ":!$SELF" ":!CLAUDE.md" \
      | awk '/^\+\+\+ b\//{f=substr($0,7)} /^\+/ && !/^\+\+\+/{print f": "substr($0,2)}' \
      | grep -aE "$RE" | grep -avE "$EXEMPT")
    [ -n "$out" ] && { echo "$out"; hits=1; }
    ;;
esac
if [ "$hits" = 1 ]; then echo "check-public-hygiene: FAIL (see lines above)"; exit 1; fi
echo "check-public-hygiene: OK"
