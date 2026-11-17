set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v gh >/dev/null 2>&1; then
  printf '%s\n' 'Install GitHub CLI first. On macOS: brew install gh'
  exit 1
fi
if ! gh auth status >/dev/null 2>&1; then
  gh auth login --hostname github.com --git-protocol https --web
fi
LOGIN="$(gh api user --jq .login)"
REPOSITORY="${1:-$LOGIN/MotionX}"
if [[ ! "$REPOSITORY" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
  printf '%s\n' 'Expected OWNER/REPOSITORY'
  exit 1
fi
python3 scripts/check_release.py
if [[ ! -d .git ]]; then
  git init -b main
fi
if ! git config user.name >/dev/null; then git config user.name "$LOGIN"; fi
if ! git config user.email >/dev/null; then git config user.email "$LOGIN@users.noreply.github.com"; fi
git add -- README.md LICENSE NOTICE licenses docs configs motionx scripts tests requirements.txt pyproject.toml .gitignore
if ! git diff --cached --quiet; then
  git commit -m 'Package MotionX 15K training and single-image inference'
fi
if gh repo view "$REPOSITORY" --json isPrivate >/dev/null 2>&1; then
  PRIVATE="$(gh repo view "$REPOSITORY" --json isPrivate --jq .isPrivate)"
  [[ "$PRIVATE" == true ]] || { printf '%s\n' 'Refusing to push to a public repository'; exit 1; }
  EXPECTED="https://github.com/$REPOSITORY.git"
  if git remote get-url origin >/dev/null 2>&1; then
    REMOTE="$(git remote get-url origin)"
    [[ "$REMOTE" == "$EXPECTED" || "$REMOTE" == "git@github.com:$REPOSITORY.git" ]] || { printf '%s\n' 'Origin points elsewhere; no push performed'; exit 1; }
  else
    git remote add origin "$EXPECTED"
  fi
else
  if git remote get-url origin >/dev/null 2>&1; then
    printf '%s\n' 'Existing origin requires manual review; no repository created'
    exit 1
  fi
  gh repo create "$REPOSITORY" --private --source . --remote origin --description 'MotionX: Motion Deblurring through Exposure Decomposition'
fi
[[ "$(gh repo view "$REPOSITORY" --json isPrivate --jq .isPrivate)" == true ]]
git push -u origin main
gh repo view "$REPOSITORY" --json url,isPrivate --jq '"Private: \(.isPrivate)\n\(.url)"'
