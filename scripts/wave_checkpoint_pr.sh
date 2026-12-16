#!/usr/bin/env bash
# wave_checkpoint_pr.sh — Commit a verified Quicksilver optimization wave to a stacked
# checkpoint branch, push it, and open a GitHub PR with the wave's canonical abba.sh
# benchmark & memory ledger.
#
# Usage:
#   scripts/wave_checkpoint_pr.sh \
#     --repo <path> \
#     --remote <origin|fork> \
#     --gh-repo <owner/name> \
#     --branch <feat/quicksilver-waveXX-slug> \
#     --base <base-branch> \
#     --title "<PR title>" \
#     --body-file <path/to/pr_body.md> \
#     [--draft] \
#     -- <files-to-stage...>
set -euo pipefail

REPO=""
REMOTE="origin"
GH_REPO=""
BRANCH=""
BASE="main"
TITLE=""
BODY_FILE=""
DRAFT=""
FILES=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repo) REPO="$2"; shift 2 ;;
    --remote) REMOTE="$2"; shift 2 ;;
    --gh-repo) GH_REPO="$2"; shift 2 ;;
    --branch) BRANCH="$2"; shift 2 ;;
    --base) BASE="$2"; shift 2 ;;
    --title) TITLE="$2"; shift 2 ;;
    --body-file) BODY_FILE="$2"; shift 2 ;;
    --draft) DRAFT="--draft"; shift ;;
    --) shift; FILES=("$@"); break ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$REPO" && -n "$GH_REPO" && -n "$BRANCH" && -n "$TITLE" && -n "$BODY_FILE" ]] || {
  echo "Missing required flags (--repo, --gh-repo, --branch, --title, --body-file)" >&2
  exit 2
}
[[ -f "$BODY_FILE" ]] || { echo "Body file not found: $BODY_FILE" >&2; exit 2; }

cd "$REPO"

CUR_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$CUR_BRANCH" != "$BRANCH" ]]; then
  if git show-ref --verify --quiet "refs/heads/$BRANCH"; then
    git checkout "$BRANCH"
  else
    git checkout -b "$BRANCH"
  fi
fi

if [[ ${#FILES[@]} -gt 0 ]]; then
  git add -- "${FILES[@]}"
else
  git add -A
fi

if ! git diff --cached --quiet; then
  git commit -m "$TITLE"
else
  echo "[wave_checkpoint_pr] No staged diff to commit on $BRANCH; continuing to push/PR."
fi

git push -u "$REMOTE" "$BRANCH"

EXISTING_URL="$(gh pr list --repo "$GH_REPO" --head "$BRANCH" --state open --json url --jq '.[0].url' 2>/dev/null || true)"
if [[ -n "$EXISTING_URL" ]]; then
  echo "[wave_checkpoint_pr] Updating existing PR: $EXISTING_URL"
  gh pr edit "$EXISTING_URL" --title "$TITLE" --body-file "$BODY_FILE"
  echo "$EXISTING_URL"
else
  # shellcheck disable=SC2086
  gh pr create --repo "$GH_REPO" --base "$BASE" --head "$BRANCH" --title "$TITLE" --body-file "$BODY_FILE" $DRAFT
fi
