#!/usr/bin/env bash
# Run from the repository root. Pre-commit hides unstaged edits for us.
set -euo pipefail

base=$(git merge-base "${1:-HEAD}" HEAD)
if ! git diff --quiet -- '*.py' pyproject.toml; then
    echo '存在未暂存的 Python 或配置改动。请先用 pre-commit run 检查暂存区。' >&2
    exit 1
fi

diff-quality --violations=ruff.check --compare-branch="$base" \
    --ignore-unstaged --fail-under=100
python -m mypy

# Treat rename destinations as new files so a rename cannot skip checks.
files=$(mktemp)
trap 'rm -f "$files"' EXIT
git diff --cached --no-renames --name-only --diff-filter=A -z "$base" \
    -- '*.py' > "$files"
new_files=()
while IFS= read -r -d '' path; do
    new_files+=("./$path")
done < "$files"
if (( ${#new_files[@]} )); then
    ruff check -- "${new_files[@]}"
    ruff format --check -- "${new_files[@]}"
    python -m mypy -- "${new_files[@]}"
fi
