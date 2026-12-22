#!/usr/bin/env bash
# Run from the repository root. Pre-commit hides unstaged edits for us.
set -euo pipefail

scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
if [[ ${1:-} == --worktree ]]; then
    shift
    # Snapshot the working copy without staging files in the developer's index.
    objects=$(git rev-parse --path-format=absolute --git-path objects)
    export GIT_INDEX_FILE="$scratch/index"
    export GIT_OBJECT_DIRECTORY="$scratch/objects"
    export GIT_ALTERNATE_OBJECT_DIRECTORIES="$objects${GIT_ALTERNATE_OBJECT_DIRECTORIES:+:$GIT_ALTERNATE_OBJECT_DIRECTORIES}"
    mkdir "$GIT_OBJECT_DIRECTORY"
    git read-tree HEAD
    git add -A -- '*.py' pyproject.toml
fi

base=$(git merge-base "${1:-HEAD}" HEAD)
if ! git diff --quiet -- '*.py' pyproject.toml; then
    echo '存在未暂存的 Python 或配置改动。请先用 pre-commit run 检查暂存区。' >&2
    exit 1
fi

diff-quality --violations=ruff.check --compare-branch="$base" \
    --ignore-unstaged --fail-under=100
python -m mypy

# Treat rename destinations as new files so a rename cannot skip checks.
files="$scratch/files"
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
