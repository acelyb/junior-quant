#!/bin/sh
# 安装公开仓库守卫（pre-commit + commit-msg + message 模板）
# 在公开仓库根执行：sh scripts/install_guard.sh
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if git config --get core.hooksPath >/dev/null; then
    echo "已配置 core.hooksPath，请核对现有钩子后再安装。" >&2
    exit 1
fi
hooks=$(git rev-parse --git-path hooks)
for hook in pre-commit commit-msg; do
    if [ -e "$hooks/$hook" ] || [ -L "$hooks/$hook" ]; then
        echo "$hooks/$hook 已存在，保留原钩子。请参阅 docs/code-quality.md。" >&2
        exit 1
    fi
done
mkdir -p "$hooks"

# 1) pre-commit：路径 + 内容检查
printf '#!/bin/sh\nexec python3 scripts/guard_public.py\n' > "$hooks/pre-commit"
chmod +x "$hooks/pre-commit"

# 2) commit-msg：message 检查
printf '#!/bin/sh\nexec python3 scripts/guard_public.py --msg-only "$1"\n' > "$hooks/commit-msg"
chmod +x "$hooks/commit-msg"

# 3) message 模板
git config commit.template .gitmessage

echo "✓ 公开仓库守卫已安装"
echo "  .git/hooks/pre-commit   路径 + 内容检查"
echo "  .git/hooks/commit-msg   commit message 检查"
echo "  commit.template         .gitmessage"
echo
echo "  绕过（慎用）：git commit --no-verify"
