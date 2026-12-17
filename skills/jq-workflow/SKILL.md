---
name: jq-workflow
description: 在 junior-quant 中开始修改、检查工作范围、同步研究分支或准备 Git 提交时使用。包含公开内容边界、模块化提交格式和提交前核对方法。
---

# 工作范围与提交检查

在用户指定的检出目录运行 `git rev-parse --show-toplevel`、`git status -sb` 和 `git branch -vv`，确认当前仓库与分支。仅在指定范围内改动，保留用户已有修改。对于可逆且明确授权的任务，自主完成实现、验证和记录。需要用户决定时说明具体缺口。

## 分支与发布

核实远端基线时，用 `git ls-remote origin refs/heads/<目标分支>` 核对最新提交。远端跟踪引用过期时先 `git fetch origin`，再运行 `git merge-base --is-ancestor origin/<目标分支> HEAD`。退出码 0 表示已包含目标历史。用 `git rev-list --left-right --count origin/<目标分支>...HEAD` 报告落后与领先数量。核验任务止于报告结果，实际合并、推送或改写已有提交按用户明确指示执行。

## 公开内容边界

公开改动只包含通用框架接口、教学示例和能独立复现的操作。排除专有实现、策略配置、研究数据与结论，包括可能在注释、测试、帮助文字、路径、链接或提交说明中泄露的细节。示例使用仓库自带配置和合成数据。在仅含公开文件的检出中复查可用性。

## 提交

1. 仅暂存本次改动的明确路径。用 `git diff --cached --name-status`、`git diff --cached` 和 `git diff --cached --check` 核对文件、内容与格式。运行 `python scripts/guard_public.py` 复查公开边界，发现问题先调整改动范围。
2. 标题使用 `type(scope): 简短说明`，`scope` 必填，写实际模块。例如 `feat(factors): 增加因子注册接口`、`fix(data): 修复日期解析`。一个提交聚焦一个改动，省略冗长过程说明和 `Co-Authored-By`。
3. 提交后用 `git log -1 --format=%B` 和 `git status -sb` 检查提交信息与剩余修改。仅在本次用户授权的范围内进行远端操作。
