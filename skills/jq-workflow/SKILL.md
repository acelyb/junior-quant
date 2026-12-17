---
name: jq-workflow
description: 在 junior-quant 中编写或审查 Python 代码、创建分支、准备提交、推送、检查 GitHub PR 冲突或合入时使用。包含 Google Python 风格、公开内容边界和模块化提交规范。
---

# 工作范围与提交检查

在用户指定的检出目录运行 `git rev-parse --show-toplevel`、`git status -sb` 和 `git branch -vv`，确认当前仓库与分支。仅在指定范围内改动，保留用户已有修改。对于可逆且明确授权的任务，自主完成实现、验证和记录。需要用户决定时说明具体缺口。

## Google Python 编码与审查规范

新增和修改的 Python 源码、脚本及测试遵循 [Google Python Style Guide](https://google.github.io/styleguide/pyguide.html)。编写和审查时逐项核对以下规则。

- **排版**  每级缩进用 4 个空格，每行最多 80 个字符，按指南保留长 URL 等例外。长表达式用括号隐式续行。每行写一条语句。
- **命名**  模块、函数、方法和变量用 `snake_case`，类用 `CapWords`，模块级常量用 `UPPER_SNAKE_CASE`，内部名称用单下划线前缀。名称应说明用途，避免含义不明的缩写。
- **导入**  在文件顶部依次放标准库、第三方库、项目内模块，各组用空行分隔，组内按模块名排序。优先导入模块，避免通配符导入。
- **接口与文档**  为新增或变更的公共函数和方法标注参数及返回类型。模块、公共类和公共函数使用三双引号文档字符串，首行概括用途。按需用 `Args:`、`Returns:` 或 `Yields:`、`Raises:` 说明调用约定、单位、返回值和异常。注释解释设计理由和边界条件。
- **实现**  函数职责单一，复用已有逻辑。避免可变默认参数。缩小 `try` 范围，捕获能处理的具体异常，保留异常上下文。用 `with` 管理文件等资源。

本仓验收时逐项检查本次差异，保留现有调用约定，避免顺带重排无关代码。按 [调试指南](../jq-debug/SKILL.md) 运行受影响的测试。仓库已配置的格式和静态检查按配置执行，缺少自动检查时人工复核并说明覆盖范围。`git diff --cached --check` 仅用于检查空白等补丁问题。

## 从新分支到合入

一次任务用一个短期分支。独立任务通常合入 `main`，依赖未合入的修复时先合入对应修复分支，验证后再单独发起修复分支到 `main` 的 PR。核验时报告结果，推送、创建或合并 PR、改写已发布历史按用户明确指示执行。

1. **确定起点。** 检查 `git status -sb`，保留已有工作。用 `git fetch --no-recurse-submodules origin` 更新远端跟踪引用。在干净的工作区执行 `git switch --no-track -c <新分支> origin/<目标分支>`。已合入的短期分支留作历史，下次从最新目标新建分支。
2. **逐项提交。** 按下文检查公开边界、测试和提交信息。分开提交独立改动。涉及版本依赖时，先完成上游合入，核实目标分支中实际生效的版本，再单独提交依赖更新。GitHub 的 `Rebase and merge` 会给提交分配新编号。
3. **推送前检查。** 刷新远端引用后，运行 `git rev-list --left-right --count origin/<目标分支>...HEAD`。左侧是落后的提交数，右侧是新增数。用 `git log --merges origin/<目标分支>..HEAD` 查分支内的合并提交，`git diff --stat origin/<目标分支>...HEAD` 核对范围。目标有新提交或历史分叉时先检查变化及冲突。需要重整已发布历史时，优先从最新目标新建替代分支，按模块移入预期改动，核对差异并重跑测试。
4. **推送和开 PR。** 用 `git push -u origin <新分支>` 发布。GitHub 的 `base` 选接收改动的目标分支，`compare` 选刚推送的新分支。在 `Files changed` 复核改动，填写变更内容和验证结果。已有 PR 时推送到同一源分支会更新该 PR。
5. **核实能否合入。** 用 `gh repo view --json mergeCommitAllowed,rebaseMergeAllowed,squashMergeAllowed` 确认允许的按钮。当前仓库仅开放 `Rebase and merge`，按下方命令核对 `base`、`head` 和 `rebaseable`。该字段为 `null` 时稍后重查，为 `false` 时先解决逐笔重放的冲突。`mergeable=true` 只说明普通合并可行。确认 `rebaseable=true`、所需检查和审批通过后，选择 `Rebase and merge`，再点 `Confirm rebase and merge`。
6. **合入后核对。** 再次抓取远端，检查 PR 显示 `Merged`，用 `git log -1 --oneline origin/<目标分支>` 核对目标版本。记录实际合入的提交号。替代 PR 合入后再关闭被替代的 PR。仓库可自动删除源分支，下一轮从目标分支重新开始。

在仓库目录中执行以下命令，把 `123` 换成 PR 编号。未安装 GitHub CLI 时在 PR 页面核对分支、检查结果和合并按钮提示。

```bash
gh api 'repos/{owner}/{repo}/pulls/123' \
  --jq '{base: .base.ref, head: .head.ref, mergeable, rebaseable, mergeable_state}'
```

## 公开内容边界

公开改动只包含通用框架接口、教学示例和能独立复现的操作。排除专有实现、策略配置、研究数据与结论，包括可能在注释、测试、帮助文字、路径、链接或提交说明中泄露的细节。示例使用仓库自带配置和合成数据。在仅含公开文件的检出中复查可用性。

## 提交

1. 仅暂存本次改动的明确路径。用 `git diff --cached --name-status`、`git diff --cached` 和 `git diff --cached --check` 核对文件、内容与格式。运行 `python scripts/guard_public.py` 复查公开边界，发现问题先调整改动范围。
2. 标题使用 `type(scope): 简短说明`，`scope` 必填，写实际模块。例如 `feat(factors): 增加因子注册接口`、`fix(data): 修复日期解析`。一个提交聚焦一个改动，省略冗长过程说明和 `Co-Authored-By`。
3. 提交后用 `git log -1 --format=%B` 和 `git status -sb` 检查提交信息与剩余修改。仅在本次用户授权的范围内进行远端操作。
