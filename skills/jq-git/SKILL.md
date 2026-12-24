---
name: jq-git
description: 在 junior-quant 创建分支、提交、推送、创建或更新 PR/MR、检查冲突、合入 main 或核验合入结果时使用。支持“全流程合入”和“两仓全流程合入”。按用户授权执行单步或完整 Git 流程。
---

# 从新分支到合入

先读[开发工作流](../jq-workflow/SKILL.md)。操作远端前用 `git remote -v` 和 `gh repo view --json nameWithOwner` 核对目标仓库。以下命令在本仓根目录执行，尖括号内容替换为实际值。

## GitHub 认证与传输

默认优先用 GitHub CLI，复用已有登录。先用 `gh auth status --hostname github.com` 核对当前账号，仓库、PR、检查与 API 用 `gh`。Git 抓取和获准的推送也优先复用 `gh auth git-credential`。即使 origin 使用 SSH，也只在本次命令中切到 HTTPS，不改远端、全局配置或系统凭据。

```bash
github_git() (
  export GH_PROMPT_DISABLED=1 GIT_TERMINAL_PROMPT=0 GIT_ASKPASS=false
  repo=$(gh repo view --json nameWithOwner -q .nameWithOwner) || exit 1
  url="https://github.com/$repo.git"
  origin=$(git remote get-url origin) || exit 1
  case "$origin" in
    "$url"|"${url%.git}"|"git@github.com:$repo.git"|"git@github.com:$repo") ;;
    *) exit 1 ;;
  esac
  test "$(git remote get-url --push --all origin)" = "$origin" || exit 1
  git -c "url.$url.insteadOf=$origin" -c credential.helper= \
    -c 'credential.helper=!gh auth git-credential' "$@"
)
github_git fetch --no-recurse-submodules origin
```

如有不同的推送地址、额外 URL 重写或仓库不匹配，先核实实际目标。凭据失效或权限不足时停止需要认证的步骤，一次说明所需登录或授权，不循环请求密码或 SSH 口令。不要打印、记录或在 URL 中嵌入令牌。

发布前用 `git log --oneline origin/main..HEAD -- .github/workflows/` 检查每笔待推送提交，目标分支不同则替换 `main`。若涉及工作流文件，提前核对 GitHub CLI 当前 OAuth 登录的 `workflow` 权限。缺少时提示用户在本机执行一次 `gh auth refresh -h github.com -s workflow`。外部令牌按其授权方式核对工作流写权限。授权后刷新远端并复核源、目标及已有 PR，从受阻步骤继续。保留工作流变更与原提交序列。

## 确认授权

一次可授权多项操作，做到最后一项就停。仓库、改动和目标明确时，已授权的步骤无需重复询问。询问流程或同意完善技能不授权发布。“继续”沿用已有授权，不扩大范围。

两条简写仅在用户明确要求执行时生效。目标分支默认是 `main`，用户另有指定时按指定分支执行。仓库或改动范围不明确时先问清。重复执行前核对已完成的步骤，避免重复提交或创建 PR。

| 用户指令 | 执行到哪一步 |
| --- | --- |
| **全流程合入** | 对本次改动涉及的每个仓库提交、推送、创建或复用 PR，检查通过后按依赖顺序合入并逐笔核验。包括同步本次改动所需的依赖版本。 |
| **两仓全流程合入** | 沿用原指令，按“全流程合入”处理。 |
| **仅对指定仓库全流程合入** | 只操作指定仓库。若其他仓库仍需同步版本，在交付时说明。 |
| 修改、测试 | 在开发分支完成修改和验证，保留本地差异，不自动提交。 |
| 提交 | 只在本地提交。 |
| 推送、提交并推送 | 仅推送对应开发分支。要求提交时先提交。已有同源 PR 会随之更新，不新建或合并 PR。 |
| 创建 PR/MR | 为已推送的分支创建或复用 PR，填写变更和验证结果，检查后返回链接。若还需推送且未获授权，先说明缺口。 |
| 准备合入、检查能否合入或有无冲突 | 只检查并报告差异、冲突和检查状态，不据此创建或合并 PR。 |
| 确认合入 | 仅合并用户明确确认的 PR 到指定目标分支。 |
| 创建 PR 并合入 main | 为已推送的分支创建或复用 PR，检查通过后合入并验证。 |
| 提交、推送、创建 PR 并合入 main | 依次完成本次改动的全部步骤，包括合入后的逐笔核验。 |

“提交推送”等同于“提交并推送”。单说“合入”只授权合入已明确的 PR。

`main` 默认只通过 PR/MR 合入。无冲突、CI 通过、审批通过或平台允许合并都不能代替用户确认。未经确认不得合入或启用自动合并。直接推送 `main` 或删除远端分支均需单独明确授权。合入后不主动删除源分支。

执行“全流程合入”时，先合入上游改动并逐笔核验，再用实际合入的版本更新依赖。即使下游只有版本变化，也要完成其提交、推送、PR、合入和核验。上游已合入时先确认对应版本，跳过已完成的步骤。无需同步版本时只处理本次有改动的仓库。排除无关提交和工作区改动。

## 阶段性合入

用户确认了具体的分阶段合入方案后，按该方案的范围和顺序执行。单纯询问能否合入只做评估。每次发布前用 GitHub CLI 复用现有登录，核对最新目标和远端源分支，已有 PR 优先复用。

1. 在开发分支记录本地和远端基线、已有提交与未提交文件（含未跟踪文件）。变基前逐仓备份，变基后核对每笔提交、恢复的文件及重叠修改。保留备份至核验完成。已发布历史有分叉时优先另建分支保留原序列，不自动强推。
2. 审查基线以来的提交和工作区差异，按独立改动拆分提交，保留未完成工作的边界。新文件也要做整文件格式、类型和回归检查。核对目标分支新改动对接口、结果和文档的影响。
3. 从工作流实际检出的版本确定依赖顺序。上游接口先单独走 PR，核实逐笔合入后，下游固定到实际生效的完整 SHA，重跑对应检查再合入。回写依赖指针时从最新目标新建分支，单独提 PR，避免已变基的源提交重复进入历史。
4. 每阶段都按下文检查授权、CI、审批及逐笔合入结果。记录每个 PR 的源序列、实际落点和未发布项。失败时先查原因，恢复时从首个未完成步骤继续。

## 开发和发布

按授权选择步骤。仅推送时核对已有提交，不新增提交。提交前检查暂存区，已有无关改动时保留原状，隔离本次改动后再提交。

1. **新任务。** 保留已有工作，执行 `github_git fetch --no-recurse-submodules origin`。除非用户指定其他基线，在干净的工作区用 `git switch --no-track -c <新分支> origin/main` 创建短期分支。继续已有任务时先核实当前开发分支。
2. **提交与推送前检查。** 按[公开内容边界](../jq-workflow/SKILL.md#公开内容边界)检查改动，按[分级验收](../jq-validation/SKILL.md)验证，再按[提交检查](#提交检查)核对暂存内容和提交信息。推送前刷新远端引用，用 `git rev-list --left-right --count origin/<目标分支>...HEAD` 查看落后数和新增数，用 `git log --merges origin/<目标分支>..HEAD` 和 `git diff --stat origin/<目标分支>...HEAD` 核对历史与范围。目标有更新或历史分叉时先检查变化及冲突。不要为同步目标分支额外创建合并提交。
3. **发布开发分支。** 获准推送后核对源分支，用 `github_git push -u origin <开发分支>` 发布。涉及依赖时，确认所引用的版本已可从上游获取。
4. **创建 PR。** 获准后先按源仓库、源分支和目标分支查找打开的 PR。复用匹配项，没有才用 `gh pr create --base <目标分支> --head <开发分支> --title "<标题>" --body "<说明>"` 新建。填写变更、验证结果和未验证范围。核对 GitHub 的 `base` 是目标分支、`compare` 是已推送的开发分支且 SHA 与预期一致，在 `Files changed` 复核改动。说明依赖关系，公开描述遵守[公开内容边界](../jq-workflow/SKILL.md#公开内容边界)。
5. **检查合入条件。** 用 `gh repo view --json rebaseMergeAllowed` 核实允许变基，再核对分支规则、PR 源和目标、检查与审批。下方查询中 `rebaseable` 为 `null` 时稍后重查，为 `false` 时报告无法逐笔变基。`mergeable=true` 不能替代该检查。
6. **合入前复核。** 按[保留每一笔提交](#保留每一笔提交)核对源提交。等待必要的 CI 和审批完成，核对最新源 SHA 上的结果。检查失败、存在冲突、审批不满足或无法确认规则时停止合入，不绕过保护。源或目标 SHA 变化时重新核对差异、授权范围和检查结果。`--match-head-commit` 只锁定源版本。
7. **执行与核验。** 用户明确确认合入后，复核 PR 和目标分支。若平台要求排队或自动合并，先停下核查，不自行入队或启用自动合并。否则用 `gh pr merge <编号> --rebase --match-head-commit <源SHA>` 锁定已核对的源版本，再按[保留每一笔提交](#保留每一笔提交)逐笔验收。仓库可能自动删除源分支。关闭被替代的 PR 也需用户明确指示。

在仓库目录中执行以下命令，把 `123` 换成 PR 编号。未安装 GitHub CLI 时在 PR 页面核对分支、检查结果和合并按钮提示。缺少必需字段时用 GitHub API 补查。

```bash
gh repo view --json nameWithOwner,rebaseMergeAllowed
gh api 'repos/{owner}/{repo}/pulls/123' \
  --jq '{base: .base.ref, base_sha: .base.sha, head: .head.ref, head_sha: .head.sha, mergeable, rebaseable, merged, merge_commit_sha}'
gh pr checks 123
```

## 提交检查

1. 用 `git add -- <文件>` 仅暂存本次改动的明确路径。用 `git diff --cached --name-status`、`git diff --cached` 和 `git diff --cached --check` 核对文件、内容与格式。按[代码质量指南](../../docs/code-quality.md)运行 `pre-commit run` 和 `python scripts/guard_public.py` 复查公开边界，发现问题先调整改动范围。
2. 标题使用 `type(scope): 简短说明`，`scope` 必填，写实际模块。例如 `feat(factors): 增加因子注册接口`、`fix(data): 修复日期解析`。一个提交聚焦一个改动，省略冗长过程说明和 `Co-Authored-By`。
3. 获准并检查通过后执行 `git commit -m "<标题>"`。提交后用 `git log -1 --format=%B` 和 `git status -sb` 检查提交信息与剩余修改。仅在本次用户授权的范围内进行远端操作。

## 保留每一笔提交

- 独立改动分开提交，修正或撤销时追加提交。不得擅自压缩、丢弃、重排或改写已有提交。授权 PR 变基合入不等于授权本地改写历史或强推。推送已有分支前确认远端旧分支头是本地新分支头的祖先。
- GitHub PR 只用 `Rebase and merge`，允许 SHA 改变，每笔提交须按原顺序独立保留。禁止 `Squash and merge` 和 `Create a merge commit`。若仓库规则不允许逐笔变基或 PR 的 `rebaseable` 不是 `true`，先停下核查，不换用其他方式。
- **合入前**刷新远端引用，在本地保留已核对的 PR 源提交，记录目标和源 SHA。用 `git log --reverse --format='%H %B' <目标SHA>..<源SHA>` 和 PR 提交列表核对数量、顺序、完整提交信息及逐笔改动。发现待合入的本地提交尚未推送、源版本变化、合并提交或可能被跳过的空提交、重复补丁时，先查清再合入。
- **合入后**重新抓取远端，确认 PR 为 `Merged`。从已合入 PR 的 `merge_commit_sha` 定位变基后的末笔提交，确认它在目标分支历史中。用 `git range-diff <目标SHA>..<源SHA> <实际起点>..<末笔SHA>` 比对新旧序列。实际起点是本次变基首笔提交的父提交。核对笔数、顺序、完整提交信息和每笔补丁一一对应，无额外合并提交。若目标分支并发更新，须区分其他改动，不能直接取最新的若干笔代替本次范围。
- 无法确定范围或发现缺失、压缩、额外提交或未解释的差异时，报告并停止后续发布和清理，保留本地源历史。获准删除分支时，先核对其最新版本仍是已验证的源版本，避免误删新增提交。

## 交付

逐笔核验通过后，如需同步本地目标分支，只在工作区干净且可以快进时切换到该分支并执行 `git merge --ff-only origin/<目标分支>`。保留本地分叉和未提交修改，不强制重置。

报告仓库、源分支和目标、提交 SHA、PR 链接、检查与审批结果。合入后附实际末笔 SHA 和逐笔核验结果。未执行或受阻的步骤注明原因。
