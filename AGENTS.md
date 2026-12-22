# junior-quant 开发约定

开始任务先读取 [工作范围与提交检查](skills/jq-workflow/SKILL.md)。在目标目录工作时，遵守该目录就近的项目说明。

修改关键代码时，必须在同一任务中同步更新对应的设计文档和受影响的使用说明。按[模块索引](docs/README.md#各模块负责什么)定位文档，交付前执行[文档同步检查](skills/jq-workflow/SKILL.md#关键代码与文档同步)。

编写、修改或审查 Python 代码时，遵守 [Google Python 编码与审查规范](skills/jq-workflow/SKILL.md#google-python-编码与审查规范)，包括脚本和测试。交付前按[代码变更与交付检查](skills/jq-workflow/SKILL.md#代码变更与交付检查)核对调用方、回归测试和依赖。

高内存任务按[实时预算](skills/jq-workflow/SKILL.md#内存预算与动态调整)安排。主机至少预留总内存的 30% 且不少于 4 GiB，各级有限进程组至少预留 30%。**降载可立即执行，提额须先询问用户并获得明确同意。** 增加并发、线程或批量，提高内存限额或降低预留均适用。

## 提交信息

按 [从新分支到合入](skills/jq-git/SKILL.md) 操作，先确认目标分支，再检查 GitHub 实际允许的合并方式。

提交标题使用 `type(scope): 简短说明`，模块名必填。用一个具体动作说明改动，正文按需补充原因。提交信息中不添加 `Co-Authored-By`，研究读数、策略参数和实验裁决留在研究记录中。

- 类型可用 `feat`、`fix`、`docs`、`refactor`、`test`、`chore` 等。
- `scope` 选实际改动的模块，如 `factors`、`data`、`backtest`、`signals`、`risk`、`portfolio`、`config`、`skills`。跨模块的同一改动选主模块，独立改动分开提交。
- 示例见 `feat(factors): 增加因子注册接口`、`fix(backtest): 修复调仓日计数`、`docs(skills): 补充回测示例`。可用 `git config --local commit.template .gitmessage` 启用编辑器提示。

## 常用操作

按任务读取对应的 `SKILL.md`。命令从仓库根目录运行，使用当前项目的 Python 环境。新环境可用 `python -m pip install -e '.[data,ml]'` 安装框架和可选依赖。示例显式指定 `configs/example.yaml`，替换配置时核对数据和输出目录。

修改或评审变更前，必须按 [jq-validation](skills/jq-validation/SKILL.md) 确定验收等级。交付时报告实际验证结果、未验证范围和遗留风险。

| 任务 | 操作指南 |
|---|---|
| 建分支、提交、推送、创建 PR、检查与合入 | [jq-git](skills/jq-git/SKILL.md) |
| 数据预热、覆盖率检查、冻结缓存 | [jq-update-data](skills/jq-update-data/SKILL.md) |
| 训练模型、检查标签和早停 | [jq-train-ml](skills/jq-train-ml/SKILL.md) |
| 故障定位、运行单测 | [jq-debug](skills/jq-debug/SKILL.md) |
| 走步回测、核对样本外窗口 | [jq-backtest](skills/jq-backtest/SKILL.md) |
| 运行预测、核对目标与持仓 | [jq-predict](skills/jq-predict/SKILL.md) |

技能正文只维护在 `skills/<名称>/SKILL.md`。Claude Code、Codex 和 Antigravity 的项目入口通过相对符号链接共享这些文件。客户端未自动发现时，直接按表中路径读取。新增技能使用同名目录及 YAML 头部的 `name`、`description`，示例仅依赖本仓库可独立使用的接口和示例数据。
