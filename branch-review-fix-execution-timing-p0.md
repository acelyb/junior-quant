# fix/execution-timing-p0 分支审查问题清单

本文保留 find-alpha 提交 `69e7e1c` 在来源分支上的审查记录。2026-12-02 合入时另行修正了复权重放、历史涨跌幅规则、模型元数据和严格只读预热等问题。

- **审查范围**: `main...fix/execution-timing-p0`（50 commits，36 文件，+2296/-170）
- **审查日期**: 2026-11-26（同日完成第二轮独立复核）
- **方法**: 第一轮 7 个查找角度 + 9 个独立验证 agent；第二轮由**全新 agent 从零重跑模拟**复核全部 P0/P1（4 项 P0 崩溃与 P1-5/P1-6 数值问题再次复现），并对此前覆盖较浅的区域（ML 训练链路 / 模型仓库 / 回放路径 / 期货风控 / execution.py）追加查找与对抗验证
- **第二轮复核结论**: P0-1~4、P1-5~10 **全部再次确认**（细节修正见各条目"二轮备注"；P1-7 后经用户澄清期货/股票区间本就不同，降级为配置作用域问题）；原 P2-16 **证伪撤销**；期货风控数学 / 保证金记账 / execution.py 边界（停牌/节假日/零价）经 9 项测试 + 实证核对**干净**；新发现 **3 项 P1 级**（P1-11 涨停误判 / P1-12 基本面静默 0 填充 / P1-13 合同门禁缺 universe，均经数值复现）+ **6 项 P2 级**（#20~25，多数 main 预存且部分 latent），见下方章节；另应用户要求新增**业界流程对照**章节
- **总体结论**: 分支方向合理（数据防改写、fail-loud、PIT 纪律、OOS 边界显式化、信号/回测合同对齐），但 fetcher 层"拒绝静默改写"的改造过度收紧，把正常数据事件变成了永久性失败，**不建议当前状态合入**

---

## P0 — 合并前必须修（数据层常规路径崩溃 / 永久失败）

### P0-1 指数增量更新结构性必崩

- [ ] 待修复
- **位置**: `jq_framework/data/fetchers/fetcher.py:1205`（inc_start = last_date+1）、`:1212`（raise）、`:1218`（`except DataFetchError: raise` 拦掉旧兜底）
- **问题**: 增量起点是缓存最后日期 +1 天，增量与缓存**零重叠是构造保证的**；而 `_append_daily_increment`（`fetcher.py:442`）把零重叠判为失败，新代码将其变成硬抛，且 `except DataFetchError: raise` 拆掉了旧的"增量失败回退缓存，不中断回测"。`get_stock_daily` 为此特意往前压 10 个日历日制造重叠（`:637`），指数路径没有。
- **失败场景**: `index_real_csi300.parquet` 缓存到周五，下个交易日运行（stale ≥ 1 天即走增量路径），源返回周一新行 → `common=∅` → `DataFetchError: 指数重叠数据变化，拒绝覆盖历史 (增量与缓存无重叠日期)`。调用点 `portfolio_runner.py:172`（RSRS 预热）、`walk_forward.py:1326`（基准）均无 try/except，**任何开启 market_timing 的回测在指数缓存过期 1 天后必然崩溃**；且没有任何脚本入口预热指数数据，恢复只能手动删 parquet 或等 30 天走全量。
- **验证**: ✅ mock 模拟复现；main 上同场景 `concat + drop_duplicates` 正常追加。✅ **二轮从零重跑再次复现**：分支 `DataFetchError: 指数重叠数据变化，拒绝覆盖历史: index_real_csi300.parquet (增量与缓存无重叠日期)`，main 同场景 `RETURNED rows=1569`。
- **二轮备注**: `except DataFetchError: raise` 同时拦掉了"源返回空 → 回退陈旧缓存"的旧兜底——即使数据源临时故障返回空，也不再降级用缓存，直接崩。只有缓存陈旧超过 30 天（`full_refresh_days`）才走全量路径自愈。
- **建议修法**: `inc_start` 往回压 N 个日历日制造重叠（与 `get_stock_daily` 的 -10 天同法），让重叠校验有牙；恢复"增量失败回退缓存"兜底。

### P0-2 日线全量路径永久 raise；复权桥接只对位精确数据有效

- [ ] 待修复
- **位置**: `jq_framework/data/fetchers/fetcher.py:334`（桥接 1e-4 门）、`:342`（桥接内再走 merge）、`:451-452`（merge 复验 rtol=atol=1e-12）、`:686`（全量路径永久 raise）、`:1030-1041`（批量吞异常）
- **问题**: main 的全量路径是"无条件重锚自愈"（单源单锚整段一致）；本分支改为"字节级一致（1e-12）或完美比例桥接，否则永久 raise"。桥接的比例门是 1e-4，通过后 `_append_daily_increment` 又以 1e-12 复验 —— 真实 qfq/hfq 价格 2 位小数舍入的比例抖动约 5e-5~5e-3，**永远过不了第二关**。
- **失败场景**: 源修订单根历史 bar（错误打印修正、成交量重述）→ 全量路径抛 `qfq 全量结果无法安全接入既有缓存`，此后每次调用同样失败（恢复 = 手动删 parquet 或 `QUANT_CACHE_DIR` 换目录，无 --force）。除息后真实重锚同样卡死。`get_batch_daily._one` 把异常吞成空 df → 股票静默退出选股池与 IC 截面，回测以缩水 universe 跑完，只留一条 WARN + 失败清单文件。`scripts/qfq_reanchor_smoke.py:45-53` 用精确倍乘合成数据（抖动 ~1e-16），同时骗过两道门，**冒烟测试永远绿**。
- **验证**: ✅ 单 bar 修订场景 mock 模拟复现（volume 100→150 → 永久 raise）；冒烟脚本 mock 恒返回 mult=1.0，永久失败模式从未被执行到。✅ **二轮从零重跑再次复现**。
- **二轮备注**: 真正的普适卡点是 **1e-12 复验**而非 1e-4 比例门——高价股（~1000 元）舍入抖动 ~5.7e-6 能过比例门，但仍死在复验；纯成交量修订（close 不变）比例门直接通过（比例=1），复验时 volume 未被缩放照样失败。另外桥接只缩放 OHLC 不缩放 volume（`:339-341`），凡 volume 有修订必卡死。殊途同归：永久 raise。
- **二轮备注 2（用户约束，改变修法目标）**: 日线同样存在**无法重拉的旧数据**（退市股、源不再提供的历史）→ "拒绝危险写入"作为默认是**正确的**，main 的无条件覆盖自愈也不是目标状态（可能截断/空覆盖不可再生的历史）。真正的缺口是**拒绝之后没有任何保数据的恢复通道**（无 --force/rebase 开关、无对账工具，唯一出口=手动删缓存=毁掉孤本）。另注意 `get_stock_daily` 自己的 docstring（`:546-552`）承诺"检出复权基准漂移→全量重拉刷新基准"，新守卫使该承诺无法兑现。
- **建议修法**: ① 桥接通过比例门后按 1e-4 容差校验缩放后的重叠段（跳过 1e-12 复验），volume 同规则处理；② 为"源修订历史"提供**保数据**的受控恢复通道（显式 rebase 开关 + 写前快照 + 对账日志，快照屏障已有），绝不引导删缓存；③ 全量路径对既有缓存**合并而非覆盖**（保住不可再生的更早历史，与 P2-17 同修）；④ 冒烟数据改成 2 位小数舍入；⑤ 中期治本见下方"业界流程对照"节的 raw+复权因子架构。

### P0-3 分钟缓存永久冻结，盘中过滤层整体静默失效

- [ ] 待修复
- **位置**: `jq_framework/data/fetchers/fetcher_minute.py:173`（raise）、`:182-183`（`except DataFetchError: raise`）、`:184-190`（全量重拉兜底因此不可达）
- **问题**: 分钟增量合并丢掉了 `drop_duplicates(keep='last')`——main 的注释明确写着它用于"自然刷新 qfq 复权基准"；改成字节级相等校验后，除息重锚（新浪分钟源 qfq 序列整体缩放）必然 raise。日线路径为同一场景新增的 `_bridge_adjusted_increment` **没有同步到分钟**，分钟也没有全量刷新路径。
- **失败场景**: 除息 → 重叠 bar 全部 ×0.98 → `分钟缓存重叠数据变化，拒绝覆盖历史 (重叠日期值发生变化)`；raise 发生在任何写/touch 之前，此后每次刷新同样抛错。`get_batch_minute._one`（`:220-228`）吞成空 df → `walk_forward.py:1204` 从 valid_min 剔除 → `filter_by_open_strength` / `filter_by_amplitude` 对 `df=None` 全部 `pass_if_none` 放行，**整个盘中过滤层静默失效而回测表面正常**。除息季会大面积命中。
- **验证**: ✅ mock 模拟复现（×0.98 重锚 → raise）。✅ **二轮从零重跑再次复现**，并确认下游链条：空 df → valid_min 剔除 → 盘中过滤 `pass_if_none` 放行，全程无一处报错。
- **建议修法**: 分钟路径接入同一比例桥接（修好容差后）；兜底改为"合并保旧"——**注意：直接全量重拉会截断滚动窗（~2 月）之外的累积历史，不可作为有缓存时的兜底**；无缓存时才全量写。读路径失败降级返回缓存 + WARN，护栏留在写路径。详见修复计划。

### P0-4 期货合约最新 bar 修订即中止，无自愈

- [ ] 待修复
- **位置**: `jq_framework/data/fetchers/fetcher_futures.py:33`（从 last_date 含端点拉取）、`:126`（raise）、`:132-133`（`except DataFetchError: raise`）
- **问题**: 增量从 `last_date` 含端点拉取（仅 1 天重叠），重叠 bar 的任何值修订（结算价 provisional→final、持仓/成交量修正，合约场景很常见）→ `assert_frame_equal(1e-12)` 失败 → raise；`except DataFetchError: raise` 切断了旧"落全量路径重锚"的自愈。全仓无任何 `DataFetchError` 处理器。
- **失败场景**: `scripts/futures_pipeline.py:70`（stage_fetch 裸循环）与 `futures_walk_forward.py:736` 直接中止整个期货刷新/回测；raise 在任何写/touch 之前，下次运行同样失败，直到该 bar 老化超过 `full_refresh_days=30`。
- **验证**: ✅ 已验证（读取链路 + main 对照）；常规追加（重叠未变）安全，仅修订触发。✅ **二轮从零重跑再次复现**（结算价修订场景）。
- **二轮备注**: 两点加重——① `build_contract_series`（`:315-316`）把单合约异常吞掉后落 X0 主力连续兜底（`:323`），而 X0 拉取（`futures_walk_forward.py:736-737`）同样无守卫，兜底路径也会崩；② 被 `full_refresh_days` 判定"够陈旧"后走的全量路径（`:137-140`）**本身没有任何合并守卫**，直接覆盖——同一文件里增量路径 1e-12 严防死守、全量路径无校验直写，保护语义自相矛盾（与 P2-17 指数全量覆盖是同款问题）。
- **二轮备注 2（用户约束）**: 到期交割合约的数据源可能不再提供，缓存是孤本——"拒绝危险写入"的默认同样成立。修法方向不是放松校验，而是"受控接受修正（快照+对账日志）+ 全量路径补守卫"，让保护前后一致。
- **建议修法**: 合并失败转 rebase 落全量路径（与 `get_stock_daily` 的 `rebase=True` 语义对齐），或对"仅最后 1 个重叠 bar 变化"做受控覆盖并记录；全量路径补上与增量一致的防改写守卫。

---

## P1 — 合并前应修（口径不一致 / 校验缺失 / 工具不可用）

### P1-5 日报止损状态用 T 窗口，回测用 T+1 窗口（同文件双口径）

- [ ] 待修复
- **位置**: `jq_framework/signals/daily_portfolio.py:94`（`_position_status` 传 date=T）、`:113-120`（`_signal_weights` 特意传 as_of+1）、`jq_framework/risk/manager.py:71`（严格 `< date`）、`jq_framework/backtest/walk_forward.py:1670/1844`（filter_stops 传执行日）
- **问题**: `_position_status` 用 T 调 RiskManager，严格 `< date` 窗口止于 T-1 收盘；回测对 T→T+1 腿的 filter_stops 窗口含 T 收盘。同文件的 `_signal_weights` 明知正确约定（传 as_of+1"以包含 as-of 行"），同一份日报对同一股票用了两种窗口口径。项目文档（改进计划.md:221）已把权重路径一模一样的 `<T` vs `<T+1` 记录为已修复 bug，本分支新增代码沿用旧口径。
- **失败场景**: vol 模式止损：计入 T 日收益后波动率下降、close(T) 恰好越过 T+1 窗口阈值但未越过 T-1 窗口阈值 → 日报报 hold，回测次日开盘卖出 → 实盘按报告继续持有回测已止损的仓位。
- **验证**: ✅ 已验证（含 manager.py 语义与项目文档记录）。`check_stop_for_date` 公共助手存在却被绕过。✅ **二轮数值复现**：构造 close(T) 越过 T+1 窗口阈值但未越过 T-1 窗口阈值的场景，日报 hold vs 回测 stop。
- **建议修法**: `_position_status` 改传 T+1（与 `_signal_weights` 一致），并抽公共 per-date 止损预览助手（避免复用 RiskManager 私有内部）；把 T/T+1 约定集中到 `backtest/execution.py` 一处（`ic_redline.py:225` 还有一份独立的 +1 天重述）。

### P1-6 oos_start 无校验：0 窗口 → 不相关 KeyError

- [ ] 待修复
- **位置**: `jq_framework/backtest/walk_forward.py:1333-1336`（直传）、`:99-121`（`_segment_dates`）、`:2148`（`_stats` 崩点）
- **问题**: 新增 `backtest.oos_start` 不做任何校验。超出生数据范围（截断快照 / 年份笔误）时 `windows=[]`，主循环静默跳过，最后死在 `_stats` 的 `pd.DataFrame([]).set_index('date')` 上；`:2150` 的空 nav 守卫因此不可达。
- **失败场景**: `oos_start: '2019-06-01'` 但快照只到 2019-05-31 → `KeyError: "None of ['date'] are in the columns"`（已本地复现）。另外 oos_start 落在 warmup 区间内被静默钳位到 `dates[train_days]`，注册的 OOS 评审窗口标签与配置边界不符。
- **验证**: ✅ KeyError 已本地复现；grep 确认无空窗口守卫。✅ **二轮再次复现**。
- **二轮备注**: 期货引擎在同一位置**有**空窗口守卫（`futures_walk_forward.py:824-826`，空 windows 直接 RuntimeError 报清晰信息）——股票引擎缺的正是这个现成模式，照搬即可。
- **建议修法**: `_segment_dates` 返回空时 fail-loud（明确报"oos_start 超出数据范围"，可直接复用期货侧守卫写法）；钳位发生时打印实际生效的 OOS 起点。

### P1-7 oos_start 作用域不明：期货引擎静默忽略（⬇ 用户确认后降级）

- [ ] 待修复（降级为配置作用域澄清，P2 级处理）
- **位置**: `jq_framework/backtest/futures_walk_forward.py:42`（import `_segment_dates`）、`:822-823`（不传 test_start）、`:698`（读自己的 `futures.start`）
- **问题**: oos_start 只接进股票引擎（`walk_forward.py:1333-1336`，读 `backtest.oos_start` 或 `walk_forward.oos_start`）；期货引擎不读该键，也无任何提示。
- **二轮后修正（用户确认）**: 期货与股票回测区间**本就按设计不同**——期货读自己的 `futures.start/end`（当前配置 2023–2024），股票 2019 OOS 评审不覆盖期货。因此"期货必须对齐股票 oos_start"不成立，原"跨引擎窗口语义分裂"的定性撤销。剩余真实问题是**配置作用域含糊**：键挂在共享配置节下，期货引擎静默忽略，使用者可能误以为全局生效。
- **失败场景（收窄后）**: 仅当未来某次注册评审同时覆盖两引擎、或使用者以为 oos_start 全局生效时，才会出现"期货训练期测试段混进 OOS 成绩单"。
- **验证**: ✅ 代码事实确认；严重性经用户澄清后降级。
- **建议修法**: 把 oos_start 明确为股票引擎作用域（文档/键名），或期货引擎检测到该键时打印"oos_start 不适用于期货引擎"；不需要强制两引擎窗口对齐。

### P1-8 PIT 成分股门禁不可满足，报错指引是死胡同

- [ ] 待修复
- **位置**: `jq_framework/data/fetchers/fetcher.py:926/951`（`point_in_time_supported` 硬编码 False）、`:970-977`（门禁与报错）、`jq_framework/data/fetchers/constituent_history.py:78`（as-of 加载器零生产消费者）、`jq_framework/backtest/walk_forward.py:1081-1084`（门禁接线，默认关）
- **问题**: 门禁同时要求 `point_in_time` 与 `point_in_time_supported`，后者无任何代码路径能产出 True，`require_point_in_time=true` 永远只能 raise；报错推荐的两条补救（攒快照 / 导入生效日期表）都不能让门禁通过——`load_snapshot_as_of` 的唯一调用方是它自己的测试，`test_constituent_provenance.py:56-62` 把不可满足状态钉死在测试里。
- **失败场景**: 用户按报错建议攒一年快照后重跑 → 一模一样的 ValueError。opt-in 默认关（severity 有限），但一旦开启即永久死路；PIT 防护停留在元数据层而非选股入口。
- **验证**: ✅ 已验证。
- **建议修法**: 要么把 `load_snapshot_as_of` 接进 `get_index_constituents` 的选股路径使门禁可满足，要么在报错里如实说明当前不可用；快照积累脚本与门禁之间缺一条闭环时，不应引导用户做无效操作。

### P1-9 审计脚本 `--as-of` 只认 `YYYY-MM-DD 00:00:00`

- [ ] 待修复
- **位置**: `scripts/audit_signal_contract.py:30, 77-79`、`scripts/audit_ml_signal_contract.py:30, 105-108`
- **问题**: 选择字典键是 `str(pd.Timestamp)`（`'2024-09-30 00:00:00'`），成员检查拿用户原始字符串直接 `in`，无归一化；全仓通用的 `YYYY-MM-DD` 写法必然被拒。
- **失败场景**: `--as-of 2024-09-30`（真实调仓日）→ `SystemExit: as_of is not among the backtest rebalance dates`；唯一能过的写法是文档从未提及的 `2024-09-30 00:00:00`。与 `daily_portfolio.py:177`（`pd.Timestamp` 归一化）及本脚本自己的 `--start/--end` 处理不一致。
- **验证**: ✅ 已验证（`python3 -c` 确认 str 格式 + 逐行核对无归一化）。
- **建议修法**: `as_of = pd.Timestamp(args.as_of).strftime('%Y-%m-%d %H:%M:%S')`（或反过来把键格式化为日期字符串），两脚本同修。

### P1-10 `_signal_weights` 是波动率权重归一化的第三份独立实现（已漂移）

- [ ] 待修复
- **位置**: `jq_framework/signals/daily_portfolio.py:121-127`（信号副本）、`jq_framework/backtest/walk_forward.py:1875-1878` 与 `jq_framework/backtest/portfolio_runner.py:219-222`（两份逐字相同的引擎副本）
- **问题**: 信号副本已漂移：per-symbol `try/except→1.0`、`max(...,0)` 钳位、分母剔除非正乘数。本分支为消除 returns 层同类分叉新建了 `backtest/execution.py`，却没把权重块一起收进去。
- **失败场景**: `audit_signal_contract.py:92-116` / `audit_ml_signal_contract.py:136-160` 正是拿信号侧权重对比回测 `execution_weights`（max_abs_weight_diff），`tests/test_daily_portfolio_contract.py:41-59` 又把信号公式钉成第三份 spec——引擎侧任何公式调整都无法传播到信号副本，审计要么报幻影 diff 要么掩盖真 diff。
- **验证**: ✅ 三份实现独立、无互相调用已逐行确认。✅ **二轮 200 组随机输入对照：0 例数值不一致**——因 `vol_weight_multiplier` 内部已 clip 到正值，当前公式差异代数等价；实际分歧只在异常路径（信号侧 try/except→1.0 会吞掉引擎侧会抛的异常）。定性为**潜在漂移（已上膛未击发）**而非当前输出有错。
- **建议修法**: 权重归一化与 `execution_returns` 同址收进 `backtest/execution.py`，三处调用方共享。

---

## 第二轮新增 — P1 级（新区域查找 + 对抗验证确认）

> 第二轮对此前覆盖较浅的区域（每日信号正确性 / 模型仓库 / 回放路径 / ML 训练链路 / 期货风控 / execution.py）追加查找。以下 3 项经独立验证 agent 数值复现确认。**注意归属**：P1-11 的 iloc[-2] 模式、P1-12、P1-13 均为 main 预存；本分支分别新增了"置零逻辑"/扩展了合同校验但未补洞。

### P1-11 涨停判定用"上一可用行"，停牌复牌误封禁；且与回测口径三处分歧

- [ ] 待修复
- **位置**: `jq_framework/signals/daily_portfolio.py:253-260`（`iloc[-2]` 无日期相邻检查）、`:273-275`（executable_weights 置零、**不再归一**）、`:287`；对照 `jq_framework/backtest/limits.py:50-58`
- **问题**: `prev_close = df['close'].iloc[-2]` 取的是**上一可用行**而非上一交易日。长期停牌后复牌日涨幅横跨整个停牌期，轻易超过 9.5%/19.5% 阈值 → 误判涨停 → 权重置零（隐式转现金）。另有三处信号/回测分歧：信号比 **close**、阈值 0.095/0.195、**漏 301 板**；回测比次日 **open**、阈值 0.099/0.199、含 301。
- **失败场景（已复现）**: 停牌 95 天后复牌 +30% → 信号误封禁而回测放行买入；301xxx 涨 12% → 信号封禁、回测不封。长期停牌股最后一行恰为大涨日时也会被持续误封。
- **验证**: ✅ 二轮数值复现。错误方向保守（错过买入、非幻影成交）；`iloc[-2]` 模式 main 预存，置零逻辑本分支新增。
- **建议修法**: 涨停判定加"上一行必须是上一交易日"的日期相邻检查；信号/回测涨停口径（open vs close、阈值、301 板）收敛进 `limits.py` 共享 helper——这正是本分支"信号/回测合同对齐"主题应覆盖而未覆盖的一处。

### P1-12 基本面数据注入失败静默 0 填充，ML 照常打分

- [ ] 待修复
- **位置**: `jq_framework/signals/ml_model_store.py:177-186`（`except Exception: print`）、`jq_framework/data/fetchers/fetcher_fundamental.py:186, 202-203`（失败**按设计返回空 df，连异常都不抛**）、`jq_framework/factors/composite_ml.py:58-72`（NaN→列均值→0 填充）、`private/jq_alpha/factors/value_ep.py:24-28`
- **问题**: 基本面抓取失败 → 空 df → 因子 calc 返回 None → 特征列全 NaN → 0 填充 → `predict` 照常出分。生产配置 3 个基本面因子 + `weighting: ml`，**路径现行 active**。合同校验只比 factor_specs 身份，看不见值级退化；`ic_redline` 只在训练时跑，服务侧无守卫。read_only 模式（审计/回放）下空数据是常态。行业注入有同款吞异常（`:162-169`），但 `industry_neutral: false` 当前 latent。
- **失败场景（已复现）**: value_ep 列 `[0,0,0,0,0]`，5 只股票全部照常出分，无任何报错。
- **影响**: 基本面源故障 / read_only 缺缓存的日子，模型静默退化成"纯价量模型"，日报表面正常——与本分支 fail-loud 的目标直接相悖。
- **建议修法**: 基本面因子覆盖率低于阈值时 fail-loud，或至少在结果/diag 里显式标注降级；0 填充事件必须留痕。

### P1-13 模型合同门禁不校验 universe / industry_neutral（换池静默通过）

- [ ] 待修复
- **位置**: `jq_framework/signals/ml_model_store.py:253-339`（校验清单）、`private/experiments/train_ml_daily.py:148`（meta 记录了 universe 但加载时**从不读取**）
- **问题**: 门禁共 6 项检查（目录存在 / 拒未来模型与未来价格 / factor_specs 身份 / 三项新鲜度），唯独不比 `meta['universe']` 与当前 serving universe；`industry_neutral`（改变特征**值**）既不记录也不校验。
- **失败场景（真实 LightGBM artifact 复现）**: 训练 universe=csi300 vs 服务 csi1000 → 加载**通过**；industry_neutral false→true → **通过**；改因子参数 → 正确拒绝（specs 门本身有效）。无任何其他守卫能在服务侧拦住换池（ic_redline 只评训练池）。
- **验证**: ✅ 二轮复现。main 预存；触发需改配置，当前 latent，但缺口恰在本分支强化的合同校验层。
- **建议修法**: `load_model_artifact` 增加 universe 一致性比对；meta 记录 industry_neutral 并纳入比对。

---

## P2 — 清理与设计观察（不阻塞合并，建议排期）

| # | 位置 | 问题 | 建议 | 状态 |
|---|------|------|------|------|
| 1 | `fetcher.py:1030-1041` + 各 fetcher `read_only` | read_only 未命中在批量层被吞成空 df，静默缩池仅靠 WARN + 失败清单的人工协议；与 fail-loud 目标相悖（单只调用会 kill 整跑，批量不会） | 批量层把 `StrictCacheMiss` 与网络失败区分：read_only 缺失应升级为整体失败或明确标注结果不可采信 | PLAUSIBLE（吞异常语义为 main 已有，分支文档已记录该取舍） |
| 2 | `fetcher.py:612` 等 12 处 | 4 行只读守卫（命中即读 / 未命中 raise）在 4 个 fetcher 文件复制 12 份，其中一处已长出 `skip_missing` 特例其余没有 | 抽 `_read_only_parquet(path)` helper，与 `_atomic_write_parquet` 同级共享 | 已核对代码 |
| 3 | `fetcher.py:93-117` vs `:433-454` | `_assert_raw_append_only` 与 `_append_daily_increment` 重复实现重叠校验核心（同容差 assert_frame_equal），且每次 raw 写重读全量 parquet 二次校验（调用方内存里已有同一 frame） | 抽 `_overlap_unchanged(old, new, cols)` 共享；传入内存 frame 跳过重读 | 已核对代码 |
| 4 | `backtest/execution.py:37`（调用点 `walk_forward.py:1739/1924`、`portfolio_runner.py:199`） | `execution_returns` 每天对每只持仓做 3 次全列布尔扫描 + 物化全历史副本，只为读一个 close；每天都被三个引擎调用 | 预建 per-symbol date→row 索引（set_index/searchsorted），一次 O(log n) 查价；attribution legs 按需构造 | 已核对代码 |
| 5 | `fetcher.py:937, 941`（每次启动 `walk_forward.py:1077-1078`） | `describe_index_constituents` 全量读 parquet 只为读列名和行数，复合池每根多读 2 遍 | 用 parquet metadata（`pyarrow.parquet.read_schema`）或 `columns=[]` | 已核对代码 |
| 6 | `factors/composite_ml.py:135`（`daily_portfolio.py:199` 无 series_caches） | neutralize_size 开启时 `_build_cs_map` 把整个因子集截面重算一遍，只为取 size 族 | 复用 `_build_feature_matrix` 已算截面，或只对 size 族因子计算 | 已核对代码 |
| 7 | `constituent_history.py:96` | `load_snapshot_as_of` 逐个打开目录下全部快照 parquet 找 ≤as_of 最新一份，而日期已在文件名（字典序可排） | 从文件名解析日期，只读选中的那份（与 P1-8 闭环时一并做） | 已核对代码 |
| 8 | `composite_ml.py:132-134`、`walk_forward.py:1991-1996`、`daily_portfolio.py:197` | neutralize_size 一个布尔三种配置拼写、两处兼容映射 | 收敛为一种拼写，一处解析 | 已核对代码 |
| 9 | `daily_portfolio.py:262` | `as_of` 参数中途被重赋为派生值，覆盖调用方传入的回放截止日（`result['as_of']` 在 `:189` 已先行捕获，但后续插入代码会拿到派生值） | 用独立局部变量（如 `weight_as_of`） | 已核对代码 |
| 10 | `constituent_history.py:52`、`fetcher.py:359` vs `:239-269` | 原子写模式三处复刻（`write_snapshot`、`_record_bridge` 各自仿写 `_atomic_write_parquet`/`_record_anchor`），错误策略已漂移（bridge 版吞一切异常） | 抽 `_atomic_write_parquet` / `_atomic_write_json` 共享 core | 已核对代码 |
| 11 | `audit_signal_contract.py:85`、`audit_ml_signal_contract.py:87, 123` vs `ml_model_store.py:65-82` | 两个审计脚本互抄大段代码（选择提取 / argparse / 环境固定），且 fetch-start 公式硬编码 `252*1.6` 而 `serving_train_start(cfg)` 已从配置计算同一公式——配置改了审计还在对旧缓存键做"验证" | 抽 `scripts/audit_common.py`；调用 `serving_train_start(cfg)` | 已核对代码 |
| 12 | `fetcher_consensus.py:135` | 共识数据仍走 `pd.concat + drop_duplicates(keep='last')` 直写——本分支宣布不可容忍的历史改写模式在共识缓存上原样保留；`_assert_raw_append_only` 仅对 `stock_<6digit>__` 键生效 | 共识/资金流缓存纳入 `_append_daily_increment` 范式，或显式豁免并记录理由 | 已核对代码 |
| 13 | `fetcher.py:296, 359` | `.adjustment_bridges.json` 由 `_record_bridge` 写、全仓无读取方；桥接是永久双坐标逻辑，无漂移检测、无 raw 基线交叉校验 | 加桥接日志的读取方（审计/对账），或冻结期后清理 | 已核对代码 |
| 14 | `walk_forward.py:840-848` vs `:867-902` | refit_full_sample 管线在单 seed / 多 seed 两分支重复（Dataset 构造、refit、n_train 三元），guard 文本已开始漂移 | 提升 `use_full = refit_full_sample and val_set is not None` 共享 | 已核对代码 |
| 15 | `daily_portfolio.py:66-94` vs `manager.py:191-203` | `_position_status` 复用 RiskManager 私有内部且 `_rolling_vol`/`_hold_days` 与 `_decide_exit` 内部各算两遍 | 并入 P1-5 修复（抽公共 per-date 助手） | 已核对代码 |
| 16 | ~~`walk_forward.py:1219` vs audit 脚本~~ | ~~augmented 因子 family/layer 两侧传播不一致~~ **二轮证伪撤销**：方向记反了（实际是回测侧丢弃、生产侧保留），且生产 size 因子在 config 里自带 `family: size` + 代码有 name 兜底（`composite_ml.py:142`），audit 委托生产路径取 specs，无现实影响。残留仅为"合同不含 family/layer"的卫生问题 | 若未来新增依赖 family 的后处理，把 family/layer 纳入共享合同 | ❌ REFUTED（二轮对抗验证） |
| 17 | `fetcher.py:1226-1229` | **main 已存在的问题**（非本分支引入，但在被改函数内、可达性高）：指数全量路径按调用方 `[start,end]` 覆盖共享缓存，截断更早历史；历史回测场景 `days_since<0` 直落全量，30 天 stale 后即触发 | 全量路径对既有缓存做合并而非覆盖 | 已验证为主分支预存 |
| 18 | `backtest/execution.py:70`（注释 `:67-69`） | 两腿收益用乘法复合 `(1+r1)(1+r2)-1`，注释声称与"逐日净值连乘"一致，实际存在交叉项 r1·r2：极端日（两腿各 ±10%）单持仓贡献偏差 ~1%，legs 归因与 nav 不再可对账 | 改为加法合成 r1+r2（与逐日 nav 差分一致），或如实改注释并接受近似 | ✅ 二轮实证复现（构造输入：复合 0.0 vs 期望 +0.01）；日常小收益下误差 ~1e-4 量级，低危 |
| 19 | `risk/futures_risk.py:196` | gross 敞口计算混用两种 NAV 来源的 fail-safe 分支，特定路径下保证金占比分母口径不一致 | 统一 NAV 来源 | ⚠️ 潜在（二轮确认无现行触发路径，期货风控其余数学/记账 9 项测试全过） |
| 20 | `daily_portfolio.py:168` + `ml_model_store.py:163` | **回放幸存者偏差**：`--as-of` 回放用**当日**成分股 + 当日行业映射截断价格回放历史；输出无任何警告。PIT 快照零生产消费者且目录为空（2026-11-19 才开始积累，无 2019 成员）。文档已登记（已知口径偏差.md §6），但回放结果不体现。"ML 未来模型泄漏"子项**证伪**：`ml_model_store.py:276-277, 303-304` 会拒绝未来模型与未来价格 | 回放输出加"成分为当日快照，含幸存者偏差"警告；与 P1-8 一起闭环 PIT | ✅ 二轮确认（对历史回放 ACTIVE；main 预存、文档已知） |
| 21 | `walk_forward.py:779`（主拆分）/ `:639`（CV）vs `factors/ic.py:29-37` | **purge 单位错配**：隔离间隔按市场日历日、标签按个股自身 bar 数——停牌股"已 purge"的训练行标签可伸进验证窗（已复现：label 结束日落在 val 窗内）。轻度乐观偏差 → best_iter 略偏大，3-seed 中位数平滑。**train/test 边界独立验证干净，非测试集泄漏** | purge 按实际标签结束日（own-bar→market-date 映射）计算 | ✅ 二轮复现（ACTIVE 但二阶小量；main 预存） |
| 22 | `walk_forward.py:486, 514-517` vs `feature_engineering.py:116-119`；`walk_forward.py:519-521, 737-745` vs `feature_engineering.py:121-134`；训练池 vs 服务池 | **FE 训练/服务偏斜三件套**：① state 列 NaN 训练填全训练期均值（复现 0.55）vs 服务填 0.0；② 交互列的操作数被特征选择删掉时服务侧静默 0 填充（复现 0.24 vs 0.0）；③ state 截面聚合在训练/服务不同股票池上计算（训练池更宽时结构性偏斜） | 启用 FE 相关开关前必须先修填充/重建逻辑与池口径 | ✅ 机制确认但**全部 LATENT**（state/interactions/selection 全关，2026-10-28 已 A/B 否决；main 预存） |
| 23 | `walk_forward.py:251-259` | `_feature_select` 注释称"防未来函数泄漏，同主训练口径"，实际双向训练（含验证块之后的数据）且无 purge；但 held-out 折**不参与** importance（用训练集 gain），实质是 in-sample bagged gain，影响弱于初判 | 修正注释，或改为真正的 OOF 评估 | ✅ 确认（LATENT：`enabled: false`；main 预存） |
| 24 | `config/loader.py:56-58` vs `train_ml_daily.py:48`；`loader.py:39-50` | 相对 `--config` 一处按 REPO_ROOT、一处按 CWD 解析；发现链同目录内 futures.yaml 先于 stock/config（目录优先 private）。当前无 futures.yaml，`run_daily_ml.sh` cd 到仓库根且不传 --config，已规避 | 统一解析基准；信号入口显式传 market | ✅ 确认（LATENT；main 预存） |
| 25 | `tests/test_daily_portfolio_asof.py:10-26`、`tests/test_ml_model_store.py:18-39`、`tests/test_daily_portfolio_contract.py:41-61` | 三个测试钉不住名字暗示的行为（monkeypatch 实证）：截断块零覆盖（`run_daily_portfolio` patch 成 raise 测试仍绿）；同日 artifact 测试不调 `latest_artifact_dir`（选择器回归成取第一个仍绿）；+1 天偏移未钉住（改成 +3 天仍绿） | 补真实调用路径的测试 | ✅ 二轮实证（基线 7 测试全绿） |

---

## 业界流程对照（应用户要求：确认修改正确性 + 是否符合业界认可的量化流程）

> 参照系：机构级数据管道惯例（raw 不可变层 + 复权因子、双时间轴/版本化修订、PIT 数据库如 Compustat PIT/CRSP）、López de Prado《Advances in Financial Machine Learning》的 purge/embargo 规范、T+1 执行惯例、模型注册与合同校验惯例。

| 环节 | 业界认可做法 | 本分支现状 | 差距 |
|------|--------------|------------|------|
| **行情存储架构** | 未复权 raw 为不可变事实层；复权因子单独存；复权价=raw×因子，读时计算或作为**可随时重建的派生物**（Tushare adj_factor、聚宽/米筐 fq 查询时复权同范式） | raw 镜像层已有且 append-only 守卫+写白名单（**领先多数个人框架**）；但 qfq 缓存直接向源拉取并当主数据保护 → 重锚问题结构性存在 | **治本项**：qfq 改为从 raw+因子派生（同一新浪接口支持 `adjust="qfq-factor"` 拉因子），除息从此不触碰任何已存数据，桥接机器大部分可退役 |
| **数据修订处理** | 版本化/双时间轴：修订=新版本+来源与时间戳，旧版本保留；可疑数据隔离+告警+人工对账；**既不静默覆盖也不永久死锁** | 写前快照屏障+拒绝危险写入=做对了一半 | 缺"拒绝之后"：对账工具、显式 rebase 开关、修订日志读取方（P2-13） |
| **不可再生数据**（退市股/到期合约/分钟滚动窗外） | 孤本只增不改；派生物可重建；恢复操作必须保数据 | 拒绝写入的默认正确（用户约束确认后） | 唯一出口=删缓存=毁孤本，必须补保数据恢复通道；全量路径合并而非覆盖（P2-17） |
| **执行时点** | T 收盘出信号 → T+1 开盘成交，含滑点/涨跌停约束；禁止同 bar 成交 | 本分支主题，execution.py 边界（停牌/节假日/零价）实证干净 | ✅ 符合（复合交叉项 P2-18 为低危近似） |
| **涨跌停/可交易性** | 用交易所日历的**上一交易日**收盘（或交易所公布的限价）；停牌显式处理 | `iloc[-2]` 上一可用行（P1-11）；信号/回测三处口径分歧 | 需修：日期相邻检查 + 口径收敛进 limits.py |
| **Walk-forward 验证** | 扩展/滚动窗；purge+embargo 按**标签实际结束时间**隔离（AFML ch.7）；OOS 区间预注册 | 扩展窗 ✓；oos_start 显式化 ✓（预注册思想，好实践）；train/test 边界实证干净 ✓ | purge 按市场日而非标签结束日（P2-21，轻度）；oos_start 作用域需明示（P1-7 降级项） |
| **幸存者偏差/PIT** | PIT 成分股+PIT 财务（公告日过滤）；回放用历史成分 | 财务 PIT 安全 ✓（NOTICE_DATE 过滤）；PIT 门禁方向 ✓ | 门禁闭环未接（P1-8）；回放用当日成分（P2-20，文档已登记、输出无警告） |
| **信号/回测一致性** | 实盘信号与回测共用同一执行代码路径（single source of truth） | execution.py 收拢 returns ✓ 方向正确 | 权重/止损/涨停仍是多份副本（P1-5/10/11） |
| **模型治理** | 模型注册带训练指纹（universe、特征 schema、标签定义、训练窗）；服务时合同强制；降级监控 | factor_specs 身份+三项新鲜度+拒未来模型 ✓（相当完善） | 缺 universe/industry_neutral 比对（P1-13）；服务侧无降级检测（P1-12） |
| **测试真实性** | 真实形态夹具（2 位小数舍入、真实交易日历、停牌缺口）；钉住关键不变量 | 守卫/合同测试数量可观 | 合成精确倍乘数据骗过容差门（P0-2）；三个测试钉不住行为（P2-25） |

**总评**：分支的**方向在绝大多数环节符合甚至领先业界惯例**（raw 守卫、快照屏障、PIT 门禁、OOS 预注册、模型合同都是正确投资）。不符合项集中在两处**架构缺口**——① 复权价当主缓存（重锚问题的根因）、② 只有拒绝没有对账恢复——以及若干**实现 bug**（零重叠、容差错配、口径副本）。修实现 bug 是合并前提；补架构缺口建议作为分支合入后的第一批跟进项。

---

## 建议处理顺序

1. **P0-1 → P0-2 → P0-3 → P0-4**：同一设计症结（fail-loud 过度 + 拆兜底 + 桥接口径），建议一起修——统一"重叠校验容差 / 比例桥接 / rebase 语义"三件事，四个 fetcher 共用一套，而不是各打补丁（这也是 P2-3、P2-12 想收拢的同一层）。
2. 修完后把 `qfq_reanchor_smoke.py` 与 fetcher 测试改成**2 位小数舍入**的真实形态数据，防止回归。
3. **P1-5/P1-9/P1-10** 影响日报可信度与审计可用性，量小可快速清掉；**P1-6** 在下次 OOS 评审注册前必须修（否则窗口标签不可信）；**P1-7 已降级**为配置作用域澄清（期货/股票区间本就不同，用户确认）；**P1-8** 决定 PIT 路线是补闭环还是如实降级，需要产品决策。
4. **二轮新增 P1-11/P1-12** 现行影响每日信号正确性（误封禁 / 静默降级），建议与第 3 步同批处理；**P1-13** 是合同门禁补洞，小改动可顺手做。P1-11 的 iloc[-2]、P1-12、P1-13 虽为 main 预存，但都落在本分支宣称要强化的层（信号/回测合同、fail-loud、合同校验），适合随本分支一并收口。
5. P2 表按顺手程度排期；#16 已二轮证伪撤销，无需处理；#20（回放幸存者偏差警告）建议在做 2019 OOS 评审结论解读前至少加上输出警告；#22/#23 在重新启用 FE/特征选择开关前必须先修。

---

*生成于 code-review（high effort）两轮：第一轮 7 finder 角度 + 9 verifier；第二轮 6 个复核/新区域查找 agent + 4 个新候选对抗验证 agent。全部 P0/P1 均经独立验证并二次复现（P0-1/2/3/4、P1-5/6、P1-11/12/13 为实际运行复现）；原 P2-16 二轮证伪撤销；"ML 未来模型泄漏"子项证伪（守卫存在）。期货风控数学 / 保证金记账 / execution.py 边界经实证核对干净。*

---

## 第三轮：修复完成后的全量复审（2026-11-27）

按用户要求"修复完之后再审查一遍"，对**修复后的代码**再做一轮对抗式复审：3 个独立审查 agent（A=数据层/快照、B=信号/ML 合同、C=工具脚本闭环），发现均经复现验证后全部修复。

### A 数据层（7 项，已修）

| 编号 | 问题（通俗版） | 修复 |
|---|---|---|
| A-P1-1 | 修订前快照走"内容相同就复用"，但指纹只覆盖股票/指数/财务文件——期货新 bar 不在指纹内，复用旧快照=回滚时丢期货数据 | `revision:`/`rebase:` 原因强制新代际（带微秒防碰撞）；FILE_PATTERNS 不动保历史指纹兼容 |
| A-P1-2 | raw 原始基准键（只增不改）被引导去 apply/rebase/回填——这些操作产出的合并结果必被写盘护栏撞死（死胡同） | 合并层对 raw 键先行拒绝，给"独立缓存目录重建"出口；对账工具同样如实拒绝 |
| A-P1-3 | 修订/桥接审计日志并发读-改-写无锁：16 线程并发接受修订实测仅 2 条存活 | 读-改-写全程持 flock（回归测试钉住 16 并发全存活） |
| A-P2-1 | 分钟修订日志按"日期"键控，同日多根被修订 bar 互相覆盖 | 非零点 bar 用完整时间戳键 |
| A-P2-2 | 分钟/指数缓存文件自身损坏时裸 traceback（分钟还有 UnboundLocalError） | fail-loud 带恢复出口（快照恢复 / 移走损坏文件重预热） |
| A-P2-4 | T3 把"过半历史被重写"也当个别值纠错接受（方法论级改写混入） | 规模门：修订 bar > 重叠区一半 → 拒绝自动接受，转人工/独立目录重建 |
| A-P2-7 | 期货批量无覆盖率红线/失败清单——失败静默缩池 | 与日线/分钟同等待遇：三分类失败清单 + 红线 + 预热命令 |

### B 信号/ML（6 项，已修）

| 编号 | 问题 | 修复 |
|---|---|---|
| B-P1-1 | 行业中性化上下文记的是 **config 意图**而非实际结果——read_only 降级跳过中性化时 meta 撒谎，加载门放行偏斜模型 | 注入成功才置 True；降级如实记 False（加载门会拒"未中性化模型+中性化 config"） |
| B-P2-1 | 信号侧持有天数比引擎少 1 天（`_hold_days` 用 `<=`，引擎 df 含 T+1 执行日行而信号 df 止于 T） | 补合成 T+1 行对齐天数；vol/peak 严格 `<` 不受影响、无前视（阈值逐字对齐测试钉住） |
| B-P2-2 | 市场上一交易日众数平票取**最小**（更旧）日期；单票独证也能定义市场日历 | 平票取最新 + 须 ≥2 票，否则保守不判涨停 |
| B-P2-3 | 行业源不可用的出口只说"关 config"——关了会被加载门 1c 拒（死循环） | 出口连带重训指引 |
| B-P2-4/5 | 因子数据降级不进日报/审计 JSON；多重降级 reason 互相覆盖 | 日报渲染诊断段；审计 JSON 带 factor_data_diag；reasons 累积列表 |
| B-P2-6 | ic_redline 合同门只比特征身份，换池/中性化开关看不见 | 补 universe/industry_neutral 比对（与加载门同口径） |

### C 工具闭环（8 项，已修）

| 编号 | 问题 | 修复 |
|---|---|---|
| C-P1-1 | 对账 --apply-revisions 不分类：T2 重锚被逐 bar 当修订接受 → 新旧两种复权基准混进同一序列 | 分类门：仅 T3 可 apply；T2 指向 --rebase；no_overlap/unknown 拒绝 |
| C-P1-2 | 审计日志在写盘**前**落（写盘失败时日志撒谎）；且 _accept 改由调用方落日志后对账工具漏落 | 全部调用方（含对账工具）写盘成功后落日志 |
| C-P1-3 | 预热 --futures 只暖主连——carry/built 的 StrictCacheMiss 指引"跑 --futures"是死循环 | 预热补 carry（get_roll_yield_series）+ built（build_contract_series） |
| C-P2-1 | 对账源端拉取失败（退市/到期）裸 traceback | 干净退出 + "孤本安全"说明 |
| C-P2-3 | qfq 冒烟临时目录落 /tmp 且不清理；扰动夹具超 2 位小数精度 | 仓库根下临时目录 + atexit 清理；夹具 round(…,2) |
| C-P2-4 | 钉住回测的 QUANT_STRICT_CACHE=1 残留会让预热全员 StrictCacheMiss（死循环） | 预热入口显式解除严格模式 |
| C-P2-5/7 | preflight 显式 --start 被 train_start 顶掉；artifact 日期正则 `$` 锚定在同日重训后缀下失效（连带 latest_artifact_dir 字典序会让旧日期反被当最新） | --start 显式优先；正则改前缀匹配；artifact 排序先按 8 位日期 |
| C-P2-9 | 审计脚本 as_of 非法日期裸 traceback；多匹配不列候选 | 干净 SystemExit + 候选清单 |

另修：分钟预热出口命令引用的 `--minute-freq/--minute-adjust` 参数在预热脚本里不存在（已补）；覆盖率报错里的失败清单 glob 用中文 kind 而真实文件名是英文（照指引找文件是死路，已统一）；walk_forward 空 dates 裸 IndexError（已加带出口的守卫）；行业/基本面注入降级在 verbose=False 时静默（已改恒 WARN）；futures_walk_forward 报错引用不存在的配置键 `futures.variety`（已改 `futures.symbols`）；`scripts/train_ml_daily.py` 错误路径 ×8（真实训练器在 `private/experiments/train_ml_daily.py`）。

### 复审后验证

- 主测试套件 **128 项全过**（含本轮新增 ~30 项回归：raw 门/规模门/强制快照/并发日志/损坏缓存出口/期货红线/对账分类门/预热闭环/artifact 排序/持有天数对齐/平票日历）
- 期货 10 个测试模块全过；`qfq_reanchor_smoke`（7 场景）与 `raw_write_guard_smoke` 全过
- 仓库清洁：无临时目录残留，`private/` submodule 零改动，全部修改仅在本目录内

### 已知残留（记录不修，均有界）

- **A-P2-3**：2 元股单 bar 分钱级修订可穿过 T2 门——损害 ≤0.07% 价格水平、收益率在 atol 复验下近似不变；加更紧的门会误杀真实重锚，权衡后记录为有界残留。
- **C-P2-6**：桥接不缩放 amount——核实 amount 是源端原始成交额（真实货币），保留旧值是**正确**语义（已加注释防误改）。
- **B-P2-8**（可选）：walk_forward 训练池 ml_train_universe 未单独落 meta——审计路径已显式写 universe，生产训练器走 resolve_serving_universe，暂不额外加键。
- main 预存（不属本分支）：`_assert_raw_write_allowed` 栈白名单首帧可绕过（内容护栏仍有效）；reports/ 清单相对 cwd。

*第三轮复审与修复完成于 2026-11-27；未提交（按约定等用户指令）。*
