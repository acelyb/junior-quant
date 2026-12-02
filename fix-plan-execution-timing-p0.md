# fix/execution-timing-p0 可执行修复计划

本文记录 find-alpha 提交 `69e7e1c` 的原始计划。2026-12-02 本地合入版的预热命令保留严格只读设置，模型中性化状态由每次训练显式记录。

- **配套文档**: `branch-review-fix-execution-timing-p0.md`（问题清单，含位置/失败场景/验证）
- **日期**: 2026-11-26
- **范围**: P0 四件套 + 批量层静默缩池 + 恢复通道 + 测试真实化 + raw/因子派生治本 + **全路径出口保障（训练/测试不卡住承诺，Phase 11）**；附 P1 快速修复批
- **前提约束（用户确认）**: ① 日线/分钟/到期期货合约都存在**无法重拉的孤本历史**，"拒绝危险写入"的默认必须保留；② 期货与股票回测区间本就不同，不强制对齐

---

## 0. 三条设计原则（所有改动以此为准绳）

1. **护栏设在写路径，读路径降级可用。** 任何校验失败都**绝不写入未验证数据**（保护孤本）；但单只取数失败不应杀死整个回测——返回上次验证过的缓存 + WARN + 失败清单（quarantine 思想：隔离坏数据，继续用上一份好数据）。
2. **拒绝必须配恢复。** 每一种 raise 都要有对应的、**保数据**的人工出口（对账工具/显式开关），绝不引导"删缓存"。写前快照屏障（`_atomic_write_parquet` → `snapshot.freeze_barrier`，fetcher.py:157）已存在，恢复操作天然可回滚。
3. **容差匹配数据现实。** 价格只有 2 位小数，复权换算必然产生 ~1e-4 量级抖动；校验容差必须大于抖动、远小于真实污染（一次分红 ~1e-2 量级）。1e-12 只保留给 raw 键（raw 无换算，理应逐位一致）。

**校验三级制（共享核心，贯穿全部修复）**：

| 级 | 判定 | 处理 |
|----|------|------|
| T1 恒等 | 重叠区逐位一致（rtol=atol=1e-12） | 直接追加（现行为，保留） |
| T2 稳定比例 | old/new 比例中位数稳定（max 相对偏差 ≤1e-4） | 旧历史 OHLC ×1/bridge 换算后追加，**复验用 rtol=1e-4, atol=0.01**，写桥接日志（现机制，修容差） |
| T3 源修订 | 非稳定比例的个别 bar 变化（结算价修正/成交量重述/错误打印修正） | 默认 raise + 指向对账工具；显式 opt-in 后**接受新值**（新值更正确），写修订日志（old→new+时间戳），快照屏障自动备份 |

T2 与 T3 的区别：T2 是"计量单位变了"（全段统一缩放），T3 是"源纠错"（个别值变化）。两者都不是污染，都该有通道。

---

## Phase 1 — 共享核心改造（`jq_framework/data/fetchers/fetcher.py`）

### 1.1 `_append_daily_increment` 增加容差参数（:419-464）

```python
def _append_daily_increment(cached, incoming,
                            rtol: float = 1e-12, atol: float = 1e-12,
                            price_cols_only: bool = False):
    # :451-452 改为：
    pd.testing.assert_frame_equal(old_cmp, inc_cmp, check_dtype=False,
                                  check_exact=False, rtol=rtol, atol=atol)
```

- 默认值不变 → raw 键与现有调用方行为逐字不变。
- `price_cols_only=True` 时 `cols` 只取 OHLC（供桥接复验用，volume 单独处理，见 1.2）。
- **零重叠仍拒绝**（:442-443 保留）——这是调用方构造 bug 的信号，修调用方（Phase 2），不放松校验。

### 1.2 `_bridge_adjusted_increment` 修复验容差与 volume（:296-356）

- `:342` 改为：
```python
merged, reason = _append_daily_increment(scaled_old, inc,
                                         rtol=1e-4, atol=0.01,
                                         price_cols_only=True)
```
  容差依据：2 位小数舍入半分钱=0.005，换算后残差上界 ≈0.01；1e-4 相对容差覆盖高价股。真实污染（分红幅度 ~1e-2 相对）仍远大于此门。
- **volume 策略**（现 :339-341 只缩放 OHLC，volume 修订必卡死）：
  - 重叠区 volume 逐位一致 → 通过；
  - volume 不一致但 OHLC 过了 T2 → 按 T3 处理（成交量重述是源纠错）：opt-in 时接受 incoming volume 并记修订日志；默认 raise 指向对账工具。
- 桥接成功后 `_record_bridge` 照旧（:359-382）。

### 1.3 新增 T3 修订接受助手

```python
def _accept_source_revisions(cached, incoming, key, cache_dir) -> tuple[df, dict]:
    """重叠区个别值变化：接受 incoming 值（源纠错），保留 cached 独有历史，
    返回合并帧 + 修订清单 {date: {col: [old, new]}}。调用前快照屏障已兜底。"""
```
- 开关：配置 `data.accept_source_revisions`（默认 `false`）或环境变量 `QUANT_ACCEPT_REVISIONS=1`。
- 修订日志写 `data/cache/.revisions.json`（与 `.adjustment_bridges.json` 同范式，原子写），**并补读取方**：对账工具可列出全部历史修订（顺带解决清单 P2-13"桥接日志无读取方"）。
- 每次接受修订前显式 `snapshot.freeze(cache_dir, reason=f"revision:{key}")`（不依赖每日屏障的"当天第一次"语义，保证每次修订都有独立快照）。

### 1.4 新增 `_merge_full_refresh`（全量路径专用，治"截断孤本"）

```python
def _merge_full_refresh(cached, fresh, adjust, key, cache_dir):
    """全量结果接入既有缓存：T1→T2→T3 三级校验重叠区；
    cached 独有的更早日期**永远保留**（孤本）；fresh 独有的更晚日期追加；
    重叠冲突按三级制处理。fresh 为空 → 拒绝（绝不用空覆盖孤本）。"""
```
- 替换股票全量路径 :680-689 的现有 merge+bridge+raise 逻辑（raise 保留为 T3 默认分支，但报错信息改为指向对账工具）。
- 同时修复清单 P2-17（指数全量覆盖截断）与期货全量无守卫（Phase 5）。

**验收**：新增单测 `tests/test_merge_tiers.py`——T1/T2/T3 各一组；**T2 夹具必须用 2 位小数舍入的真实形态价格**（见 Phase 7）。

---

## Phase 2 — P0-1 指数增量（`fetcher.py:1198-1229`）

1. `:1205` 改起点（与股票 :637 同法）：
```python
inc_start = (pd.Timestamp(last_date) - pd.Timedelta(days=10)).strftime("%Y-%m-%d")
```
2. `:1210-1213` 合并失败处理改为三级制：T1 失败 → 试 T3（指数无复权，只有源修订一种可能）→ 默认 **WARN + 返回缓存 + 记失败清单**（恢复 :1220-1222 的旧兜底语义），不再 raise。
3. 删除 `:1218-1219` 的 `except DataFetchError: raise`（它连"源返回空→用缓存"的兜底都拦掉了）；网络错误同样降级返回缓存 + WARN。
4. `:1227-1229` 全量路径改走 `_merge_full_refresh`（修 P2-17 截断）。

**验收**：复现清单场景——缓存到周五、周一运行、源返回新行 → 正常追加（对照 main rows 数）；源修订单根历史 bar → WARN + 返回缓存不崩；`--accept-revisions` 后重跑 → 接受修订 + 日志 + 快照。

---

## Phase 3 — P0-2 股票日线全量（`fetcher.py:676-695`）

1. 全量路径 :680-689 换 `_merge_full_refresh`（内含修好容差的 T2）。
2. T3 默认 raise 的报错文案（:686-688）改为：
```
f"{adjust} 全量结果与缓存存在非稳定修订 {path.name}：运行 "
f"python scripts/cache_reconcile.py --key {key} 查看差异并受控处理"
```
3. 增量路径 :651-660 不动（merge→bridge→rebase 逻辑正确，bridge 修好后自然通畅）。

**验收**：除息重锚场景（2 位小数舍入夹具）→ 桥接成功、桥接日志记录比例；单 bar 修订 → 默认 raise 且报错含对账指引；opt-in → 接受 + 修订日志；全量范围短于缓存 → 更早历史保留。

---

## Phase 4 — P0-3 分钟（`fetcher_minute.py:164-191`）

1. import `_bridge_adjusted_increment`、`_accept_source_revisions`。
2. `:171-174` 合并失败 → 试桥接（qfq/hfq 分钟除息重锚与日线同理）→ 仍失败按 T3/降级：**WARN + 返回缓存**，删 `:182-183` 的 re-raise。
3. **关键修正（此前建议有误）**：`:188-191` 全量路径**仅在无缓存时**直写；有缓存时绝不用滚动窗（~2 月）数据整体覆盖——那会截断累积的更早分钟孤本。有缓存的兜底一律走"合并保旧"。
4. 桥接复验容差同 Phase 1.2（rtol=1e-4, atol=0.01，volume 单独 T3）。

**验收**：×0.98 重锚夹具 → 桥接成功；非稳定修订 → WARN + 缓存可用、盘中过滤层不再静默失效（下游拿到的是旧但完整的数据）；缓存含 2 月前历史 + 刷新 → 更早历史一行不丢。

---

## Phase 5 — P0-4 期货合约（`fetcher_futures.py:114-140`）

1. `:124-127` 合并失败 → 判定是否"**仅最后 1 个重叠 bar** 的 settle/hold/volume 变化"（结算价 provisional→final 是常规事件）：
   - 是 → 走 T3，**建议期货默认 opt-in**（`data.accept_source_revisions_futures: true`，理由：该修订高频且方向明确），快照 + 修订日志；
   - 否 → WARN + 返回缓存 + 失败清单（删 :132-133 re-raise）。
2. `:137-140` 全量路径补 `_merge_full_refresh` 守卫（当前无校验直写，与增量路径的严防死守自相矛盾）；**fresh 为空绝不覆盖非空缓存**（到期合约源可能已不提供）。
3. `build_contract_series`（:315-316）吞异常处补失败清单记录；X0 兜底拉取（`futures_walk_forward.py:736-737`）包同款降级。

**验收**：结算价修订夹具 → 默认接受 + 日志 + 快照；多 bar 异常修订 → 降级不崩；全量短范围 → 历史保留；空全量 → 拒绝写入。

---

## Phase 6 — 批量层：不再静默缩池（`fetcher.py:1030-1060`、`fetcher_minute.py:220-228`）

1. `_one` 吞异常处区分三类：`StrictCacheMiss`（预热缺失）/ 网络失败 / 合并守卫失败，分别计数。
2. 批量返回值增加失败元数据（或写入现有失败清单文件时带分类）。
3. **覆盖率红线**：调用方（`walk_forward.py:1204` valid_min 构造处、选股池构造处）检查 `成功数/请求数 ≥ data.min_batch_coverage`（默认 0.95）；低于红线 → raise"数据覆盖不足，结果不可采信"。合并守卫类失败 ≥1 即额外 WARN（它指示系统性数据问题而非个别网络抖动）。
4. 下游盘中过滤的 `pass_if_none` 保留，但 None 计数超阈值同样触发红线（过滤层静默失效的根治）。

**验收**：mock 10% 股票失败 → 回测继续 + 明确 WARN；mock 20% 失败 → raise 覆盖率红线；read_only 缺缓存 → 报错指明预热命令。

---

## Phase 7 — 恢复通道：`scripts/cache_reconcile.py`（新建）

```
python scripts/cache_reconcile.py --key stock_000001_qfq_2015-01-01   # 只读诊断
python scripts/cache_reconcile.py --key ... --apply-revisions          # 接受源修订（T3）
python scripts/cache_reconcile.py --key ... --rebase                   # 显式全量重锚（T2 失败时）
python scripts/cache_reconcile.py --list-revisions                     # 修订/桥接日志读取方
```

- **诊断输出**：重叠区逐日差异表、分类判定（统一缩放？个别修订？无法解释？）、比例中位数与最大偏差、缓存独有历史行数（孤本规模）。
- **--apply-revisions**：`snapshot.freeze` → `_accept_source_revisions` → 原子写 → 修订日志。全程不删任何 cached 独有日期。
- **--rebase**：`snapshot.freeze` → 全量拉取 → `_merge_full_refresh`（T2 换算）→ 原子写 → 桥接日志。**禁止**实现成"删缓存重拉"。
- 无法解释的差异：只报告不落盘，退出码非 0，提示人工核查数据源。
- 安全：所有写操作前打印将影响的行数与快照 ID；`--yes` 才跳过确认。

**验收**：对 P0-2/3/4 的三个复现夹具各跑一遍诊断→apply→重跑原场景成功；快照目录可 resolve 回滚。

---

## Phase 8 — 测试真实化（防回归的根）

1. `scripts/qfq_reanchor_smoke.py:45-53`：合成数据改 **2 位小数舍入**（`np.round(price * ratio, 2)`），mock（:62-65）增加"全量路径返回修订数据"分支——让永久失败模式第一次被测试执行到。
2. `tests/test_data_integrity.py::test_adjusted_increment_bridges_stable_anchor_change`：精确 2.0 倍乘夹具 → 舍入夹具（比例 0.95、价格 ~10 元量级，抖动 ~3e-4）。
3. 新增回归测试（每个 P0 一个，先红后绿）：
   - 指数 stale-1-天增量（P0-1 复现场景）
   - 单 bar 修订 → 默认拒绝 + 对账指引 / opt-in 接受（P0-2）
   - 分钟 ×0.98 重锚 + 2 月前历史保留（P0-3）
   - 期货结算价修订 + 空全量拒绝（P0-4）
   - 批量覆盖率红线（Phase 6）
4. 夹具统一放 `tests/fixtures/`，用真实交易日历（含周末/停牌缺口），禁用 `pd.date_range(freq='D')` 当交易日历（顺带修清单 P2-25 的测试形态问题）。

---

## Phase 9 — 治本：raw + 复权因子派生（建议合入后第一批跟进）

**目标**：前复权价从"向源拉取并当孤本保护"变为"raw × 因子随时可重建的派生物"，除息重锚问题从根上消失，T2 桥接机器退役（仅分钟与遗留缓存保留）。

**地基已有**：raw 镜像缓存（`stock_<sym>__<start>` 键）+ append-only 守卫 + 写白名单（fetcher.py:70-213）；同一新浪接口支持 `ak.stock_zh_a_daily(symbol, adjust="qfq-factor")` 拉复权因子。

**步骤**：
1. **因子层**：新增 `get_stock_adj_factor(symbol)`，缓存键 `factor_<sym>`，append-only（因子表只增不改，除息追加新行）。
2. **语义实证**（不假设）：写对账脚本，对全 universe 比较 `raw × f(factor)` 与源 qfq 输出，确定因子语义（新浪 qfq 因子通常需除以最新因子使最新价=原始价；以实证为准），最大绝对差 <0.01 才过关。
3. **派生读路径**：`get_stock_daily(adjust="qfq")` 内部改为 raw+因子计算；旧 qfq 缓存降级为 fallback。环境变量 `QUANT_DERIVE_ADJUSTED=1` 灰度开关。
4. **双跑对账**：全 universe 新旧路径并行，输出差异报告（预期 ≤0.01 舍入差）；连续 5 个交易日零超差 → 切换默认。
5. **raw 历史回填**：上市股 raw 可重拉，按 universe 回填；**退市股 raw 缺失的，保留现有 qfq 缓存为冻结遗留层**（只读、不再更新、文档登记），绝不强行重建。
6. **分钟适配**：分钟 qfq = 分钟 raw × 当日日线因子（除息日边界对齐），复用同一因子层。
7. **回滚**：开关关掉即回旧路径；旧缓存全程未动。

**验收**：除息日全 universe 刷新零 raise、零桥接；派生值与源 qfq 差 ≤0.01；退市股遗留层可读。

---

## Phase 10（可选批）— P1 快速修复（量小，建议与 Phase 2-6 同批）

| 项 | 改动 | 工作量 |
|----|------|--------|
| P1-6 | `walk_forward.py` `_segment_dates` 返回空时 raise，照抄期货侧守卫（`futures_walk_forward.py:824-826`）；钳位时打印实际 OOS 起点 | ~10 行 |
| P1-9 | 两审计脚本 `as_of = pd.Timestamp(args.as_of).strftime('%Y-%m-%d %H:%M:%S')` | 2 行 |
| P1-5 | `_position_status` 改传 T+1（与 `_signal_weights` 一致），抽公共 per-date 助手 | ~30 行 |
| P1-11 | 涨停判定加日期相邻检查（`iloc[-2]` 与 `iloc[-1]` 须为相邻交易日）；信号/回测阈值/open-close/301 板收敛进 `limits.py` | ~40 行 |
| P1-12 | 基本面因子覆盖率 <阈值 → fail-loud 或结果显式标注降级；0 填充写 diag | ~20 行 |
| P1-13 | `load_model_artifact` 比对 `meta['universe']` 与 serving universe；meta 记录 industry_neutral 并比对 | ~15 行 |
| P1-10 | 权重归一化收进 `backtest/execution.py`，三处共享 | ~40 行 |
| P1-7 | oos_start 文档标明股票作用域 / 期货侧打印不适用提示 | ~5 行 |
| P1-8 | 产品决策：接 `load_snapshot_as_of` 闭环，或报错如实说明当前不可用 | 决策项 |

---

## 实施顺序与验收门

```
Phase 1（共享核心）→ Phase 2/3/4/5（四个 P0，可并行）→ Phase 6（批量红线）
→ Phase 7（对账工具）+ Phase 11.2（预热/预检工具）
→ Phase 8（测试真实化）+ Phase 11.4（混沌测试，全程先红后绿）
→ [合并门] 全部 P0 回归测试绿 + 三个原复现场景跑通 + 冒烟脚本舍入化
          + 死胡同扫描登记完整 + 混沌测试绿（每类故障：降级跑完 或 报错含命令且照做必过）
→ Phase 10（P1 批）→ Phase 9（raw 派生，独立排期）→ checkpoint/resume（可选跟进）
```

- **每 Phase 完成即跑对应回归测试**；Phase 8/11.4 的测试先写（红）再修（绿），防止"修了但没钉住"。
- **合并门**：P0 四项回归 + 覆盖率红线 + 舍入化冒烟 + 混沌测试全绿；`git diff` 确认 raw 键路径行为逐字未变（容差默认值未动）；出口矩阵 24 类路径无未登记项。
- **风险**：① 容差放宽可能放过小幅真实污染——上界分析：1e-4 相对 + 0.01 绝对 ≪ 分红幅度（~1e-2 相对），且 T2 要求**全段比例稳定**，个别 bar 污染过不了稳定门；② T3 默认 opt-in 保守，期货默认开仅因修订高频且方向明确，均有快照可回滚；③ Phase 9 因子语义以实证对账为准，不预设公式；④ B 类降级以覆盖率红线为下限，防止"降级到结果不可采信还继续跑"。

---

*本计划与问题清单一一对应；行号基于 2026-11-26 工作树（fix/execution-timing-p0, db21b81）。实施时若行号漂移以函数名定位。*

## Phase 11 — 全路径出口保障（"训练/测试不卡住"承诺）

> 用户要求：之后的训练、测试不会卡住，**每条路径都有相应的解决方案**。本节把全链路 60+ 个中断点归并为 24 类路径，逐类指定出口，并用工具+测试把承诺钉死。

### 11.0 出口的四种类型（设计规则）

| 类 | 含义 | 保证 |
|----|------|------|
| **A 自愈** | 重试/兜底自动恢复 | 无需人工，重跑即过 |
| **B 降级继续** | 返回上一份验证过的数据 + WARN + 降级留痕 | 运行能跑完，结果显式标注降级 |
| **C 报错+修复命令** | fail-loud，但**报错信息必须含可执行的修复命令** | 照命令做一次，重跑必过 |
| **D 配置错误** | 报错指明冲突键与合法取值 | 改配置即过（合法的设计性拦截） |

**死胡同定义**：按报错指引操作后重跑**仍然同样失败**的路径（当前 P0 四件套、P1-8、P1-9 属此类）。**验收目标：死胡同数 = 0。**

**错误信息契约（新增硬规则）**：每个 `raise`/`SystemExit` 的 message 必须包含三者之一——可执行命令 / 待改配置键+合法值 / "已降级继续"说明。新增 raise  without 出口 = review 拒绝项。

### 11.1 出口矩阵（24 类路径全覆盖）

**数据层——网络与源**

| # | 路径（触发点） | 现状 | 修后出口类 | 具体出口 |
|---|----------------|------|-----------|----------|
| 1 | akshare/tushare 未安装（fetcher:477 等 4 处、fundflow:213） | 报错含安装命令 | C ✓已有 | `pip install akshare` |
| 2 | 增量窗源返回空（周末/停牌/退市，fetcher:516/527、minute:96、index:1122） | 日线已 touch+返回缓存（:645）；指数/分钟被 re-raise 拦死 | A | Phase 2/4 删 re-raise，统一 touch+返回缓存 |
| 3 | 全量源返回空/失败（fetcher:535、index:1149、futures:496） | 指数/期货直崩；股票落全量重试 | B | 绝不空覆盖孤本（Phase 1.4）；降级返回缓存+WARN+失败清单 |
| 4 | 限流/网络抖动（minute:108 重试耗尽等） | 分钟已有重试；单只失败批量吞掉 | A+B | 重试保留；批量降级+覆盖率红线（Phase 6），红线报错含预热命令 |
| 5 | 成分股源失败（fetcher:891/901） | 有缓存已兜底；无缓存崩 | B/C | 有缓存用缓存；无缓存报错含 `prewarm_cache.py --constituents` 命令 |

**数据层——缓存守卫**

| # | 路径 | 现状 | 修后出口类 | 具体出口 |
|---|------|------|-----------|----------|
| 6 | raw 键写入违规（fetcher:92-116 五种） | 报错指明违规类型 | C ✓已有 | 属代码 bug 非数据事件：报错指向调用模块，修代码即过；正常训练/测试不可达 |
| 7 | 重叠校验 T1 失败（四 fetcher） | **死胡同**（永久 raise） | B+C | Phase 2-5：降级返回缓存；报错含 `cache_reconcile.py --key ...` |
| 8 | T2 桥接复验失败 | **死胡同**（1e-12 永不过） | A | Phase 1.2 容差修复后正常除息自动通过 |
| 9 | T3 非稳定修订 | **死胡同** | C | `cache_reconcile.py --apply-revisions`（快照+日志）或 `--rebase` |
| 10 | StrictCacheMiss（read_only/strict_cache 缺缓存，12 处） | 报错说"请先预热"但**无预热入口**（指数尤甚） | C | 新建 `prewarm_cache.py`（见 11.2），报错直接给出完整命令 |
| 11 | 快照屏障失败（snapshot:155/181/201） | 报错含原因 | C ✓已有 | 查磁盘/权限；紧急 `QUANT_SNAPSHOT_BARRIER=0`（文档注明风险与恢复） |
| 12 | PIT 门禁不可满足（fetcher:974，P1-8） | **死胡同**（照指引做仍失败） | C/D | Phase 10：接闭环使门禁可满足，或报错如实说明+给出关闭键 |

**回测引擎**

| # | 路径 | 现状 | 修后出口类 | 具体出口 |
|---|------|------|-----------|----------|
| 13 | oos_start 超范围→空窗 KeyError（walk_forward:2148，P1-6） | **死胡同**（报错误导） | D | Phase 10：明确报"oos_start=X 超出数据范围 [min,max]"，改配置即过 |
| 14 | 配置冲突（layers×ml :1371、expansion×dynamic_pool :1145、top_n :1151 等） | 报错含冲突键 | D ✓已有 | 合法设计性拦截，改配置即过 |
| 15 | ML 样本不足/训练退化（:511/732/839/894 等 8 处） | 窗口退化空仓+diag | B ✓已有 | 补强：结果摘要**显式汇总退化窗口数**，"跑完"≠"满血"可见 |
| 16 | 期货无可用数据（futures_wf:762） | 崩 | C | 报错含 `prewarm_cache.py --futures` + 品种代码核对提示 |
| 17 | 期货空窗（futures_wf:825） | 已有清晰 RuntimeError | D ✓已有 | 股票侧照抄（Phase 10 P1-6） |

**模型仓库与训练**

| # | 路径 | 现状 | 修后出口类 | 具体出口 |
|---|------|------|-----------|----------|
| 18 | 训练退化（train_ml_daily:125 return 1） | 保旧 artifact+信息 | C ✓已有 | 报错含数据覆盖检查命令；修数据后 `--force` 重训 |
| 19 | IC 红线触发（:141、ic_redline:39） | 保旧 artifact | C ✓已有 | 人工核查 `reports/signal_health.csv`；这是质量门，出口=核查后决策（有意拦截，非死胡同） |
| 20 | 合同不匹配/新鲜度超期（ml_model_store SystemExit） | fail-loud | C ✓已有 | 报错补全重训命令 `python private/experiments/train_ml_daily.py --force` |
| 21 | 回放拒绝未来模型/未来价格（:276/303） | fail-loud ✓ | C | 报错列出可用历史 artifact 目录，供 `--models-dir` 选择 |
| 22 | artifact 目录已存在（:226 FileExistsError） | 同日重训冲突 | A | 确认 save 路径自动加后缀（测试已钉两目录行为）；否则补后缀逻辑 |
| 23 | universe/industry_neutral 不匹配（P1-13 新增校验） | 当前无校验（静默错） | C | 新校验报错含"重训或改回配置"两个出口 |

**信号层**

| # | 路径 | 现状 | 修后出口类 | 具体出口 |
|---|------|------|-----------|----------|
| 24 | 基本面/行业注入失败（ml_model_store:162-186，P1-12） | **静默 0 填充**（比卡住更糟） | B/C | 覆盖率≥阈值：降级+结果显式标注；<阈值：fail-loud 含预热命令 |

### 11.2 两个新工具（C 类出口的兑现载体）

**`scripts/prewarm_cache.py`（预热，新建）**
```
python scripts/prewarm_cache.py --config private/configs/config.yaml \
    --start 2016-11-24 --end 2026-11-26 \
    [--daily] [--minute] [--index] [--fundamental] [--industry] [--constituents] [--futures]
```
- 默认全类型；覆盖 universe ∪ benchmark ∪ ml_train_pool ∪ 指数 ∪ 期货品种。
- 逐类报告成功/失败/跳过，失败清单落盘；**这是所有 StrictCacheMiss 报错指引的统一落点**（当前指数/分钟无预热入口的缺口一并补上）。
- 幂等：已有新鲜缓存跳过；可 cron 每日盘后跑。

**`scripts/preflight.py`（预检，新建）**
```
python scripts/preflight.py --config ... --start ... --end ... [--oos-start ...]
```
- 长任务启动前秒级检查：① 各缓存类型覆盖率（对照 universe）② oos_start 在数据范围内 ③ 配置冲突键 ④ 模型 artifact 新鲜度/合同 ⑤ 快照磁盘空间。
- 输出"可跑/缺什么/补的命令"清单；接入 `run_daily_ml.sh` 与训练入口作第 0 步（`--skip-preflight` 可跳过）。
- **目的：把"跑 3 小时后死在数据缺失"变成"启动前 10 秒告诉你缺什么"。**

### 11.3 降级留痕（B 类的可信度保障）

- 所有 B 类路径向 `result['degradations']` 追加记录（类型/标的/原因/时间）。
- 运行结束打印摘要：`本次运行 N 处降级：指数缓存陈旧 1 天、3 只股票基本面缺失…`；回测/训练结果文件携带该字段。
- 覆盖率红线（Phase 6）是 B 类的下限：降级可以，**降级到结果不可采信时必须升级为 C 类报错**。

### 11.4 验收：死胡同扫描 + 混沌测试

1. **静态扫描**：`grep` 全部 raise/SystemExit 位点（当前 60+），逐一对照矩阵登记出口类与出口命令；新增位点必须登记（review checklist）。
2. **混沌测试**（`tests/test_no_dead_ends.py`，mock 注入每类故障）：
   - 注入 #2/3/4/7/9/10/16/24 各故障 → 断言：运行**完成且带降级标记**，或**退出且 stderr 含可执行命令**；
   - 对每个 C 类：执行报错中的命令（mock 环境）后重跑 → 断言成功。**"照指引做一次必过"是机器验证的，不是口头承诺。**
   - 当前四个 P0 复现场景作为首批用例（先红后绿）。
3. **可选跟进（不阻塞合并）**：长回测 checkpoint/resume——按窗口落盘中间结果，失败后从最后完成窗口续跑。训练已天然按 artifact 增量（retrain_days 节流），回测侧补齐后"任何中断都不浪费已完成计算"。

---
