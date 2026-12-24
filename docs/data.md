# 配置与数据 · 怎样知道程序读到了什么

[系统架构](README.md) · [数据操作](../skills/jq-update-data/SKILL.md) · [因子与策略](scoring.md)

如果两次计算的结果不同，先比对实际配置路径、股票代码、复权方式、取数起点和每只股票的末日。即使文件刚刚更新，里面最后一条报价也可能是昨天的。

## 配置如何生效

先按[配置指南](configuration.md)确认当前入口读取的字段，再按[数据接口](data-contracts.md)核对输入。

[加载器](../jq_framework/config/loader.py) 将“选哪个文件”和“解析内容”分成两步。`find_config` 返回路径，`load_config` 用 `yaml.safe_load` 读取一份配置。各候选文件按优先级查找，字段不会自动合并。

1. 提供显式路径时优先使用。相对路径从仓库根目录解析，找不到就报错。
2. 没传路径时看 `JQ_CONFIG`。它指向的文件不存在时继续查找，所以排查时要打印实际路径。
3. 接着查找约定的市场配置。未指定市场时还会查找通用配置，最后可回退到 [示例配置](../configs/example.yaml)。
4. 嵌套取数需要沿用显式配置时，调用方可用 `use_config` 临时设置环境变量。离开作用域时恢复旧值。环境变量属于进程，并行任务不宜在线程间切换不同配置。

在仓库根目录运行 `python -c "from jq_framework.config.loader import find_config; print(find_config())"` 查看默认选择。复核传了 `--config` 的命令时，要把同一路径传给 `find_config`。

## 一份日线怎样进入缓存

[股票取数](../jq_framework/data/fetchers/fetcher.py) 的单股入口为 `get_stock_daily`，批量入口 `get_batch_daily` 返回按代码索引的行情表。每张表按日期升序排列，常用列为 `date / open / high / low / close / volume`。

```mermaid
flowchart TD
    K["代码、复权方式、起点"] --> P["定位 Parquet 文件"]
    P --> S{"严格快照模式"}
    S -->|是| H["精确命中则读取，缺失抛出 StrictCacheMiss"]
    S -->|否| R{"只读模式"}
    R -->|是| C["读取已有缓存，按参数处理缺失"]
    R -->|否| A{"需要更新吗"}
    A -->|否| B["复用已有数据"]
    A -->|是| U["获取增量或完整历史"]
    U --> V["校验日期、重叠价格与复权基准"]
    V --> W["校验通过后原子替换缓存"]
```

**为什么换起点会缺数据**　键为 `stock_{symbol}_{adjust}_{start}`。结束日期不在键里，便于追加新行情。换了起点就会找另一个文件。精确命中时只读入口可以返回整张表，做历史预测还要按截止日裁剪。

- `read_only=True` 缺少精确键时通常抛错。显式设置 `skip_missing=True` 后，非严格模式可选同代码、同复权方式下起点较早的文件，再按区间裁剪。没有可用文件时返回空表。候选文件损坏时停止，先修复文件。
- 活动缓存更新时，先判断能否追加。复权价格可能因分红等原因整体变动，`_bridge_adjusted_increment` 用重叠行情核对能否衔接。原始未复权数据有独立的追加检查。排查差异时同时查看修订记录和实际数据源。
- 批量取数会收集失败记录并检查覆盖率。股票有文件、文件非空、最新报价为目标日，是三个不同的检查。新增数据源还需处理[限流和重试](../jq_framework/data/fetchers/_ratelimit.py)。

**如何排查历史跨度**　[日线扫描脚本](../scripts/scan_cache_coverage.py)从同一配置目录加载成分名单和前复权日线，逐文件只读 `date` 列。它按股票汇总不同起点文件的最早和最晚有效日期，包含旧键。起点和末日分别与 `--history-since`、`--asof` 比较，等于目标日期也算达标。

| CSV 字段 | 含义 |
|---|---|
| `sym`、`files` | 成分代码和匹配文件数，包含损坏和空文件 |
| `min_start`、`max_end`、`end_str` | 最早日期、最晚日期和末日的文本表示。无可用日线时留空 |
| `note` | 区分无文件和有文件但无可用日期。读取失败时终端还会提示文件名 |

两个边界可能来自不同文件。即使都达标，也不能证明区间内没有断档。回测前仍需按实际起点和复权方式[检查指定缓存键](../skills/jq-update-data/SKILL.md#先检查覆盖)。

配置还有两个常用的环境覆盖项。`QUANT_CACHE_DIR` 指定取数使用的缓存目录，`QUANT_STRICT_CACHE=1` 开启严格缓存模式。用相同的 YAML 复跑却缺数据时，同时检查这两个值。

## 股票批量取数失败怎么办

[日线](../jq_framework/data/fetchers/fetcher.py)和[分钟线](../jq_framework/data/fetchers/fetcher_minute.py)按请求顺序返回。先看异常类型，再决定是否能继续。

| 现象 | 处理 |
|---|---|
| 必需缓存抛出 `StrictCacheMiss` | 记录 `cache_missing` 并停止。核对快照、日期和复权键，不用覆盖率豁免缺键 |
| 数据源抛出 `DataFetchError` | 记录 `fetch_error` 或 `merge_guard`，该股按空表计入覆盖率 |
| 返回空表 | 记录 `empty_result`，核对日期范围和该股是否有交易记录 |
| 文件读坏、字段错误等其他异常 | 保留原异常并停止，先检查输入和调用代码 |

覆盖率按非空股票数除以请求的不同股票数计算，低于 `data.min_batch_coverage` 时停止，默认 95%。阈值不大于零时关闭比例检查。仅非严格日线诊断可显式使用 `read_only=True, skip_missing=True` 检查缺口，不能据此认定覆盖完整。

失败清单位于 `reports/fetch_failures_daily_*.txt` 或 `reports/fetch_failures_minute_*.txt`，每批单独生成。每行依次为股票代码、分类和错误类型或空表说明。清单写完才发布。关闭进度仍会收到警告。遇到 `merge_guard` 时，按日志提示检查缓存合并冲突。

批次中止时，清单只含此前已收集的失败和触发中止的必需缓存缺失。解析或代码错误直接看原异常。如果中止前没有可记录的失败，就不会生成清单。

基本面单独处理。默认单股缺缓存抛出 `StrictCacheMiss` 或取数抛出 `DataFetchError` 时，告警并返回该股空表。显式允许部分缓存时仍保留可用组件。文件解析和合并错误会传给 IC 和回测调用方。

## 历史数据怎样保持可复验

| 要回答的问题 | 实现与限制 |
|---|---|
| 当时读的是哪份缓存 | [快照](../jq_framework/data/fetchers/snapshot.py) 用硬链接保存缓存树，清单记录文件统计摘要和成分文件摘要。活动缓存通过临时文件替换，旧链接仍指向原文件。直接原地改写会影响共享内容 |
| 当天哪些股票属于指数 | [成分时间线](../jq_framework/data/fetchers/constituent_history.py) 为每个日期选不晚于当天的最近快照，按日期返回不可变代码集合。缺少足够早的快照会报错。还需核对快照来源与生效时间 |
| 财报何时可用 | [财务归档](../jq_framework/data/fetchers/financial_archive.py) 保存原始响应并校验摘要。[基本面装配](../jq_framework/data/fetchers/fetcher_fundamental.py) 提供逐股数据。比较历史时同时核对报告期、披露日、采集时间和修订版本 |
| 期货合约切换会不会制造收益 | [连续合约](../jq_framework/data/fetchers/fetcher_futures.py) 记录主力切换、调整价格和收益。回测还要单独处理换月日，见[期货结算](backtest.md#期货怎样结算) |

[分钟行情](../jq_framework/data/fetchers/fetcher_minute.py)、[资金流](../jq_framework/data/fetchers/fetcher_fundflow.py)和[一致预期](../jq_framework/data/fetchers/fetcher_consensus.py)有各自的数据接口。接入前核对[额外依赖与限制](../README.md#数据源附加依赖)。冻结一份日线缓存不能证明其他来源也已冻结。

行情增量为空或降级沿用缓存时，检查时间单独存入缓存目录的 `.checked/<文件名>.ttl`，通过临时文件原子替换。它只对设备号、文件号、大小和修改时间均匹配的行情生效，不改变行情文件的修改时间或冻结指纹。标记缺失、过期或损坏时按行情文件本身判定；严格只读回放不依赖标记。共享缓存禁止原地改写或直接刷新文件时间。

**验证入口**　用[数据完整性测试](../tests/test_data_integrity.py)核对写入与更新，用[历史成分测试](../tests/test_constituent_history.py)和[财务归档测试](../tests/test_financial_archive.py)核对历史边界。

### 如何固定财报版本

可在 `multifactor.indicator_snapshot` 同时指定 `path`（相对运行目录或本机路径）、`sha256`（64 位小写十六进制摘要）和 `through`（证据覆盖截止日）。[只读装配](../jq_framework/data/fetchers/reviewed.py)要求 `read_only=True`，校验文件摘要，拒绝超期请求和不支持的基本面字段。市值仍从估值表读取，ROE、营收同比按各自对应的公告版本读取。停止或争议节点保留缺值，不能用上一份有效财报补齐。

模型标识使用摘要和截止日，不含本机路径。使用已有模型时必须核对输入版本。行情快照不包含这项保证；固定文件只能复现其内容，仍需另外验证历史披露覆盖。

## 展期数据缺失时如何处理

[期货取数](../jq_framework/data/fetchers/fetcher_futures.py)用主连交易日历逐日请求展期收益率。先区分是否有交易日，再看多少天有有效观测。

- 已知无来源品种直接返回空表。请求区间没有交易日时不发逐日请求，也不新建空缓存。
- 部分日期失败时记录缺失天数和总天数。只保留有效日期，真实零值保留。已有历史仍需通过合并校验。
- 有交易日却没有一条有效观测时抛出 `DataFetchError`，保留原缓存。需要该序列的回测停止，先核对数据源和历史覆盖。

只读模式只读取现有缓存。只读或命中未过期的空缓存时，会告警并返回空表，保留原文件。旧版空文件无法证明当时取数成功，复跑前请核对覆盖日期。
