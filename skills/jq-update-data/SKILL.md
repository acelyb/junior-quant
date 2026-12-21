---
name: jq-update-data
description: 用 junior-quant 自带工具更新行情、指数成分和基本面缓存，检查覆盖率，冻结可复现的数据快照。适用于补数据、数据过期和缓存缺失。
---

# 更新与检查数据

执行大批量任务前按[内存预算与动态调整](../jq-workflow/SKILL.md#内存预算与动态调整)检查余量。按标的分批预热，再检查全池覆盖。

从仓库根目录运行。联网取数需要安装 `python -m pip install -e '.[data]'`。先确认用户指定的标的池、日期、复权方式及缓存位置。`QUANT_CACHE_DIR` 可以覆盖缓存位置，`QUANT_STRICT_CACHE=1` 或冻结目录会阻止预热。复现旧实验时保留指定快照。

[安装选项](../../README.md#安装选项)列出各数据源的准备工作。新建本地配置时通过 `--config configs/local.yaml` 或 `JQ_CONFIG` 指定路径，先核对配置与实际缓存目录。

## 先检查覆盖

示例使用 `configs/example.yaml` 的沪深 300 股票池。下列起点用于演示，实际应与消费行情的任务一致。

```bash
python scripts/preflight.py --config configs/example.yaml --start 2019-01-01 --adjust qfq
```

预检在本地读取缓存。按日线、成分、指数、分钟数据分别看缺失和滞后。日线文件键包含股票代码、复权方式和起点，同一股票换起点会命中另一份数据。预检把滞后超过七个自然日的股票列为警告，若要生成当日预测，还需比对实际行情末日与目标交易日。

若要比较不同起点文件的历史跨度，可运行[日线扫描](../../scripts/scan_cache_coverage.py)。示例依赖已有的成分缓存，缺失时会停止。先确认输出路径未使用。

```bash
python scripts/scan_cache_coverage.py --config configs/example.yaml \
  --universe csi300 --read-only --history-since 2019-01-01 \
  --asof 2025-12-31 --out reports/coverage-review.csv
```

`--read-only` 禁止联网和更新缓存，仍会写报告。省略它可能刷新成分名单。默认报告为 `reports/cache_coverage_<股票池>.csv`，同名会覆盖。可加 `--sample 3` 先检查前三只。起点、末日和无可用日线分别计数，见[数据设计](../../docs/data.md#一份日线怎样进入缓存)。

## 按缺口更新

以下命令会联网并写入活动缓存。可先给日线命令加 `--limit 3` 检查数据源，再去掉限制更新全池。

```bash
python scripts/prewarm_cache.py --config configs/example.yaml --start 2019-01-01 --adjust qfq --constituents --daily --index
python scripts/preflight.py --config configs/example.yaml --start 2019-01-01 --adjust qfq
```

按任务另选 `--fundamental`、`--industry`、`--minute` 或 `--futures`。省略数据类型会预热全部类型。`--end` 对股票日线不构成历史截断，历史分析还需在使用端限制可见日期。核对成功数、失败标的和预检退出码，失败时仅补对应数据类型。

## 需要固定数据时

```bash
python scripts/snapshot.py ls
python scripts/snapshot.py freeze --cache-dir data/cache --reason '示例回测基线'
```

冻结会创建快照。记录返回的快照 ID、缓存目录和起止日期。快照只覆盖指定目录，另行核对其它数据源的版本。

## 批量失败复核

按[批量取数说明](../../docs/data.md#股票批量取数失败怎么办)检查本次日志指向的清单。严格快照缺键时先核对快照和配置。失败清单写入失败时检查报告目录权限和磁盘余量。离线验证用 `python -m unittest tests.test_stock_batch_inputs`。
