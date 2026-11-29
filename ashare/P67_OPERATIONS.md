# P6.7 研究运行验收

ubuntu77 的工作日 17:00 主程序负责生产资金计算。ubuntu92 的研究账户复用正式行情、已归档预测及真实观测时间。所有日期和时限均采用北京时间。

## 在 ubuntu92 查看

```sh
cd /home/gc/gcdev/alphagpt/AlphaGPT
root="$PWD/reports/ashare_p58_p6/research.NK4sD5"
cat "$root/p67/accounts/latest.json"
cat "$root/p67/export/latest.json"
ls -lt "$root/p67/research/2026-11-27/"
less "$root/agu/alphagpt/daily/2026-11-27/daily_research.md"
```

周一至周五 08:40 的独立盘前入口先核对交易所计划和现有资金名单，再归档运行状态。原盘后调度在严格、探索账户日归档后核对账户，在资金评价与统一日报发布后核对首批收益、增强模型恢复情况并导出日报。各阶段的退出码位于 `$root/schedule-logs/YYYY-MM-DD/`。08:40 的安装前后 crontab 位于 `$root/p67/schedule.gQehlI/cron.before` 和 `cron.after`；P5.8 保存的旧 crontab 是早期部署的历史记录。

## 资金首批评价和增强模型

```sh
bash "$root/mode.sh" ashare.p67_research_acceptance --root "$root"
```

入口读取最新 P6.6 日报中引用的资金评价修订，校验冻结政策、名单和标签文件的散列。它跟踪 11 月 30 日开盘这批 V1/V2 名单。12 月 7 日实际退出开盘价到达、持有窗口内各计划交易日均有正式行情、经济标签可确认后，按来源与因子展示首日诊断。指标包括 Rank IC、五分位收益、Top-10/20、等权超额与单边 5/10/25 bp 成本情景，以及在同一可评分股票池上的 MA20 对照。V2 的持仓程度与出货风险保留缺失标记。实际样本和覆盖不足的指标显示为空。

同一份结果记录 18 因子及 C 组正式通道的及时分数数目、能否作为下一交易日的账户输入和前瞻复核进度。输入来自日报引用的正式行情监控，沿用成对覆盖率 70%、20 日滚动因子及 16 日输入窗口。以 11 月 27 日为截止，两条通道均有 6 个无效输入日期；若后续覆盖持续合格，预计 12 月 7 日恢复。恢复须由两份实际及时名单确认。10 月行情补丁的分数仅保存在诊断归档。

当日结果位于 `$root/p67/research/<正式行情日期>/<内容散列>.json`。相同输入复跑复用同一修订。首日资金收益和增强模型恢复均保留独立的前瞻复核要求。达到至少 20 个有效成熟日期、80% 标签覆盖且可计算 Rank IC 和完整 Top-20 后，提交人工复核。

截至 2026 年 11 月 29 日，交易所年度页面列出 2026 年休市安排。2027 年工作日维持待公布状态，计划开市缺行情另列异常。[上交所年度休市安排](https://www.sse.com.cn/disclosure/dealinstruc/closed/)

分项操作见[账户验收](P67_ACCOUNT_ACCEPTANCE.md)、[资金盘前检查](P67_PREOPEN.md)及[日报导出与同步](P67_DAILY_EXPORT.md)。
