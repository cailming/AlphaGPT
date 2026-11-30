# P6.8 首周研究运行验收

本周按交易所计划观察 2026-11-30 至 12-04。资金因子按计划入场日归属，模型按及时预测的信号日归属，账户按实际模拟账户日归属。晚于报告时点的收益留空。11-27 的报告单列为期前依据。

## 在 ubuntu92 查看或重试

```sh
cd /home/gc/gcdev/alphagpt/AlphaGPT
root="$PWD/reports/ashare_p58_p6/research.NK4sD5"
week="$root/agu/alphagpt/weekly/2026-11-30"
less "$week/latest/weekly_research.md"
cat "$week/latest/manifest.json"
bash "$root/mode.sh" ashare.p68_weekly --root "$root"
```

五份周报包括 Markdown、JSON 以及模型、账户、资金三个指标 CSV。独立清单记录五个文件的 SHA256，`latest` 指向一份不可变修订。已有输入重复运行会复用同一修订。数据源校验失败时，程序保存失败记录到 `errors/`，保留上一份完整周报并返回非零退出码。每日报表仍由 P6.7 导出，并核对原报告路径、正式行情日、生成时间和文件散列。

ubuntu92 已有的盘前和盘后研究入口在原任务结束后刷新周报。开关为 `$root/p68/week.enabled`。自动跟踪截止于 12-14 当晚，以便读取 12-04 信号最后一个计划退出开盘及其晚间标签。日历缺行情、尚未取得可信标签或后到证据的窗口按实际状态留档，之后仍可独立重试汇总。ubuntu77 继续承担原生产任务。

## 读数口径

- 盘前检查关联 cron 启动回执、具名调度日志、08:40 检查记录及原始两源排名散列。资金 CSV 每行为一个来源的一个因子，多个因子会涉及同一只股票。覆盖率分母为该来源当次研究候选数。V2 缺失字段在 CSV 中保留。五分位和成本场景保存在 JSON。
- 模型 CSV 中 `OWN` 统计独立股票池，`COMMON7` 统计七方法共同池。支持度按 0–4、5–19、20 及以上统计。等权使用股票池收益；无有效排序时 Rank IC 留空。核验的正式零预测日会保留。标签依据原冻结经济收益计算与交易日历。
- 账户 CSV 每行对应一个实际归档的账户日。成交金额为当日模拟买卖金额之和，换手率、现金、费用和估值沿用冻结账本。权益未明时单列涉及股票、参考金额和资产占比，严格净值可缺失。两类账户各从自己的冻结后首日对账。首日成交明细的直接依据是 `p66/first-open/first_open_settlement_review.json`。
- 12-07 关注资金首批标签、18 因子和 C 组正式预测。若有正式分数，核对模型权重、训练归一化参数、有限值、发布时间和下一交易日账户资格。补丁任务到期使用后续实际盘后日志核验。

## 在工作站取得待同步文件

将 `day` 设为已有正式日报的行情日。以下命令从日期入口解析到一份固定修订，避免传输期间日报发生切换。Google Drive 中的对应目录为 `agu/alphagpt/daily/<行情日>/`，首周汇总为 `agu/alphagpt/weekly/2026-11-30/`。

```sh
day=2026-11-27
root=/home/gc/gcdev/alphagpt/AlphaGPT/reports/ashare_p58_p6/research.NK4sD5
source_rev=$(ssh ubuntu92 "readlink -e '$root/agu/alphagpt/daily/$day'")
dest="agu/alphagpt/daily/$day"
if [ -n "$source_rev" ]; then
    mkdir -p "$dest"
    for name in daily_research.md daily_research.json research_progress.csv run_status.json export_manifest.json; do
        scp "ubuntu92:$source_rev/$name" "$dest/" || break
    done
fi
```

工作站已通过现有 Google Drive 连接上传并回读五个日报文件的名称、字节数及目标父目录。服务器与工作站另行核对 SHA256。定时任务负责在 ubuntu92 生成归档；后续上传使用已授权的工作站连接。
