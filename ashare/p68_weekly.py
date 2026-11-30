"""Publish the 2026-11-30 research week from verified archives in Beijing time."""
import argparse
import csv
from datetime import date, time, timedelta
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from . import p68_week_accounts, p68_week_funds, p68_week_models
from .p4_action_pipeline import atomic_json, exclusive, read_json
from .p4_subset_inputs import hash_file
from .p55_daily import now_shanghai, parse_clock
from .p55_reports import artifact
from .p58_fund_snapshot import sha
from .p66_calendar import planned_open
from .p67_daily_export import FILES as DAILY_FILES

START = date(2026, 11, 30)
DAYS = [d.isoformat() for d in (START + timedelta(days=i) for i in range(5)) if planned_open(d)]
SECTIONS = {"model": p68_week_models, "portfolio": p68_week_accounts, "fund": p68_week_funds}
FILES = {"weekly_research.json", "weekly_research.md"} | {f"weekly_{s}_metrics.csv" for s in SECTIONS}


def daily_archive(root, day, asof):
    """Pin the P6.7 revision, check all four files and trace the three original P6.6 files."""
    base = root / "agu/alphagpt/daily"
    link = base / day
    if not link.exists() and not link.is_symlink():
        return None
    folder = link.resolve(strict=True)
    if folder.parent != (base / "revisions" / day).resolve():
        raise ValueError(f"Unexpected daily revision for {day}")
    manifest = read_json(folder / "export_manifest.json")
    if set(manifest["files"]) != {*DAILY_FILES, "run_status.json"} or set(manifest["source_files"]) != set(DAILY_FILES):
        raise ValueError(f"Incomplete daily export manifest for {day}")
    for name, digest in manifest["files"].items():
        artifact(folder, name, digest)
    status = read_json(folder / "run_status.json")
    if (status["expected_session"] != day or manifest["bundle"] != folder.name
            or sha({"source_files": manifest["source_files"], "summary": status}) != folder.name):
        raise ValueError(f"Daily status or content hash disagrees for {day}")
    source = Path(manifest["source_revision"]).resolve(strict=True)
    if source.parent != (root / "p66/daily/revisions" / day).resolve():
        raise ValueError(f"Unexpected original report path for {day}")
    if read_json(source / "report_files.json") != manifest["source_files"]:
        raise ValueError(f"Original report manifest changed for {day}")
    for name, digest in manifest["source_files"].items():
        artifact(source, name, digest)
    if any(manifest["files"][n] != manifest["source_files"][n] for n in ("daily_research.json", "research_progress.csv")):
        raise ValueError(f"Export disagrees with original JSON or CSV for {day}")
    report = read_json(folder / "daily_research.json")
    generated = parse_clock(report["generated_at"])
    if (report["market"]["date"] != day or source.name != report["generated_at"].replace(":", "-")
            or day > generated.date().isoformat() or generated > asof):
        raise ValueError(f"Daily report date or publication time disagrees for {day}")
    return {"state": "ARCHIVED", "formal_date": day, "stocks": report["market"]["stocks"],
            "generated_at": report["generated_at"], "revision": str(folder.relative_to(root)),
            "source_revision": str(source.relative_to(root)), "manifest_sha256": hash_file(folder / "export_manifest.json"),
            "files": manifest["files"], "monitor": status["state"],
            "checks": {k: v["state"] for k, v in status["checks"].items()}}


def collect(root, asof):
    today = asof.date().isoformat()
    daily = {}
    for day in DAYS:
        if day > today:
            daily[day] = {"state": "FUTURE_SESSION"}
            continue
        item = daily_archive(root, day, asof)
        if item is None:
            state = "OVERDUE_EXPORT" if day < today else "AWAITING_CLOSE" if asof.time() < time(18) else "AWAITING_EXPORT"
            item = {"state": state}
        daily[day] = item
    return {"first_session": DAYS[0], "last_session": DAYS[-1], "timezone": "Asia/Shanghai",
            "daily": daily, "prior_daily": daily_archive(root, "2026-11-27", asof),
            **{key: module.collect(root, DAYS, asof) for key, module in SECTIONS.items()}}


def markdown(data, generated):
    lines = ["# AlphaGPT 首周研究汇总", "", f"研究窗口为 {DAYS[0]} 至 {DAYS[-1]}，本修订生成于北京时间 {generated}。",
             "", "| 交易日 | 日报 | 资金盘前检查 | 严格账户 | 探索账户 |", "|---|---|---|---|---|"]
    for day, item in data["daily"].items():
        tracks = data["portfolio"]["days"][day]
        preopen = data["fund"]["entries"][day]["preopen"]["status"]
        lines.append(f"| {day} | {item['state']} | {preopen} | {tracks['strict']} | {tracks['exploratory']} |")
    opening = data["portfolio"]["first_open"]
    lines.extend(["", f"严格账户首日验收状态为 {opening['status']}。冻结计划中 {opening['accounts_with_candidates']} 户有候选，"
                  f"{opening['cash_only_accounts']} 户无排序信号。账户 CSV 各行对应一个实际归档账户日。", "",
                  "| 方法（独立股票池） | 及时归档日 | 有分数日 | 有成熟标签日 | 有效 Rank IC 日 | 完整 Top-20 日 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for row in data["model"]["rows"]:
        if row["scope"] == "OWN" and row["support_group"] == "ALL":
            lines.append("| " + " | ".join(str(row[k]) for k in
                         ("model", "timely_capture_days", "scored_days", "mature_label_days", "rank_ic_days", "full_top20_days")) + " |")
    lines.extend(["", "| 资金入场日 | 数据来源 | 总分覆盖 | 有效标签覆盖 | 排名实际发布时间 |", "|---|---|---:|---:|---|"])
    for row in data["fund"]["rows"]:
        if row["factor"] == "total":
            labels = row.get("label_coverage")
            lines.append(f"| {row['entry']} | {row['source']} | {row['scored']}/{row['pool_size']} | "
                         f"{'待成熟' if row.get('pending_labels') else '待核实' if labels is None else format(labels,'.2%')} | {row['published_at']} |")
    lines.extend(["", "资金原始快照、分数发布时间、各因子 Top-10/20 和已成熟评价见 JSON 与资金 CSV。"
                  "首批持有窗口为 11 月 30 日开盘至 12 月 7 日开盘。待成熟和证据不足的收益留空。", "",
                  "各方法的独立覆盖和七方法共同股票池另列于模型 CSV。严格与探索账户分别从各自的冻结起点统计。"
                  "达到 20 个有效成熟日、80% 标签覆盖及指标日期要求后，进入人工复核。"])
    return "\n".join(lines) + "\n"


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True, allow_nan=False)
                             if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def publish(out, data, now):
    key = sha(data)
    revision = out / "revisions" / key
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / "bundle"
        if not revision.exists():
            stage.mkdir()
            generated = now.isoformat()
            atomic_json(stage / "weekly_research.json", data | {"generated_at": generated})
            (stage / "weekly_research.md").write_text(markdown(data, generated), encoding="utf-8")
            for section, module in SECTIONS.items():
                write_csv(stage / f"weekly_{section}_metrics.csv", module.COLUMNS, data[section]["rows"])
            atomic_json(stage / "manifest.json", {"bundle": key, "files": {n: hash_file(stage / n) for n in sorted(FILES)}})
            revision.parent.mkdir(exist_ok=True)
            stage.rename(revision)
        manifest = read_json(revision / "manifest.json")
        if manifest["bundle"] != key or set(manifest["files"]) != FILES:
            raise ValueError("Weekly manifest differs from the expected file set")
        for name, digest in manifest["files"].items():
            artifact(revision, name, digest)
        archived = read_json(revision / "weekly_research.json")
        if sha({k: v for k, v in archived.items() if k != "generated_at"}) != key:
            raise ValueError("Weekly archive disagrees with its content address")
        link = Path(tmp) / "latest"
        link.symlink_to(revision.relative_to(out), target_is_directory=True)
        os.replace(link, out / "latest")
    return revision


def run(root):
    root = root.resolve(strict=True)
    out = root / "agu/alphagpt/weekly/2026-11-30"
    with exclusive(out):
        now = now_shanghai()
        try:
            return publish(out, collect(root, now), now)
        except Exception as error:
            problems = out / "errors"
            problems.mkdir(exist_ok=True)
            atomic_json(problems / (now.strftime("%Y%m%dT%H%M%S%f") + ".json"),
                        {"observed_at": now.isoformat(), "type": type(error).__name__, "detail": str(error)})
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(run(parser.parse_args().root))
