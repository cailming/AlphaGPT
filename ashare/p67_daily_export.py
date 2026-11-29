"""Export verified P6.6 daily artifacts and a point-in-time operating status."""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, time, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from sqlalchemy import text

from .daily import AShareDailyLoader
from .p4_action_pipeline import atomic_json, canonical, exclusive, read_json
from .p4_subset_inputs import hash_file
from .p55_daily import CHINA, now_shanghai
from .p55_reports import artifact
from .p66_calendar import next_session, planned_open
from .p66_daily_report import scheduler

FILES = ("daily_research.md", "daily_research.json", "research_progress.csv")
BASE = ("absolute", "excess", "rank", "ma20_reversal", "equal_weight")
FUND = ("stock_main_force_daily", "stock_main_force_daily_v2")
LABEL = {"formal":"正式行情", "base":"基础模型数量", "enhanced":"增强模型",
         "fund":"资金采集与盘前截止", "accounts":"账户对账", "nav":"严格净值",
         "rights":"探索账户未决权益", "jobs":"定时任务", "maturity":"成熟标签程序",
         "freshness":"日报更新时间"}
ZH = {"NORMAL":"正常", "WAITING":"等待", "ALERT":"异常"}
ONE = timedelta(days=1)


def expected_session(now):
    day = now.date() if now.time() >= time(18) else now.date() - ONE
    while planned_open(day) is False:
        day -= ONE
    return day if planned_open(day) else None


def previous_counts(progress, day):
    with progress.open(newline="", encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["scope"] == "own" and r["formal_date"] < day]
    if not rows:
        return {}
    prior = max(r["formal_date"] for r in rows)
    return {r["model"]:int(r["predictions"]) for r in rows if r["formal_date"] == prior and r["predictions"]}


CRON_SLOTS = ("18:10", "19:10", "20:10", "21:10", "22:10", "23:35")


def cron_starts(nightly, day):
    """Read actual launch receipts. A missing journal does not establish an outage."""
    wrapper = nightly.with_name("run-nightly.sh")
    command = f" CMD (/bin/bash {wrapper} >> {nightly} 2>&1)"
    try:
        result = subprocess.run(
            ["journalctl", "-q", "-u", "cron", "--since", f"{day} 18:00:00",
             "--until", f"{day} 23:59:59", "--output=json", "--output-fields=MESSAGE",
             "--grep", "CMD .*run-nightly[.]sh"], check=False, timeout=10, capture_output=True, text=True)
        if result.returncode != 0:
            return None
        records = [json.loads(line) for line in result.stdout.splitlines()]
        return sorted(datetime.fromtimestamp(int(row["__REALTIME_TIMESTAMP"])/1_000_000, CHINA).isoformat()
                      for row in records if row["MESSAGE"].endswith(command))
    except (OSError, ValueError, KeyError, subprocess.TimeoutExpired):
        return None


def nightly_rounds(path, root, day):
    """Link each wrapper end to its named post start, including an end after midnight."""
    if not path.is_file():
        return []
    dates = {day.isoformat(), (day + ONE).isoformat()}
    folder = root/"schedule-logs"/day.isoformat()
    rounds, open_runs = [], []
    ends_due = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if line[:10] not in dates:
                continue
            pieces = line.strip().split()
            if len(pieces) < 2:
                continue
            at = pieces[0]
            if pieces[1] == "post" and len(pieces) == 3:
                post = Path(pieces[2])
                if post.parent == folder and post.match("post.*.log"):
                    row = {"post_at":at, "log":str(post)}
                elif pieces[2] == "ALREADY_RUNNING" and (at[:10] == str(day) or ends_due):
                    row = {"post_at":at, "skipped":"post ALREADY_RUNNING"}
                else:
                    continue
                if ends_due:
                    for other in open_runs:
                        other["ambiguous"] = True
                    row["ambiguous"] = True
                rounds.append(row)
                open_runs.append(row)
                ends_due += 1
            elif pieces[1] == "FROZEN_P55_ALREADY_RUNNING" and at[:10] == str(day):
                rounds.append({"post_at":at, "skipped":pieces[1]})
            elif match := re.fullmatch(r"\S+ frozen_exit=(\d+) research_exit=(\d+)", line.strip()):
                outcome = {"finished_at":at, "frozen_exit":int(match[1]), "research_exit":int(match[2])}
                if ends_due == 1 and not open_runs[0].get("ambiguous"):
                    open_runs[0].update(outcome)
                elif ends_due or at[:10] == str(day):
                    rounds.append({"ambiguous":True, **outcome})
                if ends_due:
                    ends_due -= 1
                    if not ends_due:
                        open_runs.clear()
    return rounds


def schedule_check(phases, wrappers, launches, day, now):
    overdue = now.date() > day
    failed, pending, unknown = [], [], []
    for phase in ("close", "post"):
        runs = phases.get(phase, [])
        if not runs or runs[-1]["exit"] is None:
            pending.append(phase)
        for run in runs:
            if run["exit"] not in (0, None):
                failed.append(f"{phase} EXIT={run['exit']}")
            failed.extend(run.get("failed_steps", []))

    slots = {slot for slot in CRON_SLOTS if overdue or slot <= now.strftime("%H:%M")}
    starts = sorted(datetime.fromisoformat(s).astimezone(CHINA) for s in (launches or []))
    verified = {s.strftime("%H:%M") for s in starts}
    if not wrappers:
        pending.append("nightly")
    if launches is None or (not starts and wrappers):
        unknown.append("cron start receipts unavailable")
    else:
        pending.extend(sorted(slots - verified))
    completed = []
    # A wrapper does not log a common cron PID. Match only when one possible
    # recorded launch precedes the post. Interleaved outputs remain unattributed.
    for row in wrappers:
        if row.get("frozen_exit") or row.get("research_exit"):
            failed.append(f"nightly {row['finished_at']} frozen={row['frozen_exit']} research={row['research_exit']}")
        if row.get("ambiguous") or not row.get("post_at"):
            unknown.append("unattributed wrapper output")
            continue
        at = datetime.fromisoformat(row["post_at"])
        possible = [s for s in starts if s.replace(microsecond=0) <= at]
        if len(possible) != 1:
            unknown.append(f"unattributed post {row['post_at']}")
            continue
        start = possible[0]
        starts.remove(start)
        slot = start.strftime("%H:%M")
        if row.get("skipped"):
            failed.append(f"{slot} {row['skipped']}")
        elif row.get("finished_at"):
            completed.append(slot)
        else:
            pending.append(f"{slot} wrapper has no recorded exit")
    if starts and not unknown:
        pending.extend(s.strftime("%H:%M") + " has no post receipt" for s in starts)
    detail = {"failed":failed, "missing_or_unfinished":pending, "unattributed":sorted(set(unknown)),
              "verified_launch_slots":sorted(verified), "completed_slots":completed}
    if failed or (overdue and pending):
        return "ALERT", detail
    return ("WAITING" if pending or unknown else "NORMAL"), detail


def maturity_check(maturity, wrappers, phases, day, now):
    missing, stale, invalid = [], [], []
    for name in ("six", "seven"):
        value = maturity.get(name)
        if not value:
            missing.append(name)
            continue
        try:
            stamp = datetime.fromisoformat(value)
            if stamp.utcoffset() is None or stamp > now:
                invalid.append(name)
            elif stamp.astimezone(CHINA).date() < day:
                stale.append(name)
        except (TypeError, ValueError):
            invalid.append(name)
    failures = [r["finished_at"] for r in wrappers if r.get("frozen_exit")]
    failures.extend(line for run in phases.get("post", []) for line in run.get("failed_steps", [])
                    if " group_c_report EXIT=" in line)
    state = "NORMAL"
    if invalid or failures or ((missing or stale) and now.date() > day):
        state = "ALERT"
    elif missing or stale:
        state = "WAITING"
    return state, {"expected_formal_day":str(day), "evaluation_asof":maturity, "missing":missing,
                   "stale":stale, "invalid":invalid, "failed_jobs":failures}


def observations(root, report, day, now, formal, prior, phases, wrappers, launches=None):
    end = day.isoformat()
    overdue = now >= datetime.combine(day + ONE, time.min, CHINA)
    pending = "ALERT" if overdue else "WAITING"
    current = report.get("market", {}).get("date") == end
    checks = {}

    def put(key, state, detail):
        checks[key] = {"state":state, "detail":detail}

    missing = report.get("calendar", {}).get("missing_formal", [])
    formal_state = ("ALERT" if missing else "NORMAL") if formal else pending
    put("formal", formal_state, {"expected":end,"formal_bars_observed":formal,"missing_sessions":missing})
    models = report.get("models", {}) if current else {}
    counts = {k:models.get(k, {}).get("predictions") for k in BASE}
    dropped = [k for k,n in counts.items() if n is not None and (n == 0 or
               (prior.get(k,0) and n*2 <= prior[k]))]
    unavailable = [k for k,n in counts.items() if n is None]
    put("base", "ALERT" if dropped else pending if unavailable else "NORMAL",
        {"counts":counts,"prior_report_counts":prior,"dropped":dropped,"unpublished":unavailable})
    recovery = report.get("calendar", {}).get("enhanced_recovery", {})
    predicted = recovery.get("earliest_clean_signal_if_future_pairs_pass")
    enhanced = {k:models.get(k, {}).get("predictions") for k in ("factors18", "group_c")}
    if any(n is None for n in enhanced.values()):
        state = pending
    elif min(enhanced.values()) > 0:
        state = "NORMAL"
    else:
        state = "WAITING" if predicted and end < predicted and recovery.get("current_missing_20d_inputs") else "ALERT"
    put("enhanced", state, {"formal_counts":enhanced, "conditional_recovery":predicted})

    entry = next_session(day)
    fund = report.get("fund_factor_research", {})
    coverage = {key:fund.get("scores", {}).get(key, {}).get("factors", {}).get("total", {}).get("scored")
                for key in FUND} if fund.get("signal") == end else {}
    deadline = datetime.combine(entry, time(9,15), CHINA) if entry else None
    state = "NORMAL" if all(coverage.get(k) for k in FUND) else "ALERT" if deadline and now >= deadline else "WAITING"
    # Also check the emergency run for the most recent opening that has actually become due.
    morning_day = now.date() if planned_open(now.date()) and now.time() >= time(8,40) else day
    logs = sorted((root/"p67/preopen"/morning_day.isoformat()).glob("*.json"))
    recent = read_json(logs[-1]) if logs else {}
    if recent.get("entry") == str(entry) and recent.get("status") == "COMPLETE":
        state = "NORMAL"
    if recent.get("status") in ("ERROR","ABSTAINED") or any(
            r.get("status") in ("PUBLISHED_ZERO_COVERAGE","ABSTAINED") for r in recent.get("sources", {}).values()):
        state = "ALERT"
    # Monitoring starts at the first scheduled opening after P6.7 installation.
    if (morning_day >= date(2026,11,30) and not recent and
            now >= datetime.combine(morning_day,time(9,15),CHINA)):
        state = "ALERT"
    put("fund", state, {"scored":coverage, "target":str(entry) if entry else None,
                        "emergency_expected_on":str(morning_day),"last_emergency":recent.get("status"),
                        "emergency_reason":recent.get("reason")})

    afile = root/"p67/accounts/latest.json"
    aud = read_json(afile) if afile.is_file() else {}
    tracks = {name:aud.get(name, {}).get("state") for name in ("strict","exploratory")}
    state = "ALERT" if "ALERT" in tracks.values() else "NORMAL" if set(tracks.values()) == {"NORMAL"} else "WAITING"
    if (not aud and day >= date(2026,11,30)) or (aud and str(aud.get("observed_at",""))[:10] < end):
        state = pending if state != "ALERT" else state
    put("accounts", state, {"tracks":tracks,"observed_at":aud.get("observed_at")})
    accounts = report.get("accounts", {}) if current else {}
    strict = accounts.get("strict", {})
    unknown = [k for k,r in strict.get("accounts", {}).items() if r["nav"] is None]
    put("nav","ALERT" if unknown else "NORMAL" if strict.get("status") == "CURRENT" else pending,
        {"unconfirmed_accounts":unknown, "account_date":strict.get("date")})
    explore = accounts.get("exploratory", {})
    large = {k:{"amount":r.get("affected_reference_amount"),"share":r.get("affected_asset_share")}
             for k,r in explore.get("accounts", {}).items() if (r.get("affected_asset_share") or 0) >= .05}
    put("rights","ALERT" if large else "NORMAL" if explore.get("status") == "CURRENT" else "WAITING",
        {"account_status":explore.get("status"),"at_least_5pct_reference_exposure":large})

    state, detail = schedule_check(phases, wrappers, launches, day, now)
    put("jobs",state,detail)
    maturity = report.get("evaluation_asof", {}) if current else {}
    put("maturity", *maturity_check(maturity, wrappers, phases, day, now))
    generated = report.get("generated_at")
    final_retry = datetime.combine(day,time(23,35),CHINA)
    stale = overdue and (not generated or datetime.fromisoformat(generated) < final_retry)
    put("freshness","ALERT" if stale else "NORMAL" if current else pending, {"report_generated_at":generated,
        "report_formal_day":report.get("market", {}).get("date"),"expected_formal_day":end})
    return checks


def priority(checks):
    states = {v["state"] for v in checks.values()}
    return "ALERT" if "ALERT" in states else "WAITING" if "WAITING" in states else "NORMAL"


def summary_text(checks):
    lines = ["## 研究运行异常摘要", "", "| 监控事项 | 状态 | 观测值 |", "|---|---|---|"]
    for k,v in checks.items():
        detail = json.dumps(v["detail"],ensure_ascii=False,sort_keys=True,separators=(",", ":")).replace("|","\\|")
        lines.append(f"| {LABEL[k]} | {ZH[v['state']]} | {detail} |")
    return "\n".join(lines)


def export_bundle(out, source, manifest, day, summary):
    day_root = out/"revisions"/day
    bundle = hashlib.sha256(canonical({"source_files":manifest,"summary":summary})).hexdigest()
    dest = day_root/bundle
    with exclusive(out):
        day_root.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=out, prefix=".export-") as tmp:
            stage = Path(tmp)/"bundle"
            if not dest.exists():
                stage.mkdir()
                for name in FILES:
                    checked = artifact(source, name, manifest[name])
                    shutil.copyfile(checked, stage/name)
                md = stage/"daily_research.md"
                title, sep, body = md.read_text(encoding="utf-8").partition("\n")
                md.write_text(title+sep+"\n"+summary_text(summary["checks"])+"\n"+body,encoding="utf-8")
                atomic_json(stage/"run_status.json",summary)
                atomic_json(stage/"export_manifest.json",{"bundle":bundle,"source_files":manifest,
                    "source_revision":str(source), "files":{p.name:hash_file(p) for p in stage.iterdir()}})
                os.rename(stage,dest)
            record = read_json(dest/"export_manifest.json")
            if (record["bundle"] != bundle or record["source_files"] != manifest
                    or set(record["files"]) != {*FILES,"run_status.json"}):
                raise ValueError("Unexpected export manifest")
            for name,digest in record["files"].items():
                artifact(dest,name,digest)
            link = Path(tmp)/day
            link.symlink_to(dest.relative_to(out),target_is_directory=True)
            os.replace(link,out/day)
    return out/day


def run(root, legacy, out):
    status = root/"p67/export"
    with exclusive(status):
        try:
            return run_locked(root, legacy, out)
        except Exception as error:
            # A failed source check or connection must not replace a verified day bundle.
            moment = now_shanghai()
            record_status(status,moment,{"state":"ALERT","reason":"EXPORT_OR_INPUT_VERIFICATION_FAILED",
                                         "error_type":type(error).__name__,"export":None})
            raise


def record_status(folder, moment, result):
    recorded = result | {"observed_at":moment.isoformat()}
    revision = folder/str(moment.date())
    revision.mkdir(exist_ok=True)
    atomic_json(revision/(moment.strftime("%H%M%S.%f")+".json"),recorded)
    atomic_json(folder/"latest.json",recorded)


def run_locked(root, legacy, out):
    now = now_shanghai()
    expected = expected_session(now)
    status_root = root/"p67/export"
    if expected is None:
        record_status(status_root,now,{"state":"WAITING","reason":"SCHEDULE_UNCONFIRMED","export":None})
        return None
    source = (root/"p66/daily/latest").resolve()
    report, manifest, prior = {},{},{}
    if source.is_dir():
        manifest = read_json(source/"report_files.json")
        if set(manifest) != set(FILES):
            raise ValueError("Incomplete daily report manifest")
        for name in FILES:
            artifact(source,name,manifest[name])
        report = read_json(source/"daily_research.json")
        prior = previous_counts(source/"research_progress.csv", expected.isoformat())
    with AShareDailyLoader().engine.begin() as conn:
        conn.execute(text("SET TRANSACTION READ ONLY"))
        formal = conn.scalar(text("SELECT EXISTS(SELECT 1 FROM public.market WHERE not_billing=1 AND stock_code IS NOT NULL AND trade_date=:d)"),
                             {"d":expected})
    phases = scheduler(root,expected.isoformat())
    nightly = legacy.parent/"nightly.log"
    wrappers = nightly_rounds(nightly, root, expected)
    launches = cron_starts(nightly, expected)
    checks = observations(root,report,expected,now,formal,prior,phases,wrappers,launches)
    summary = {"state":priority(checks),"expected_session":expected.isoformat(),"checks":checks}
    available = report.get("market",{}).get("date") == expected.isoformat()
    destination = export_bundle(out,source,manifest,expected.isoformat(),summary) if available else None
    record_status(status_root,now,summary | {"export":str(destination) if destination else None})
    print(summary["state"], summary["expected_session"], destination or "DAILY_REPORT_PENDING")
    return destination


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--legacy",type=Path,help="Original P5 V2 ledger")
    a = p.parse_args()
    root = a.root.resolve()
    legacy = a.legacy or root.parents[1]/"ashare_p5_next/pnext.bT5Erw/ledger"
    run(root,legacy,root/"agu/alphagpt/daily")


if __name__ == "__main__":
    main()
