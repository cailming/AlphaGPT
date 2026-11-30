"""Read the first week's pre-auction fund cohorts and frozen economic evaluations."""
from datetime import date, datetime, time
import json
from pathlib import Path
import subprocess

from .p4_action_pipeline import read_json
from .p4_subset_inputs import hash_file, parquet_read
from .p55_mature import COSTS
from .p55_reports import artifact, timestamp
from .p58_fund_snapshot import CHINA, SOURCES, sha, verified
from .p66_calendar import next_session
from .p66_fund_research import FUNDS, cutoff, previous_signal, read_capture, score_summary, snapshot_visible
from .p67_research_acceptance import fund_metrics

# Published in P66_FUND_RESEARCH.md before the first scheduled preopen run.
FIRST_SCORES = dict(zip(FUNDS, (
    "2e4ff237716ceb2d8decf44be8b57a54a77b71653f64829ea097415d825715a9",
    "78fbe32f5aee3ce25e5a8d8f8bd53cde306244cec477231bc439850863f203fb",
)))
COLUMNS = ("entry", "source", "factor", "status", "manifest_sha256", "scores_sha256",
           "snapshot_sha256", "snapshot_at", "files_ready_at", "published_at", "ranking_completed_at",
           "deadline", "pool_size", "raw_rows", "event_rows", "duplicate_stock_keys", "exit",
           "scored", "score_coverage", "abstained", "top10", "top20", "pending_labels",
           "label_coverage", "rank_ic", "equal_weight_return",
           *(f"top{k}_{suffix}" for k in (10, 20) for suffix in
             ("mean", "excess", "over_ma20", *(f"net_excess_{bp}bp_per_side" for bp in COSTS))))


def modified(path):
    return datetime.fromtimestamp(path.stat().st_mtime, CHINA)


def latest_evaluation(out, asof, policy):
    for obs in sorted((out / "observations").glob("????-??-??/*.json"), reverse=True):
        if modified(obs) > asof:
            continue
        record = read_json(obs)
        if timestamp(record["observed_at"]) > asof or not record.get("evaluation"):
            continue
        path = Path(record["evaluation"]).resolve()
        if path.parent != (out / "evaluations").resolve():
            raise ValueError("Foreign fund evaluation reference")
        report = read_json(path / "report.json")
        lineage = {k: v for k, v in report.items() if k not in ("evaluated_at", "policy_sha256", "label_file_sha256")}
        if (sha(lineage) != path.name or report["policy_sha256"] != policy
                or timestamp(report["evaluated_at"]) > asof):
            raise ValueError("Fund evaluation identity or time mismatch")
        artifact(path, "labels.parquet", report["label_file_sha256"])
        index = {(item["entry"], item["source"]): item for item in report["reports"]}
        if len(index) != len(report["reports"]):
            raise ValueError("Duplicate cohort in fund evaluation")
        return index, {"directory": str(path), "report_sha256": hash_file(path / "report.json"),
                       "evaluated_at": report["evaluated_at"], "formal_through": report["formal_through"],
                       "observation_sha256": hash_file(obs)}
    return {}, {}


def cron_receipts(root, day, asof):
    command = f" CMD (/bin/bash {root}/code/p58_research_schedule.sh preopen {root} >> {root}/scheduler.log 2>&1)"
    try:
        result = subprocess.run(["journalctl", "-q", "-u", "cron", "--since", f"{day} 08:40:00",
                                 "--until", f"{day} 08:40:59", "-o", "json", "--output-fields=MESSAGE",
                                 "--grep", "CMD .*p58_research_schedule[.]sh preopen"],
                                timeout=8, check=True, capture_output=True, text=True)
        found = []
        for line in result.stdout.splitlines():
            row = json.loads(line)
            when = datetime.fromtimestamp(int(row["__REALTIME_TIMESTAMP"]) / 1e6, CHINA)
            if row["MESSAGE"].endswith(command) and when <= asof:
                found.append(when.isoformat())
        return sorted(found)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


def preopen(root, day, asof, manifests):
    start = datetime.combine(day, time(8, 40), CHINA)
    deadline = start.replace(hour=9, minute=15)
    if asof < start:
        return {"status": "WAITING_FOR_0840", "cron_started_at": [], "runs": []}
    triggers = cron_receipts(root, day, asof)
    runs = []
    for path in sorted((root / "p67/preopen" / str(day)).glob("*.json")):
        if modified(path) > asof:
            continue
        rec = read_json(path)
        if timestamp(rec["finished_at"]) > asof:
            continue
        sources = rec.get("sources", {})
        for name, src in sources.items():
            if src.get("manifest_sha256") and src["manifest_sha256"] != manifests.get(name):
                raise ValueError("Preopen receipt differs from archived ranking")
        if rec["status"] == "COMPLETE" and (set(sources) != set(FUNDS)
                or not all(src.get("manifest_sha256") for src in sources.values())
                or rec.get("entry") != str(day)):
            raise ValueError("Incomplete source evidence in successful preopen receipt")
        runs.append({"receipt": str(path), "sha256": hash_file(path), "started_at": rec["started_at"],
                     "finished_at": rec["finished_at"], "outcome": rec["status"],
                     "snapshot_attempted": rec.get("snapshot_attempted"),
                     "already_published": rec.get("already_published"), "reason": rec.get("reason")})
    # The wrapper records the exact receipt produced by its fund step. A manual run
    # elsewhere in the session cannot establish completion of the scheduled call.
    linked = []
    for path in sorted((root / "schedule-logs" / str(day)).glob("preopen.*.log")):
        lines = path.read_text().splitlines()
        if not lines or not lines[0].endswith(" fund_preopen START"):
            continue
        began = timestamp(lines[0].split()[0])
        # The bash log has second precision, whereas journald preserves microseconds.
        if not any(0 <= (began - timestamp(t).replace(microsecond=0)).total_seconds() < 60 for t in triggers or []):
            continue
        for r in runs:
            if r["receipt"] in lines and any(line.endswith(" fund_preopen EXIT=0") for line in lines):
                linked.append(r)
    if len(linked) == 1 and len(triggers) == 1:
        status = linked[0]["outcome"]
    else:
        status = "AWAITING_RECEIPTS" if asof < deadline else "AUTOMATIC_CHECK_UNVERIFIED"
    return {"status": status, "cron_started_at": triggers, "runs": runs,
            "scheduled_receipts": [r["sha256"] for r in linked]}


def read_cohort(root, path, policy, signal, day, asof):
    rec = read_capture(path, policy)
    source = rec["source"]
    deadline = cutoff(signal)
    published = timestamp(rec["captured_at"])
    completed = max(modified(p) for p in (path, path.parent / "scores.parquet", path.parent))
    if (rec["track"] != "PREOPEN_RESEARCH" or rec["signal"] != str(signal)
            or timestamp(rec["deadline"]) != deadline or max(completed, published) >= deadline):
        raise ValueError("Fund cohort missed its scheduled publication window or identity checks")
    if max(completed, published) > asof:
        return None
    if str(day) == "2026-11-30" and rec["scores_sha256"] != FIRST_SCORES[source]:
        raise ValueError("First-week opening score file differs from frozen P6.6 evidence")
    snap = Path(rec["snapshot"]).resolve()
    if not snap.is_relative_to((root / "fund" / str(signal)).resolve()) or hash_file(snap) != rec["snapshot_sha256"]:
        raise ValueError("Published fund snapshot reference differs from archive")
    raw = verified(snap)
    files = [snap, *(snap.parent / (name + ".parquet") for name in SOURCES)]
    if (not snapshot_visible(raw, signal, deadline, published) or max(map(modified, files)) > published
            or any(raw[k] != rec[k] for k in ("snapshot_at", "files_ready_at"))):
        raise ValueError("Fund snapshot unavailable at publication")
    frame = parquet_read(path.parent / "scores.parquet")
    if (len(frame) != rec["pool_size"] or frame.stock_code.isna().any() or frame.stock_code.duplicated().any()
            or score_summary(frame, source) != rec["factors"]):
        raise ValueError("Duplicate stock or inconsistent published fund ranking")
    return rec, {"manifest_sha256": hash_file(path), "scores_sha256": rec["scores_sha256"],
                 "snapshot_sha256": rec["snapshot_sha256"], "snapshot_at": rec["snapshot_at"],
                 "files_ready_at": rec["files_ready_at"], "published_at": rec["captured_at"],
                 "ranking_completed_at": completed.isoformat(), "deadline": deadline.isoformat(),
                 "pool_size": len(frame), "raw_rows": raw["sources"][source]["rows"],
                 "event_rows": raw["sources"]["stock_signal_event"]["rows"], "duplicate_stock_keys": 0}


def collect(root, days, asof):
    root = Path(root).resolve()
    if asof.tzinfo is None:
        raise ValueError("Expected a timezone-aware observation time")
    asof = asof.astimezone(CHINA)
    out = root / "p66/fund"
    policy = hash_file(out / "policy.json")
    evaluations, reference = latest_evaluation(out, asof, policy)
    entries, rows = {}, []
    for entry in days:
        day = date.fromisoformat(entry)
        signal = previous_signal(day)
        if signal is None or next_session(signal) != day:
            raise ValueError("Expected a confirmed opening session")
        sources = {}
        for source in FUNDS:
            path = out / "predictions" / entry / source / "manifest.json"
            cohort = read_cohort(root, path, policy, signal, day, asof) if path.is_file() else None
            if cohort is None:
                state = "AWAITING_PUBLICATION" if asof < cutoff(signal) else "NO_PUBLISHED_RANKING"
                sources[source] = {"status": state}
                continue
            rec, info = cohort
            sample = evaluations.get((entry, source))
            exit_day = next_session(day, 5)
            due = exit_day and asof >= datetime.combine(exit_day, time(18), CHINA)
            if sample and (sample["capture_sha256"] != info["manifest_sha256"] or sample["signal"] != str(signal)
                           or sample["exit"] != (str(exit_day) if exit_day else None)):
                raise ValueError("Mismatched fund evaluation ancestry or holding window")
            window = sample["window_status"] if sample else "EVALUATION_UNAVAILABLE"
            if due and (not sample or window == "LABEL_PENDING"):
                window = "AWAITING_MATURE_EVALUATION"
            if not due and window == "READY":
                raise ValueError("Future fund outcome in archived evaluation")
            detail = {}
            for name, spec in rec["factors"].items():
                value = fund_metrics(sample["evaluation"][name], spec, window) if sample else {}
                state = "SOURCE_FIELD_UNAVAILABLE" if spec["unavailable_field"] else value.get("status", window)
                metrics = value.get("metrics") or {}
                row = dict(entry=entry, source=source, factor=name, status=state, **info,
                           exit=str(exit_day) if exit_day else None, scored=spec["scored"],
                           score_coverage=spec["coverage"], abstained=spec["abstained"],
                           top10=",".join(spec["top10"]), top20=",".join(spec["top20"]),
                           pending_labels=spec["scored"] if not due else None,
                           label_coverage=value.get("label_coverage"), rank_ic=metrics.get("rank_ic"),
                           equal_weight_return=metrics.get("equal_weight_return"))
                for k in ("10", "20"):
                    top = metrics.get("top", {}).get(k, {})
                    row["top" + k + "_mean"] = top.get("mean")
                    row["top" + k + "_excess"] = top.get("excess")
                    row["top" + k + "_over_ma20"] = value.get("paired_top_k_excess_over_ma20", {}).get(k)
                    for bp, net in top.get("net_excess_by_per_side_bps", {}).items():
                        row[f"top{k}_net_excess_{bp}bp_per_side"] = net
                rows.append(row)
                detail[name] = value
            sources[source] = info | {"status": "PUBLISHED", "window_status": window, "evaluation": detail}
        hashes = {name: info["manifest_sha256"] for name, info in sources.items() if "manifest_sha256" in info}
        entries[entry] = {"signal": str(signal), "sources": sources, "preopen": preopen(root, day, asof, hashes)}
    return {"policy_sha256": policy, "evaluation": reference, "entries": entries, "rows": rows}
