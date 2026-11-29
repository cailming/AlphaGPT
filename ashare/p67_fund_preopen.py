"""08:40 contingency for the two existing frozen P6.6 fund ranking sources."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from . import p58_fund_snapshot as snapshots
from . import p66_fund_research as scores
from .daily import AShareDailyLoader
from .p4_action_pipeline import atomic_json, exclusive
from .p4_subset_inputs import hash_file
from .p55_daily import now_shanghai
from .p55_reports import timestamp
from .p66_calendar import planned_open

ABSTAIN = "ABSTAINED"


def archived(out, day, target, policy, now):
    results = {}
    deadline = scores.cutoff(day)
    for source in scores.FUNDS:
        path = out/"predictions"/str(target)/source/"manifest.json"
        if not path.is_file():
            continue
        rec = scores.read_capture(path, policy)
        published = timestamp(rec["captured_at"])
        # Preserve the manifest even when the archived cohort had no usable factor.
        if (timestamp(rec["deadline"]) != deadline or rec["signal"] != str(day)
                or rec["entry"] != str(target) or rec["track"] != "PREOPEN_RESEARCH"
                or not timestamp(rec["snapshot_at"]) <= timestamp(rec["files_ready_at"]) <= published <= now):
            raise ValueError("Published ranking has inconsistent observation or target lineage")
        completed = datetime.fromtimestamp(max(f.stat().st_mtime for f in
                            (path, path.parent/"scores.parquet",path.parent)), scores.CHINA)
        if completed >= deadline or completed > now:
            raise ValueError("Ranking file publication cannot be verified before the opening auction")
        count = rec["factors"]["total"]["scored"]
        results[source] = {"status": "PUBLISHED" if count else "PUBLISHED_ZERO_COVERAGE",
                           "scores":count,"manifest_sha256":hash_file(path),"captured_at":rec["captured_at"],
                           "snapshot_at":rec["snapshot_at"],"files_ready_at":rec["files_ready_at"],
                           "ranking_files_completed_at":completed.isoformat()}
    return results


def outcome(published, reason):
    lanes = {source:published.get(source, {"status":ABSTAIN,"reason":reason}) for source in scores.FUNDS}
    return {"status":"COMPLETE" if all(item["status"] == "PUBLISHED" for item in lanes.values()) else ABSTAIN,
            "sources":lanes}


def publish(root, out, panel, legacy, now, policy, clock):
    try:
        return scores.capture(out,root,panel,legacy,now,policy,clock=clock)
    except ValueError as exc:
        if str(exc) != "Factor publication crossed the target session cutoff":
            raise
        return {"status":"AUCTION_CUTOFF_PASSED"}


def inspect(root, panel, legacy, started, clock=now_shanghai):
    target = started.date()
    plan = planned_open(target)
    if plan is False:
        return {"status":"SCHEDULED_CLOSED"}
    if plan is None:
        return {"status":ABSTAIN,"reason":"EXCHANGE_SCHEDULE_UNCONFIRMED"}
    day = scores.previous_signal(target)
    deadline = scores.cutoff(day) if day is not None else None
    if deadline is None or deadline.date() != target:
        return {"status":ABSTAIN,"reason":"PREVIOUS_SESSION_UNCONFIRMED"}
    context = {"signal":str(day),"entry":str(target),"deadline":deadline.isoformat(),"snapshot_attempted":False}
    out = root/"p66/fund"
    if not (out/"policy.json").is_file():
        return context | outcome({}, "FROZEN_POLICY_MISSING")
    with exclusive(out):
        now = clock()
        policy = scores.freeze(out, now)
        context["policy_sha256"] = policy
        found = archived(out, day, target, policy, now)
        context["already_published"] = sorted(found)
        if len(found) == len(scores.FUNDS):
            return context | outcome(found, None)
        if now >= deadline:
            return context | outcome(found, "AUCTION_CUTOFF_PASSED")
        latest = sorted((panel/"timely").glob("????-??-??/manifest.json"))
        panel_ready = bool(latest and latest[-1].parent.name == str(day)
                           and (legacy/"timely"/str(day)/"manifest.json").is_file())
        # First let a delayed evening snapshot qualify under the original publication rules.
        if panel_ready:
            context["archive_attempt"] = publish(root,out,panel,legacy,now,policy,clock)
            found = archived(out, day, target, policy, clock())
            if len(found) == len(scores.FUNDS):
                return context | outcome(found, None)
        if clock() >= deadline:
            return context | outcome(found, "AUCTION_CUTOFF_PASSED")
        context["snapshot_attempted"] = True
        try:
            observation = snapshots.capture(AShareDailyLoader().engine, root/"fund","preopen",clock=clock)
        except ValueError as exc:
            if str(exc) != "No verified latest formal session before the scheduled opening auction":
                raise
            return context | outcome(found, "LATEST_FORMAL_SESSION_OR_PREOPEN_TIME_UNCONFIRMED")
        context["snapshot"] = observation
        now = clock()
        if now >= deadline:
            return context | outcome(found, "SNAPSHOT_MISSED_AUCTION_CUTOFF")
        if not observation.get("manifest"):
            return context | outcome(found,"PREOPEN_SNAPSHOT_UNAVAILABLE")
        manifest = Path(observation["manifest"])
        rec = snapshots.verified(manifest)
        if (rec["phase"] != "preopen" or not scores.snapshot_visible(rec, day, deadline, now)
                or rec["target_session"] != str(target)):
            return context | outcome(found, "SNAPSHOT_TIME_OR_TARGET_UNVERIFIED")
        context["snapshot_sha256"] = hash_file(manifest)
        if not panel_ready:
            return context | outcome(found, "PREVIOUS_FORMAL_SESSION_PANEL_MISSING")
        context["preopen_attempt"] = publish(root,out,panel,legacy,now,policy,clock)
        found = archived(out, day, target, policy, clock())
        reason = ("AUCTION_CUTOFF_PASSED" if clock() >= deadline
                  else "NO_ELIGIBLE_SOURCE_ROWS_BEFORE_AUCTION")
        return context | outcome(found, reason)


def run(root, panel, legacy):
    started = now_shanghai()
    result = {}
    try:
        result = inspect(root, panel, legacy, started)
    except Exception as exc:
        result = {"status":"ERROR","reason":type(exc).__name__}
        # Whitelist lineage and timing messages; avoid logging connection URLs.
        if isinstance(exc, ValueError):
            result["detail"] = str(exc)
        raise
    finally:
        folder = root/"p67/preopen"/str(started.date())
        with exclusive(folder):
            path = folder/(started.strftime("%H%M%S.%f")+".json")
            atomic_json(path, result | {"started_at":started.isoformat(),"finished_at":now_shanghai().isoformat()})
        print(path)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root","panel","legacy"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    run(args.root,args.panel,args.legacy)
