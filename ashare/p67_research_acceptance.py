"""Read the frozen first fund cohort and monitor unpatched enhanced-model recovery."""
import argparse
from datetime import date
from pathlib import Path

from .p4_action_pipeline import atomic_json, exclusive, read_json
from .p4_subset_inputs import hash_file
from .p55_daily import now_shanghai, parse_clock
from .p55_mature import MIN_LABEL_COVERAGE
from .p55_reports import artifact
from .p58_fund_snapshot import sha
from .p66_calendar import next_session
from .p66_fund_research import FUNDS, read_capture
from .p6_portfolio_run import usable_signal

FIRST_ENTRY = "2026-11-30"
REVIEW = "2026-12-07"


def fund_metrics(values, spec, window_status):
    own = values["factor"]
    if spec.get("unavailable_field"):
        state = "SOURCE_FIELD_UNAVAILABLE"
    elif window_status != "READY":
        state = window_status
    elif not own["eligible"] or (own["label_coverage"] or 0) < MIN_LABEL_COVERAGE:
        state = "INSUFFICIENT_LABELS_OR_SCORES"
    else:
        state = "INITIAL_DIAGNOSTIC"
    paired = {}
    for k in ("10","20"):
        factor = values["paired_factor"]["top"][k]["mean"]
        ma20 = values["paired_ma20"]["top"][k]["mean"]
        paired[k] = factor-ma20 if state == "INITIAL_DIAGNOSTIC" and None not in (factor,ma20) else None
    return {"status":state, "scored":spec["scored"], "label_coverage":own["label_coverage"],
            "metrics":own if state == "INITIAL_DIAGNOSTIC" else None,
            "paired_ma20":values["paired_ma20"] if state == "INITIAL_DIAGNOSTIC" else None,
            "paired_top_k_excess_over_ma20":paired}


def cohort_window(sample, calendar, market_day, formal_through):
    exit_day = sample["exit"]
    gaps = [day for day in calendar.get("missing_formal", [])
            if sample["signal"] <= day <= (exit_day or market_day)]
    if gaps:
        return "MISSING_PLANNED_FORMAL_SESSION", gaps
    if exit_day and market_day >= exit_day:
        if not formal_through or formal_through < exit_day:
            return "EVALUATION_BEHIND_EXIT", []
        if calendar.get("status") != "CURRENT":
            return "CALENDAR_REVIEW_PENDING", []
    return sample["window_status"], []


def fund_first(root, daily):
    directory = root/"p66/fund"
    ref = daily["fund_factor_research"].get("evaluation")
    if not ref:
        return {"status":"EVALUATION_ARCHIVE_MISSING"}
    path = Path(ref).resolve()
    if path.parent != (directory/"evaluations").resolve():
        raise ValueError("Unexpected evaluation source")
    report = read_json(path/"report.json")
    lineage = {k:v for k,v in report.items() if k not in ("evaluated_at","policy_sha256","label_file_sha256")}
    policy_sha = hash_file(directory/"policy.json")
    if sha(lineage) != path.name or report["policy_sha256"] != policy_sha:
        raise ValueError("Fund evaluation lineage or policy differs")
    artifact(path,"labels.parquet",report["label_file_sha256"])
    sources = {}
    for sample in report["reports"]:
        if sample["entry"] != FIRST_ENTRY:
            continue
        source = sample["source"]
        if source not in FUNDS or source in sources:
            raise ValueError("Duplicate or unknown first-cohort source")
        manifest = directory/"predictions"/FIRST_ENTRY/source/"manifest.json"
        saved = read_capture(manifest,policy_sha)
        if hash_file(manifest) != sample["capture_sha256"] or sample["signal"] != saved["signal"]:
            raise ValueError("Fund evaluation does not refer to the original score list")
        status, gaps = cohort_window(sample, daily["calendar"], daily["market"]["date"], report["formal_through"])
        sources[source] = {"signal":sample["signal"], "exit":sample["exit"], "entry":FIRST_ENTRY,
            "window_status":status, "capture_sha256":sample["capture_sha256"], "affected_sessions":gaps,
            "factors":{k:fund_metrics(values,saved["factors"][k],status) for k,values in sample["evaluation"].items()}}
    return {"evaluation_sha256":hash_file(path/"report.json"), "formal_through":report["formal_through"],
            "sources":sources,"missing_sources":sorted(set(FUNDS)-sources.keys()),"first_date_only":True}


def recovery_state(day, expected, missing, counts):
    if any(n is None for n in counts):
        return "CAPTURE_MISSING"
    if all(n > 0 for n in counts):
        return "TIMELY_SCORES_OBSERVED" if not missing else "INPUT_COUNTS_REQUIRE_REVIEW"
    if day >= max(REVIEW, expected or REVIEW):
        return "DUE_REVIEW_ZERO_OR_PARTIAL"
    return "WAITING_FOR_CLEAN_WINDOW"


def enhanced(root, daily):
    day = daily["market"]["date"]
    cal = daily["calendar"]
    window = cal.get("enhanced_recovery", {})
    digest = window.get("monitor_sha256")
    monitors = sorted((root/"monitor").glob("????-??-??/*/status.json"), reverse=True)
    path = next((p for p in monitors if hash_file(p) == digest), None) if digest else None
    if path is None or window.get("formal_through") != day:
        return {"status":"BREADTH_MONITOR_MISSING_OR_STALE"}
    formal = read_json(path)["formal"]
    pair = next((r for r in formal["pair_support"] if r["trade_date"] == day), None)
    if pair is None or formal["minimum_pair_share"] != .70:
        raise ValueError("Unexpected frozen market coverage rule")
    lanes = {}
    for name in ("factors18","group_c"):
        model = daily["models"][name]
        timely = model.get("track") == "PROSPECTIVE" and model.get("day") == day
        n = model.get("predictions") if timely else None
        eligible = {}
        for track,folder in (("strict",root/"portfolio"),("exploratory",root/"p66/exploratory")):
            policy = read_json(folder/"policy.json")
            eligible[track] = bool(n and name in policy["lanes"] and
                usable_signal(day,model["committed_at"],parse_clock(policy["frozen_at"])))
        lanes[name] = {"timely_prospective_scores":n, "predictions_sha256":model.get("predictions_sha256"),
                       "eligible_for_next_session_accounts":eligible,"review":daily["evaluation"][name]["own"]["calendar_review"]}
    expected = window.get("earliest_clean_signal_if_future_pairs_pass")
    missing = formal["missing_20d_feature_dates"]
    grace = next_session(date.fromisoformat(day))
    status = recovery_state(day, expected, missing, [x["timely_prospective_scores"] for x in lanes.values()])
    if cal["status"] != "CURRENT" or window["status"] != "OBSERVED":
        status = "CALENDAR_OR_BREADTH_REQUIRES_REVIEW"
    return {"status":status,"current_pair":pair,"minimum_pair_share":.70,
            "missing_market_20d_dates_in_sequence16":missing,
            "eligible_20d_inputs_in_sequence":formal["valid_20d_sessions_in_last_sequence"],
            "expected_if_coverage_holds":expected,"next_planned_account_day":str(grace) if grace else None,
            "models":lanes,"monitor_sha256":digest,"calendar_missing_formal":cal["missing_formal"],
            "calendar_unconfirmed":cal["calendar_unconfirmed"]}


def run(root):
    # Pin the daily-report revision once in case its latest symlink moves.
    folder = (root/"p66/daily/latest").resolve(strict=True)
    path = artifact(folder,"daily_research.json",read_json(folder/"report_files.json")["daily_research.json"])
    daily = read_json(path)
    day = daily["market"]["date"]
    values = {"formal_date":day,"daily_sha256":hash_file(path),"first_fund_cohort":fund_first(root,daily),
              "enhanced":enhanced(root,daily),"ability_auto_approved":False}
    out = root/"p67/research"/day
    with exclusive(out):
        dest = out/(sha(values)+".json")
        if dest.exists():
            prior = read_json(dest)
            if {k:v for k,v in prior.items() if k != "observed_at"} != values:
                raise ValueError("Research acceptance archive changed")
        else:
            atomic_json(dest,values | {"observed_at":now_shanghai().isoformat()})
    print(dest)
    return dest


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    run(cli.parse_args().root)
