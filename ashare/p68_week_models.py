"""Summarize frozen forecasts by signal date, using maturity evidence available at report time."""
from collections import defaultdict
from datetime import date
import math
from pathlib import Path
from statistics import mean

import numpy as np

from .p4_action_pipeline import read_json
from .p4_subset_inputs import hash_file, parquet_read
from .p55_daily import is_timely, parse_clock
from .p55_mature import GROUPS
from .p55_panel import dependencies
from .p55_reports import LABEL_REPORT, artifact, ranked_daily
from .p58_group_c import contract
from .p58_group_c_report import load_cohorts
from .p66_calendar import next_session
from .p66_daily_report import METHODS, evaluation
from .p67_research_acceptance import REVIEW, enhanced


COLUMNS = ("model", "scope", "support_group", "timely_capture_days", "scored_days",
           "evaluated_capture_days", "mature_label_days", "rank_ic_days", "full_top20_days",
           "joint_days", "predictions", "candidates", "prediction_coverage", "mature_predictions",
           "mature_labels", "label_coverage", "mean_rank_ic", "top10_net_excess", "top20_net_excess",
           "equal_weight_net_excess", "excluded_maturity_windows")
ARM = ("factors18", "group_c")
PATCH_LAST_DAY = "2026-12-07"


def reports_asof(root, days, asof):
    """Keep the most recent visible immutable revision for each relevant formal day."""
    result = {}
    by_day = sorted((root/"p66/daily/revisions").glob("????-??-??"), reverse=True)
    for folder in by_day:
        if folder.name > asof.date().isoformat():
            continue
        # Only the most recent follow-up and pre-week report are required.
        if folder.name > days[-1] and folder.name != REVIEW and any(d > days[-1] for d in result):
            continue
        for path in sorted(folder.glob("*/report_files.json"), reverse=True):
            digest = read_json(path)["daily_research.json"]
            source = artifact(path.parent, "daily_research.json", digest)
            report = read_json(source)
            stamp = parse_clock(report["generated_at"])
            if stamp <= asof:
                if report["market"]["date"] != folder.name or folder.name > stamp.date().isoformat():
                    raise ValueError("Weekly input has an inconsistent formal date")
                result[folder.name] = report | {"weekly_source":{"path":str(source),"sha256":digest}}
                break
        if folder.name in result and folder.name < days[0]:
            break
    return result


def audited_table(report, filename, table):
    parent = next((Path(p) for p in report["source_files"] if Path(p).name == filename), None)
    if parent is None:
        return {}, [], None
    artifact(parent.parent, parent.name, report["source_files"][str(parent)]["sha256"])
    audit, rows = evaluation(parent, table, {}, report["market"]["date"])
    if parse_clock(audit["evaluated_at"]) > parse_clock(report["generated_at"]):
        raise ValueError("Daily report references a future evaluation")
    return audit, rows, parent


def group_support(root, days, seven, six, parent, rows):
    """Use C's frozen label join and metric calculation for its own support buckets."""
    all_rows = [r for r in rows if r["lane"] == "group_c" and r["scope"] == "OWN"
                and r["track"] == "PROSPECTIVE" and r["day"] in days]
    if not all_rows:
        return []
    out = root/"group_c"
    policy_sha = hash_file(out/"policy.json")
    if policy_sha != seven["c_policy_sha256"]:
        raise ValueError("Unexpected group C evaluation policy")
    labels = parquet_read(artifact(parent.parent, LABEL_REPORT, six["files"][LABEL_REPORT]))
    panel = parent.parents[2]
    legacy = root.parents[1]/"ashare_p5_next/pnext.bT5Erw/ledger"
    audited = {item["sha256"] for item in six["input_manifests"]}
    grouped = []
    for row in all_rows:
        folder = out/"timely"/row["day"]
        rec, cohorts, _ = load_cohorts(folder, read_json(out/"policy.json"), policy_sha, panel, legacy, labels, audited)
        if rec["track"] != "PROSPECTIVE" or not any(
                r["sha256"] == hash_file(folder/"manifest.json") for r in seven["captures"] if r["day"] == row["day"]):
            raise ValueError("Group C support groups lack a prospective evaluation parent")
        frame = cohorts["group_c"]
        for group in GROUPS[1:]:
            metrics = ranked_daily(frame.loc[frame.support_group.eq(group)], frame, False, {})
            grouped.append(row | metrics | {"support_group":group, "candidates":None})
    return grouped


def real(value):
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite archived research metric")
    return number


def count_ratio(numerator, denominator):
    return numerator/denominator if denominator else None


def row_count(value):
    n = real(value)
    if n is None or n < 0 or not n.is_integer():
        raise ValueError("Invalid archived stock count")
    return int(n)


def average(rows, key):
    numbers = [v for r in rows if (v := real(r[key])) is not None]
    return mean(numbers) if numbers else None


def rollup(name, scope, group, signals, rows, calendar):
    captured = [r for r in rows if str(r["formal"]) == "True" and str(r["captured"]) == "True"]
    if len({r["day"] for r in captured}) != len(captured):
        raise ValueError("Duplicate version or forecast metrics for one signal date")
    due = [r for r in captured if str(r["signal_matured"]) == "True"]
    gaps = calendar.get("missing_formal", []) + calendar.get("calendar_unconfirmed", [])
    mature = [r for r in due if calendar.get("status") == "CURRENT"
              and r["exit_date"] == str(next_session(date.fromisoformat(r["day"]), 6))
              and not any(r["day"] <= d <= r["exit_date"] for d in gaps)]
    candidates = sum(row_count(r["candidates"]) for r in captured if r.get("candidates") not in (None,""))
    predictions = sum(row_count(r["predictions"]) for r in captured)
    matured = sum(row_count(r["predictions"]) for r in mature)
    labels = sum(row_count(r["labels"]) for r in mature)
    return {
        "model":name, "scope":scope, "support_group":group, "timely_capture_days":len(signals),
        "scored_days":sum(row_count(r["predictions"]) > 0 for r in captured),
        "evaluated_capture_days":len(captured), "mature_label_days":sum(row_count(r["labels"]) > 0 for r in mature),
        "rank_ic_days":sum(real(r["rank_ic"]) is not None for r in mature),
        "full_top20_days":sum(str(r["top20_full"]) == "True" for r in mature),
        "joint_days":sum(str(r["top20_full"]) == "True" and real(r["rank_ic"]) is not None for r in mature),
        "predictions":predictions if captured else None, "candidates":candidates if group == "ALL" and captured else None,
        "prediction_coverage":count_ratio(predictions, candidates), "mature_predictions":matured,
        "mature_labels":labels, "label_coverage":count_ratio(labels, matured),
        "mean_rank_ic":average(mature, "rank_ic"), "top10_net_excess":average(mature, "top10_net_excess"),
        "top20_net_excess":average(mature, "top20_net_excess"), "equal_weight_net_excess":average(mature, "portfolio_net_excess"),
        "excluded_maturity_windows":len(due) - len(mature)}


def recovery(root, report):
    day = report["market"]["date"]
    check = enhanced(root, report)
    for lane in ARM:
        model = report["models"][lane]
        if not model.get("predictions") or model.get("track") != "PROSPECTIVE":
            continue
        source = Path(model["source"])
        artifact(source.parent, source.name, report["source_files"][str(source)]["sha256"])
        rec = read_json(source)
        start = parse_clock(rec.get("capture_started_at") or rec["started_at"])
        finish = parse_clock(rec["committed_at"])
        if not (source.parent.name == day and rec["formal_session"] and rec["prospective_eligible"]
                and rec["capture_kind"] == "TIMELY" and not rec["uses_future_labels"]
                and finish.date().isoformat() == day and is_timely(None, start, finish)):
            raise ValueError("Enhanced scores lack a timely formal-market parent")
        panel = root.parents[1]/"ashare_p5_follow/pfollow.yFSC8U/panel"
        previous = root.parents[1]/"ashare_p5_next/pnext.bT5Erw"
        paired = previous/"paired18"
        ref = read_json(source.parents[2]/"policy.json")
        if hash_file(source.parents[2]/"policy.json") != rec["policy_sha256"]:
            raise ValueError("Forecast policy differs from archived policy")
        if lane == "factors18":
            meta, deps = dependencies(previous/"stable_models/factors18", paired)
            if deps != ref["dependencies"]:
                raise ValueError("Enhanced weights or input metadata changed")
        else:
            meta, deps = contract(panel.parent/"ablation/models/group_c", paired, panel)
            if deps != {k:v for k,v in ref.items() if k != "frozen_at"}:
                raise ValueError("Group C frozen input contract changed")
        preflight = paired/"transformer/transformer_preflight.json"
        scaler = read_json(preflight)["scaler"]
        path = artifact(preflight.parent, scaler["file"], scaler["sha256"])
        with np.load(path, allow_pickle=False) as arrays:
            if scaler["fit_fold"] != "train" or any(not np.array_equal(arrays[k], meta[k]) for k in ("mean","scale")):
                raise ValueError("Model normalization differs from frozen training scaler")
        spec = rec["models"][lane]
        frame = parquet_read(artifact(source.parent, spec["predictions_file"], model["predictions_sha256"]))
        if (meta["weights_sha256"] != model["model_sha256"] or spec["weights_sha256"] != model["model_sha256"]
                or len(frame) != model["predictions"] or not np.isfinite(frame.score.to_numpy(float)).all()
                or not frame.model_sha256.eq(model["model_sha256"]).all()):
            raise ValueError("Enhanced prediction count, score or weight mismatch")
        check.setdefault("verified_predictions", {})[lane] = {
            "predictions":len(frame), "committed_at":finish.isoformat(), "finite_scores":True,
            "weights_sha256":meta["weights_sha256"], "normalizer_sha256":scaler["sha256"],
            "forecast_sha256":model["predictions_sha256"]}
    return check


def patch_expiry(root, asof):
    patch = root/"p65/quote-patch-daily/runs"
    late = sorted(p.parent.name for p in patch.glob("????-??-??/enhanced_audit.json")
                  if PATCH_LAST_DAY < p.parent.name <= asof.date().isoformat()
                  and parse_clock(read_json(p)["observed_at"]) <= asof)
    finished, attempts = [], []
    for path in sorted((root/"schedule-logs").glob("????-??-??/post.*.log")):
        if not PATCH_LAST_DAY < path.parent.name <= asof.date().isoformat():
            continue
        for line in path.read_text(errors="replace").splitlines():
            parts = line.split()
            if (len(parts) != 3 or parts[1:] not in (["post","EXIT=0"], ["quote_patch_diagnostic","START"])
                    or parse_clock(parts[0]) > asof):
                continue
            (finished if parts[1] == "post" else attempts).append(str(path))
    if late or attempts:
        status = "OUTSIDE_FROZEN_WINDOW"
    elif finished:
        status = "NO_PATCH_ATTEMPT_IN_COMPLETED_POST_RUNS"
    else:
        status = "AWAITING_FIRST_COMPLETED_POST_EXPIRY_RUN"
    return {"last_permitted_session":PATCH_LAST_DAY, "status":status, "outside_window":late,
            "post_expiry_attempt_logs":attempts, "completed_post_runs_observed":len(finished)}


def collect(root, days, asof):
    days = sorted(set(days))
    asof = parse_clock(asof.isoformat())
    reports = reports_asof(root, days, asof)
    latest_day = max(reports, default=None)
    latest = reports.get(latest_day, {})
    prior_day = next((d for d in reports if d < days[0]), None)
    prior = reports.get(prior_day, {})
    signals, counts = {}, defaultdict(dict)
    for day in days:
        if day not in reports:
            state = ("FUTURE" if day > asof.date().isoformat() else "WAITING_DAILY_ARCHIVE"
                     if day == asof.date().isoformat() else "MISSING_DAILY_ARCHIVE")
            signals[day] = {"status":state}
            continue
        dossier = reports[day]
        signals[day] = {"status":"FORMAL_ARCHIVED", "models":{}, "generated_at":dossier["generated_at"]}
        for lane, model in dossier["models"].items():
            count = model.get("predictions")
            if model.get("track") == "PROSPECTIVE" and model.get("formal") and model.get("day") == day:
                counts[lane][day] = count
            signals[day]["models"][lane] = {k:model.get(k) for k in (
                "status","track","predictions","candidates","model_sha256","predictions_sha256","committed_at")}
    six, own, parent = audited_table(latest, "panel_report_audit.json", "cumulative.csv") if latest else ({}, [], None)
    seven, common, seven_path = audited_table(latest, "comparison.json", "daily_comparison.csv") if latest else ({}, [], None)
    if seven and (not parent or seven["six_method_audit_sha256"] != hash_file(parent)):
        raise ValueError("Seven-method and six-method evaluation versions differ")
    selected = [r for r in own if r["scope"] == "OWN"]
    selected.extend(r for r in common if r["scope"] == "COMMON7" or r["lane"] == "group_c")
    selected.extend(group_support(root, days, seven, six, parent, common))
    grouped = defaultdict(list)
    for row in selected:
        lane, day = row["lane"], row["day"]
        if day in days and row["track"] == "PROSPECTIVE" and day in counts[lane]:
            model = signals[day]["models"][lane]
            if row["model_sha256"] != model["model_sha256"]:
                raise ValueError("Weekly evaluation and daily forecast weights disagree")
            grouped[lane, row["scope"], row["support_group"]].append(row)
    calendar = latest.get("calendar", {})
    rows = [rollup(lane, scope, group, counts[lane], grouped[lane,scope,group], calendar)
            for lane in METHODS for scope in ("OWN","COMMON7") for group in (GROUPS if scope == "OWN" else ("ALL",))]
    observed = sorted(set(days) & reports.keys())
    recovery_days = sorted(set(observed) | ({latest_day, REVIEW} & reports.keys()))
    return {"rows":rows, "signals":signals, "period_counts":{"formal_archive_days":len(observed),
            "planned_days":len(days)}, "evaluation_through":latest_day, "evaluation_asof":latest.get("evaluation_asof"),
            "baseline":{"date":prior_day, "counts":{k:r.get("predictions") for k,r in prior.get("models",{}).items()},
                        "cumulative_evaluation":prior.get("evaluation",{})},
            "enhanced":{d:recovery(root,reports[d]) for d in recovery_days},
            "patch":patch_expiry(root, asof),
            "asof_cumulative_evaluation":latest.get("evaluation",{}), "research_cost_bps_per_side":
                (latest.get("rules") or {}).get("research_cost_bps_per_side"), "ability_auto_approved":False,
            "daily_sources":{d:rec.get("weekly_source") for d,rec in reports.items()},
            "evaluation_sources":{str(p):latest["source_files"][str(p)]["sha256"] for p in (parent, seven_path) if p}}
