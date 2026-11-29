"""Inspect real forward account archives; never advance either portfolio."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
from datetime import date
import hashlib
import json
from pathlib import Path

from . import p6_portfolio_run as frozen
from . import p66_first_open as first
from .p4_action_pipeline import atomic_json, exclusive, read_json
from .p4_subset_inputs import hash_file
from .p55_daily import now_shanghai, parse_clock
from .p6_portfolio_reconcile import reconcile, require, table
from .p66_calendar import next_session


def check_attempts(key, prep, prior, inputs, target, actual, rejections):
    ranking = prep["ordered_candidate_codes"]
    # Reproduce ordered attempts on the already-archived bars, including skipped and refused buys.
    _, _, _, buys, refused = frozen.step(prior, day=target, prior_day=first.SIGNAL, ranked=ranking,
        bars=inputs["bars"], strategy=prep["strategy"], config=frozen.CONFIG, actions=inputs["actions"],
        benchmark_return=inputs["benchmark_daily_return"])
    require([r["stock_code"] for r in buys] == [r["stock_code"] for r in actual["buys"]],
            f"{key}: archived purchases differ from feasible rank order")
    reasons = [(r["stock_code"],r["side"],r["reason"]) for r in rejections]
    require(reasons == [(r["stock_code"],r["side"],r["reason"]) for r in refused],
            f"{key}: rejection sequence differs from frozen opening evidence")
    if ranking:
        require(buys or refused, f"{key}: no attempt from available ranking")
    else:
        require(not buys and not refused and actual["positions"] == 0 and actual["closing_cash"] == prep["opening_cash"],
                f"{key}: zero-signal account did not stay in cash")
    return reasons


def strict_audit(root, legacy, panel, now):
    source = root/"p66/first-open"
    plan_path = source/"first_open_plan.json"
    plan = read_json(plan_path)
    require(plan["track"] == "PRE_OPEN_PLAN_ONLY", "Missing initial prospective preparation")
    result = first.run(root, legacy, panel)
    target = plan["target_planned_session"]
    forward = root/"portfolio/forward"
    day = forward/target
    checked = reconcile(forward)
    accounts = plan["accounts"]
    signed = sum(bool(p["ordered_candidate_codes"]) for p in accounts.values())
    require(len(accounts) == 18 and signed == 12, "Initial roster differs from 11/27 verified plan")
    common = {"plan_sha256":hash_file(plan_path),"expected_trade_day":target,"signal_day":first.SIGNAL,
              "planned_accounts":signed,"expected_cash_only_accounts":len(accounts)-signed,"reconciliation":checked}
    if not day.is_dir():
        require(not (source/"first_open_settlement_review.json").exists(), "Settlement review has no account day")
        late = result["settlement"] == "TARGET_ACCOUNT_DAY_MISSING" or checked["last"] > target
        return common | {"state":"ALERT" if late else "WAITING", "status":result["settlement"]}
    require(target <= now.date().isoformat(), "First settlement claims a future day")
    review_path = Path(result["settlement"])
    review = read_json(review_path)
    require(review["account_summary_sha256"] == hash_file(day/"portfolio_summary.json"), "First review ancestry mismatch")
    prior = read_json(forward/first.SIGNAL/"checkpoint.json")["accounts"]
    inputs = read_json(day/"inputs.json")
    rejections = table(day,"rejections")
    summary = {}
    for key, prep in accounts.items():
        actual = review["accounts"][key]
        reasons = check_attempts(key, prep, prior[key], inputs, target, actual, rejections[key])
        summary[key] = {k:actual[k] for k in ("positions","closing_cash","nav","indicative_nav","valuation_status",
                                              "trade_count","rejections","cumulative_fees")}
        summary[key]["gross_buys"] = round(sum(float(t["gross"]) for t in actual["buys"]),2)
        summary[key]["reasons"] = dict(Counter(r[2] for r in reasons))
    return common | {"state":"NORMAL","status":"FIRST_SESSION_RECONCILED","accounts":summary,
                     "settlement_review":str(review_path),"review_sha256":hash_file(review_path),
                     "settlement_summary_sha256":review["account_summary_sha256"]}


def check_exposure(previous, state, trades, rejects, open_blocked, risk, metrics):
    released = risk["opening_released_by_subsequent_coverage"]
    require(all(c in previous["unknown_claims"] for c in released), "Released claim not in prior inventory")
    affected = {c["stock_code"] for c in previous["unknown_claims"] if c not in released}
    blocked = affected | set(open_blocked)
    require(all(r["stock_code"] not in blocked for r in trades), "Quarantined stock traded")
    require(all(r["reason"] != "UNCONFIRMED_ACCOUNT_ECONOMICS" for r in rejects),
            "Outstanding claim blocked the entire exploratory account")
    require(state["unknown_claims"] == risk["claims"], "Risk file differs from account claims")
    if state["unknown_claims"] or risk["new_buyer_valuation_watch"] or risk["stale_close_marks"]:
        require(metrics["nav"] is None and metrics["indicative_nav"] is not None, "Unknown economics published a strict NAV")
    return len(trades) if affected else 0


def retry_observation(root, day, terminal):
    # Use only existing successful scheduler execution, not the invocation under way.
    for path in sorted((root/"schedule-logs"/day).glob("post.*.log")):
        active, matched = False, False
        for line in path.read_text(errors="replace").splitlines():
            if line.endswith(" exploratory_accounts START"):
                active, matched = True, False
            elif active and " exploratory_accounts EXIT=" in line:
                if matched and line.endswith("EXIT=0"):
                    return {"status":"OBSERVED_UNCHANGED_CHECKPOINT","log":str(path)}
                active = False
            elif active and line.startswith("{") and "latest_summary_sha256" in line:
                try:
                    row = ast.literal_eval(line)
                except (ValueError,SyntaxError):
                    continue
                matched = (row.get("track") == "forward" and row.get("new_days") == []
                           and row.get("last_day") == day and row.get("latest_summary_sha256") == terminal)
    return {"status":"AWAITING_OBSERVED_REPEAT"}


def exploratory_audit(root, legacy, panel, now):
    source = root/"p66/exploratory"
    policy = read_json(source/"policy.json")
    policy_sha = hash_file(source/"policy.json")
    require(not policy["diagnostic_only"] and policy["strict_policy_sha256"] == hash_file(root/"portfolio/policy.json"),
            "Unexpected exploratory forward policy")
    cutoff = parse_clock(policy["frozen_at"])
    forward = source/"forward"
    days = sorted(p for p in forward.glob("????-??-??") if p.is_dir())
    lists = frozen.archived_lists(panel,legacy,root/"group_c","forward",cutoff,now.date().isoformat())
    signals = sorted({d for (d,lane) in lists if lane in policy["lanes"]})
    base = {"policy_sha256":policy_sha, "frozen_at":policy["frozen_at"], "first_signal":signals[0] if signals else None,
            "reported_accounts":len(policy["lanes"])*len(policy["strategies"])}
    if not days:
        missing = bool(signals and now.date().isoformat() > signals[0])
        return base | {"state":"ALERT" if missing else "WAITING", "status":"EXPECTED_INITIAL_DAY_MISSING" if missing
                       else "AWAITING_INITIAL_ACCOUNT_DAY" if signals else "AWAITING_FIRST_POST_FREEZE_SIGNAL"}
    require(signals and signals[0] == days[0].name, "Exploratory ledger starts outside frozen signal eligibility")
    checked = reconcile(forward)
    prior, previous_day = {}, None
    first_fill = None
    stats = Counter({"trades_while_other_symbols_quarantined":0,
                     "retained_untradeable_holdings":0,"account_days_with_unresolved_claims":0,
                     "recovered_simulation_days":0})
    current_risks = {}
    for path in days:
        day = path.name
        require(day <= now.date().isoformat(), "Future exploratory date")
        data = read_json(path/"inputs.json")
        require(data["signal_day"] == previous_day, "Broken exploratory decision-day chain")
        if previous_day:
            scheduled = next_session(date.fromisoformat(previous_day))
            require(scheduled and scheduled.isoformat() == day, "Missing or unknown exchange session")
        require(hash_file(root/"portfolio/forward"/day/"portfolio_summary.json") == data["strict_day_sha256"],
                "Archived formal-price source changed")
        witness = data["opening_witness"]
        if witness:
            require(all(parse_clock(witness[k]) <= parse_clock(data["opening_cutoff"]) for k in ("committed_at","observed_at")),
                    "Opening evidence arrived after cutoff")
        state = read_json(path/"checkpoint.json")["accounts"]
        summary = read_json(path/"portfolio_summary.json")
        require(summary["track"] == "forward", "Expected forward account ledger")
        if summary["timing"] == "RECOVERED_SIMULATION":
            stats["recovered_simulation_days"] += 1
        risks = read_json(path/"exploratory_risks.json")["by_account"]
        trades, rejects = table(path,"trades"),table(path,"rejections")
        current_risks = {}
        for row in summary["accounts"]:
            lane = row["model"]
            key = lane+"/"+row["strategy"]
            ranking, parent = lists.get((previous_day,lane),([],None))
            require(parent == data["rankings_manifest_sha256"][lane], "Post-freeze ranking provenance changed")
            require(all(t["stock_code"] in ranking[:frozen.CONFIG.entry_rank] and t["signal_date"] == previous_day
                        for t in trades[key] if t["side"]=="buy"), "Fill outside archived post-freeze ranking")
            if trades[key] and first_fill is None:
                first_fill = day
            risk = risks[key]
            previous = prior.get(key, {"unknown_claims":[], "holdings":{}})
            stats["trades_while_other_symbols_quarantined"] += check_exposure(previous, state[key], trades[key], rejects[key],
                data["opening_blocked"], risk, row)
            held = previous["holdings"]
            for code in held:
                quote = data["bars"].get(code,{})
                if not frozen.positive(quote.get("open")) or quote.get("suspended") is True:
                    require(code in state[key]["holdings"], "Missing-price or suspended holding removed")
                    stats["retained_untradeable_holdings"] += 1
            if state[key]["unknown_claims"]:
                stats["account_days_with_unresolved_claims"] += 1
            current_risks[key] = {"reference_amount":risk["reference_amount"],"asset_share":risk["asset_share"],
                                  "unresolved_claims":len(risk["claims"]),"nav":row["nav"],"indicative_nav":row["indicative_nav"]}
        prior, previous_day = state, day
    next_due = next_session(date.fromisoformat(previous_day))
    overdue = next_due is not None and next_due < now.date()
    return base | {"state":"ALERT" if overdue else "NORMAL" if first_fill else "WAITING",
                   "status":"SCHEDULED_ACCOUNT_DAY_MISSING" if overdue else "FORWARD_FILLS_RECONCILED" if first_fill
                   else "AWAITING_FIRST_OBSERVED_FILL", "first_fill_day":first_fill,
                   "next_expected_session":str(next_due) if next_due else None,
                   "reconciliation":checked, "observed_case_counts":dict(stats),
                   "latest_accounts":current_risks,"repeat":retry_observation(root,days[-1].name,checked["archive_chain_sha256"])}


def publish(folder, report, now):
    digest = hashlib.sha256(json.dumps(report,sort_keys=True,allow_nan=False).encode()).hexdigest()
    folder.mkdir(parents=True,exist_ok=True)
    with exclusive(folder):
        dest = folder/"revisions"/(digest+".json")
        if dest.exists():
            existing = read_json(dest)
            require({k:v for k,v in existing.items() if k != "observed_at"} == report, "Account audit revision changed")
        else:
            dest.parent.mkdir(exist_ok=True)
            existing = report | {"observed_at":now.isoformat()}
            atomic_json(dest,existing)
        latest = folder/"latest.json"
        previous = read_json(latest) if latest.is_file() else None
        if previous != existing and (previous is None or parse_clock(previous["observed_at"]) <= now):
            atomic_json(latest,existing)
    return dest


def run(root, legacy, panel):
    now = now_shanghai()
    report = {"version":"P67_FIRST_FORWARD_ACCOUNT_AUDIT_V1"}
    for label, fn in (("strict",strict_audit),("exploratory",exploratory_audit)):
        try:
            report[label] = fn(root,legacy,panel,now)
        except (KeyError,ValueError,OSError,ArithmeticError,RuntimeError) as error:
            report[label] = {"state":"ALERT","status":"ACCOUNT_AUDIT_FAILED","error":f"{type(error).__name__}: {error}"}
    return publish(root/"p67/accounts",report,now),report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root","legacy","panel"):
        parser.add_argument("--"+arg,type=Path,required=True)
    args = parser.parse_args()
    archive, report = run(args.root,args.legacy,args.panel)
    print(archive,report["strict"]["status"],report["exploratory"]["status"])
    raise SystemExit(int(any(report[key]["state"] == "ALERT" for key in ("strict","exploratory"))))
