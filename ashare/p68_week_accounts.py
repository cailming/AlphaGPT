"""Read immutable first-week paper-account records under their frozen policies."""
from collections import Counter
from datetime import datetime, time
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

from .p6_portfolio_reconcile import cents, digest, read_json, reconcile, require, table
from .p67_account_acceptance import check_exposure

CHINA = ZoneInfo("Asia/Shanghai")
COLUMNS = ("day", "track", "model", "strategy", "timing", "signal_date", "trade_count",
           "trade_amount", "rejections", "rejection_reasons", "positions", "opening_cash",
           "closing_cash", "fees", "cumulative_fees", "turnover", "nav", "indicative_nav",
           "net_return", "max_drawdown", "valuation_status", "unresolved_claims",
           "affected_stocks", "affected_holdings_value", "affected_asset_share",
           "other_buys_while_claims_open", "reconciliation", "summary_sha256")


def acceptance(root, asof):
    # Select an immutable revision visible by the reporting cutoff.
    candidates = []
    for path in (root / "p67/accounts/revisions").glob("*.json"):
        record = read_json(path)
        when = datetime.fromisoformat(record["observed_at"])
        if when <= asof:
            candidates.append((when, path, record))
    if not candidates:
        return {}, None
    _, path, record = max(candidates, key=lambda item: (item[0], item[1]))
    fields = {k: v for k, v in record.items() if k != "observed_at"}
    key = hashlib.sha256(json.dumps(fields, sort_keys=True, allow_nan=False).encode()).hexdigest()
    require(key == path.stem, "P6.7 account acceptance revision digest mismatch")
    return record, str(path.relative_to(root))


def prefix(folder, end, asof):
    visible = []
    for path in sorted(folder.glob("????-??-??")):
        if not path.is_dir() or path.name > min(end, asof.date().isoformat()):
            continue
        rec = read_json(path / "portfolio_summary.json")
        observed = datetime.fromisoformat(rec["observed_at"]).astimezone(CHINA)
        require(rec["track"] == "forward" and rec["research_only"], "Unexpected account track")
        require(observed >= datetime.combine(datetime.fromisoformat(path.name).date(), time(18), CHINA),
                "Forward account day precedes the formal close boundary")
        if observed <= asof:
            visible.append(path)
    return visible


def verify_prefix(folder, paths):
    if not paths:
        return None
    # The frozen reconciler accepts a directory. Pin its view so a concurrent close
    # or a later account day cannot enter a report for an earlier cutoff.
    with TemporaryDirectory() as tmp:
        pinned = Path(tmp) / "forward"
        pinned.mkdir()
        (pinned.parent / "policy.json").symlink_to((folder.parent / "policy.json").resolve())
        for path in paths:
            (pinned / path.name).symlink_to(path.resolve(), target_is_directory=True)
        result = reconcile(pinned)
    return result | {"directory": str(folder)}


def account_rows(root, path, track, previous):
    summary = read_json(path / "portfolio_summary.json")
    state = read_json(path / "checkpoint.json")["accounts"]
    inputs = read_json(path / "inputs.json")
    positions, trades, rejects = (table(path, name) for name in ("positions", "trades", "rejections"))
    sha = digest(path / "portfolio_summary.json")
    risks = {}
    if track == "exploratory":
        require("exploratory_risks.json" in summary["files"], "Missing exploratory risk digest")
        require(inputs["strict_day_sha256"] == digest(root/"portfolio/forward"/path.name/"portfolio_summary.json"),
                "Exploratory formal market witness differs")
        risks = read_json(path / "exploratory_risks.json")["by_account"]
    rows = []
    for account in summary["accounts"]:
        key = account["model"] + "/" + account["strategy"]
        fills = trades[key]
        claims = state[key]["unknown_claims"]
        affected = {c["stock_code"] for c in claims}
        concurrent_buys = None
        if track == "exploratory":
            risk = risks[key]
            prior = previous.get(key, {"unknown_claims": []})
            check_exposure(prior, state[key], fills, rejects[key], inputs["opening_blocked"], risk, account)
            outstanding = [x for x in prior["unknown_claims"] if x not in risk["opening_released_by_subsequent_coverage"]]
            concurrent_buys = sum(t["side"] == "buy" for t in fills) if outstanding else 0
            affected.update(risk["new_buyer_valuation_watch"])
        value = sum(cents(p["indicative_value"]) for p in positions[key] if p["stock_code"] in affected)
        fraction = float(value) / account["equity"] if account["equity"] else None
        if track == "exploratory":
            require(float(value) == risk["reference_amount"] and fraction == risk["asset_share"],
                    "Unresolved entitlement exposure differs from marked holdings")
        rows.append({**{k: account[k] for k in COLUMNS if k in account},
                     "day": path.name, "track": track, "timing": summary["timing"],
                     "trade_amount": float(sum(cents(t["gross"]) for t in fills)),
                     "fees": float(sum(cents(t["fees"]) for t in fills)),
                     "rejection_reasons": json.dumps(dict(Counter(r["reason"] for r in rejects[key])), sort_keys=True),
                     "affected_stocks": ",".join(sorted(affected)), "affected_holdings_value": float(value),
                     "affected_asset_share": fraction, "other_buys_while_claims_open": concurrent_buys,
                     "reconciliation": "RECONCILED", "summary_sha256": sha})
    return rows


def collect(root, days, asof):
    root = Path(root)
    require(asof.tzinfo is not None and days, "Expected reporting sessions and timezone-aware cutoff")
    asof = asof.astimezone(CHINA)
    today = asof.date().isoformat()
    audit, revision = acceptance(root, asof)
    plan_path = root / "p66/first-open/first_open_plan.json"
    plan = read_json(plan_path)
    initial = plan["signal_date"]
    target = plan["target_planned_session"]
    plan_sha = digest(plan_path)
    require(plan["track"] == "PRE_OPEN_PLAN_ONLY" and plan["opening_checkpoint_summary_sha256"] ==
            digest(root/"portfolio/forward"/initial/"portfolio_summary.json"), "Invalid initial plan ancestry")
    require(plan["policy_sha256"] == digest(root/"portfolio/policy.json"), "Initial policy changed")
    signed = sum(bool(v["ordered_candidate_codes"]) for v in plan["accounts"].values())
    strict_audit = audit.get("strict", {})
    if strict_audit.get("plan_sha256"):
        require(strict_audit["plan_sha256"] == plan_sha, "Initial plan and P6.7 revision disagree")
    first = {"target_day": target, "signal_day": initial, "accounts_with_candidates": signed,
             "cash_only_accounts": len(plan["accounts"]) - signed, "plan_sha256": plan_sha,
             "signal_archives": plan["sources"], "audit_revision": revision,
             "state": strict_audit.get("state", "WAITING"), "status": strict_audit.get("status", "AWAITING_AUDIT")}
    statuses = {day: {} for day in days}
    tracks, rows = {}, []
    for track, base in (("strict",root/"portfolio"), ("exploratory",root/"p66/exploratory")):
        folder = base / "forward"
        paths = prefix(folder, max(days), asof)
        by_day = {p.name: p for p in paths}
        track_audit = audit.get(track, {})
        track_start = initial if track == "strict" else track_audit.get("first_signal")
        if paths:
            track_start = track_start or paths[0].name
        tracks[track] = {"policy_sha256": digest(base/"policy.json"), "first_signal": track_start,
                         "reconciliation": verify_prefix(folder, paths), "audit_state": track_audit.get("state"),
                         "audit_status": track_audit.get("status")}
        previous = {}
        for path in paths:
            if path.name in statuses:
                rows.extend(account_rows(root, path, track, previous))
            previous = read_json(path / "checkpoint.json")["accounts"]
        for day in days:
            if day in by_day:
                status = "RECONCILED"
            elif day > today:
                status = "FUTURE_SESSION"
            elif day == today:
                status = "AWAITING_FORMAL_ACCOUNT_ARCHIVE"
            elif track == "exploratory" and (not track_start or day < track_start):
                status = "AWAITING_ELIGIBLE_SIGNAL"
            else:
                status = "MISSING_ACCOUNT_ARCHIVE"
            statuses[day][track] = status
        if track == "strict" and target in by_day:
            review_path = root / "p66/first-open/first_open_settlement_review.json"
            if review_path.is_file() and strict_audit.get("review_sha256"):
                review = read_json(review_path)
                require(review["track"] == "ARCHIVED_SIMULATION_REVIEW" and review["day"] == target
                        and review["source_plan_sha256"] == plan_sha
                        and review["account_summary_sha256"] == digest(by_day[target]/"portfolio_summary.json")
                        and digest(review_path) == strict_audit["review_sha256"], "Settlement review ancestry mismatch")
                first.update(review_sha256=strict_audit["review_sha256"], accounts=strict_audit["accounts"])
            elif first["state"] != "ALERT":
                first.update(state="WAITING", status="SETTLEMENT_REVIEW_PENDING")
    return {"rows": rows, "days": statuses, "tracks": tracks, "first_open": first}
