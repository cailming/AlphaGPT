import json
import unittest
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from ashare.p6_portfolio import PortfolioConfig, initial_state, step
from ashare.p6_portfolio_report import publish_day
from ashare.p68_week_accounts import CHINA, COLUMNS, account_rows, collect, digest

DAY = "2026-11-30"
INITIAL = "2026-11-27"


def save(path, value):
    path.write_text(json.dumps(value))


def archive(folder, day, prior, prior_state, chain, *, exploratory=False):
    path = folder/"forward"/day
    path.mkdir(parents=True)
    config = PortfolioConfig()
    bars = {"600123": {"open": 10., "pre_close": 10., "close": 10.25}}
    state, daily, positions, trades, rejects = step(
        prior_state or initial_state(config), day=day, prior_day=prior,
        ranked=["600123"] if prior else None, bars=bars, strategy="A", config=config)
    tables = {name: [r | {"model": "test", "strategy": "A"} for r in values]
              for name, values in (("equity", [daily]), ("positions", positions),
                                   ("trades", trades), ("rejections", rejects))}
    save(path/"checkpoint.json", {"accounts": {"test/A": state}})
    inputs = {"actions": {}, "opening_blocked": []}
    if exploratory:
        root = folder.parent.parent
        inputs["strict_day_sha256"] = digest(root/"portfolio/forward"/day/"portfolio_summary.json")
        risk = {"opening_released_by_subsequent_coverage": [], "claims": [], "new_buyer_valuation_watch": {},
                "stale_close_marks": {}, "asset_share": 0., "reference_amount": 0.}
        save(path/"exploratory_risks.json", {"by_account": {"test/A": risk}})
    save(path/"inputs.json", inputs)
    publish_day(path, day, "forward", "SAME_DAY_SIMULATION", tables,
                digest(folder/"policy.json"), chain, datetime.fromisoformat(day+"T20:12:00+08:00"))
    return state, digest(path/"portfolio_summary.json")


class WeeklyAccountTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.strict = self.root/"portfolio"
        self.explore = self.root/"p66/exploratory"
        for path in (self.strict, self.explore):
            path.mkdir(parents=True)
            save(path/"policy.json", {"config": asdict(PortfolioConfig()), "lanes": ["test"], "strategies": ["A"]})
        self.initial, self.anchor = archive(self.strict, INITIAL, None, None, None)
        folder = self.root/"p66/first-open"
        folder.mkdir()
        save(folder/"first_open_plan.json", {
            "track": "PRE_OPEN_PLAN_ONLY", "signal_date": INITIAL, "target_planned_session": DAY,
            "opening_checkpoint_summary_sha256": self.anchor, "policy_sha256": digest(self.strict/"policy.json"),
            "accounts": {"test/A": {"ordered_candidate_codes": ["600123"]}}, "sources": {}})
        self.days = [DAY, "2026-12-01"]

    def test_pending_day_excludes_after_cutoff_fill_and_distinguishes_future(self):
        archive(self.strict, DAY, INITIAL, self.initial, self.anchor)
        result = collect(self.root, self.days, datetime(2026,11,30,7,tzinfo=CHINA))
        self.assertEqual(result["rows"], [])
        self.assertEqual(result["tracks"]["strict"]["reconciliation"]["last"], INITIAL)
        self.assertEqual(result["days"][DAY]["strict"], "AWAITING_FORMAL_ACCOUNT_ARCHIVE")
        self.assertEqual(result["days"]["2026-12-01"]["exploratory"], "FUTURE_SESSION")

    def test_fill_fees_and_reconciliation_require_immutable_evidence(self):
        archive(self.strict, DAY, INITIAL, self.initial, self.anchor)
        moment = datetime(2026,12,1,7,tzinfo=CHINA)
        result = collect(self.root, self.days, moment)
        self.assertEqual(len(result["rows"]), 1)
        row = result["rows"][0]
        self.assertEqual(set(row), set(COLUMNS))
        self.assertEqual(row["trade_count"], 1)
        self.assertAlmostEqual(row["opening_cash"] - row["closing_cash"], row["trade_amount"] + row["fees"])
        self.assertEqual(result["first_open"]["status"], "SETTLEMENT_REVIEW_PENDING")
        with (self.strict/"forward"/DAY/"portfolio_trades.csv").open("a") as f:
            f.write("\n")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            collect(self.root, self.days, moment)

    def test_exploratory_counts_purchases_while_another_claim_is_open(self):
        archive(self.strict, DAY, INITIAL, self.initial, self.anchor)
        archive(self.explore, DAY, INITIAL, self.initial, self.anchor, exploratory=True)
        day = self.explore/"forward"/DAY
        previous = {"test/A": {"unknown_claims": [{"stock_code": "600002"}]}}
        self.assertEqual(account_rows(self.root, day, "exploratory", previous)[0]["other_buys_while_claims_open"], 1)
        with self.assertRaisesRegex(ValueError, "Quarantined stock traded"):
            account_rows(self.root, day, "exploratory", {"test/A": {"unknown_claims": [{"stock_code":"600123"}]}})
