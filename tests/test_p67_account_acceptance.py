import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from ashare.p67_account_acceptance import check_attempts, check_exposure, publish, retry_observation
from ashare.p6_portfolio import initial_state, PortfolioConfig


class AccountAcceptanceTests(unittest.TestCase):
    def test_first_attempt_cannot_silently_skip_a_missing_bar_or_invent_its_reason(self):
        state = initial_state(PortfolioConfig())
        state.update(last_day="2026-11-27",session=1)
        plan = {"ordered_candidate_codes":["600000"],"strategy":"A","opening_cash":state["cash"]}
        inputs = {"bars":{}, "actions":{}, "benchmark_daily_return":None}
        row = {"stock_code":"600000","side":"buy","reason":"MISSING_FORMAL_BAR"}
        actual = {"buys":[],"positions":0,"closing_cash":state["cash"]}
        args = ("absolute/A",plan,state,inputs,"2026-11-30",actual)
        self.assertEqual(check_attempts(*args,[row]),[("600000","buy","MISSING_FORMAL_BAR")])
        with self.assertRaises(ValueError):
            check_attempts(*args,[])
        with self.assertRaises(ValueError):
            check_attempts(*args,[row | {"reason":"UP_LIMIT_BUY"}])

    def check(self,trades=(),rejects=(),nav=None):
        claim={"stock_code":"688370","day":"2026-11-26","reason":"UNKNOWN"}
        risk={"opening_released_by_subsequent_coverage":[],"claims":[claim],"new_buyer_valuation_watch":{},"stale_close_marks":{}}
        return check_exposure({"unknown_claims":[claim]},{"unknown_claims":[claim]},trades,rejects,set(),
                              risk,{"nav":nav,"indicative_nav":1.0})

    def test_symbol_quarantine_allows_unrelated_fills(self):
        self.assertEqual(self.check([{"stock_code":"600000"}]),1)
        with self.assertRaises(ValueError):
            self.check([{"stock_code":"688370"}])
        with self.assertRaises(ValueError):
            self.check(rejects=[{"reason":"UNCONFIRMED_ACCOUNT_ECONOMICS"}])

    def test_unresolved_nav_requires_indicative_only(self):
        with self.assertRaises(ValueError):
            self.check(nav=1.0)

    def test_repeat_requires_real_unchanged_terminal_and_successful_exit(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            day="2026-12-01"
            folder=root/"schedule-logs"/day
            folder.mkdir(parents=True)
            path=folder/"post.1.log"
            row={"track":"forward","new_days":[],"last_day":day,"latest_summary_sha256":"abc"}
            path.write_text("time exploratory_accounts START\n"+str(row)+"\n")
            self.assertEqual(retry_observation(root,day,"abc")["status"],"AWAITING_OBSERVED_REPEAT")
            with path.open("a") as file:
                file.write("time exploratory_accounts EXIT=0\n")
            self.assertEqual(retry_observation(root,day,"abc")["status"],"OBSERVED_UNCHANGED_CHECKPOINT")
            self.assertEqual(retry_observation(root,day,"other")["status"],"AWAITING_OBSERVED_REPEAT")

    def test_identical_evidence_reuses_version(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            now=datetime.now(timezone.utc)
            path=publish(folder,{"strict":{"state":"WAITING"}},now)
            first=path.read_bytes()
            self.assertEqual(path,publish(folder,{"strict":{"state":"WAITING"}},now))
            self.assertEqual(first,(folder/"latest.json").read_bytes())
