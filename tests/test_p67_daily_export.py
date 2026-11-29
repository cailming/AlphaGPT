from datetime import date, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ashare.p4_action_pipeline import atomic_json, read_json
from ashare.p4_subset_inputs import hash_file
from ashare.p55_daily import CHINA
from ashare.p67_daily_export import (FILES, expected_session, export_bundle, maturity_check,
                                     nightly_rounds, observations, schedule_check)

D = date(2026,11,27)


class DailyExportTests(unittest.TestCase):
    def test_calendar_weekend_holiday_and_cross_year(self):
        self.assertEqual(expected_session(datetime(2026,11,29,23,tzinfo=CHINA)),D)
        self.assertEqual(expected_session(datetime(2026,11,30,8,40,tzinfo=CHINA)),D)
        self.assertEqual(expected_session(datetime(2026,10,5,20,tzinfo=CHINA)),date(2026,9,30))
        self.assertIsNone(expected_session(datetime(2027,1,6,20,tzinfo=CHINA)))

    def test_missing_previous_night_detected_on_weekend_but_in_progress_waits(self):
        phases = {"close":[{"exit":0}], "post":[{"exit":None}]}
        same_day = datetime(2026,11,27,18,30,tzinfo=CHINA)
        weekend = datetime(2026,11,28,9,tzinfo=CHINA)
        self.assertEqual(schedule_check(phases, [], [], D, same_day)[0], "WAITING")
        self.assertEqual(schedule_check(phases, [], [], D, weekend)[0], "ALERT")
        phases["post"] = [{"exit":1}]
        self.assertEqual(schedule_check(phases, [], [], D, same_day)[0], "ALERT")

    def test_cross_hour_and_midnight_exit_uses_launch_and_named_post(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            post = root/"schedule-logs"/str(D)/"post.example.log"
            log = root/"nightly.log"
            for launch, start, end in [("18:10","18:58","2026-11-27T19:01"),
                                       ("23:35","23:55","2026-11-28T00:03")]:
                log.write_text(f"{D}T{start}:13+08:00 post {post}\n{end}:01+08:00 frozen_exit=0 research_exit=0\n")
                rows = nightly_rounds(log, root, D)
                self.assertEqual(rows[0]["finished_at"], end+":01+08:00")
                phases = {"close":[{"exit":0}],"post":[{"exit":0}]}
                state, info = schedule_check(phases, rows, [f"{D}T{launch}:01+08:00"], D,
                                             datetime.fromisoformat(end+":02+08:00"))
                self.assertEqual(info["completed_slots"], [launch])
                self.assertNotIn(launch, info["missing_or_unfinished"])
                if launch == "18:10":
                    self.assertEqual(state, "NORMAL")

    def test_wrapper_overlap_and_unknown_cron_receipts_remain_unattributed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"schedule-logs"/str(D)
            log = root/"nightly.log"
            log.write_text(f"{D}T18:15:00+08:00 post {folder}/post.one.log\n"
                           f"{D}T19:11:00+08:00 post ALREADY_RUNNING\n"
                           f"{D}T19:11:02+08:00 frozen_exit=0 research_exit=0\n"
                           f"{D}T19:20:02+08:00 frozen_exit=0 research_exit=0\n")
            rows = nightly_rounds(log, root, D)
            phases = {"close":[{"exit":0}],"post":[{"exit":0}]}
            state, info = schedule_check(phases, rows, None, D, datetime(2026,11,27,20,tzinfo=CHINA))
            self.assertEqual(state, "WAITING")
            self.assertFalse(info["completed_slots"])
            self.assertTrue(info["unattributed"])

    def test_running_post_exposes_nonzero_child_exit_before_wrapper_finishes(self):
        failure = f"{D}T19:12:00+08:00 group_c_report EXIT=2"
        phases = {"close":[{"exit":0}], "post":[{"exit":None, "failed_steps":[failure]}]}
        now = datetime(2026,11,27,19,13,tzinfo=CHINA)
        state, info = schedule_check(phases, [], [], D, now)
        self.assertEqual(state, "ALERT")
        self.assertIn(failure, info["failed"])
        self.assertEqual(maturity_check({}, [], phases, D, now)[0], "ALERT")

    def test_stale_maturity_waits_until_deadline_and_checks_observation_timezone(self):
        now = datetime(2026,11,27,21,tzinfo=CHINA)
        after = datetime(2026,11,28,8,tzinfo=CHINA)
        reports = {"six":"2026-11-26T18:20:00+08:00","seven":"2026-11-27T17:00:00+08:00"}
        state, info = maturity_check(reports, [], {}, D, now)
        self.assertEqual(state, "WAITING")
        self.assertEqual(info["stale"], ["six"])
        self.assertEqual(maturity_check(reports, [], {}, D, after)[0], "ALERT")
        reports["six"] = "2026-11-26T22:00:00+00:00"
        self.assertEqual(maturity_check(reports, [], {}, D, now)[0], "NORMAL")
        reports["six"] = "2026-11-28T07:00:00+08:00"
        self.assertEqual(maturity_check(reports, [], {}, D, now)[0], "ALERT")

    def test_market_gap_and_stale_report_after_retry_deadline(self):
        now = datetime(2026,12,1,7,tzinfo=CHINA)
        with TemporaryDirectory() as tmp:
            checks = observations(Path(tmp),{},date(2026,11,30),now,False,{}, {}, [])
            self.assertEqual(set(checks),{"formal","base","enhanced","fund","accounts","nav","rights","jobs","maturity","freshness"})
            self.assertEqual(checks["formal"]["state"], "ALERT")
            self.assertEqual(checks["freshness"]["state"], "ALERT")
            self.assertEqual(checks["accounts"]["state"], "ALERT")

    def test_zero_enhanced_and_maturing_fund_do_not_trigger_weekend_alarm(self):
        now = datetime(2026,11,29,10,tzinfo=CHINA)
        report = {"generated_at":now.isoformat(),"market":{"date":str(D)},
                  "models":{k:{"predictions":n} for k,n in (("absolute",70),("factors18",0),("group_c",0))},
                  "calendar":{"enhanced_recovery":{"earliest_clean_signal_if_future_pairs_pass":"2026-12-07",
                                                   "current_missing_20d_inputs":["2026-11-13"]}}}
        with TemporaryDirectory() as tmp:
            checks=observations(Path(tmp),report,D,now,True,{"absolute":150},{},[])
        self.assertEqual(checks["enhanced"]["state"], "WAITING")
        self.assertEqual(checks["base"]["state"], "ALERT")
        self.assertEqual(checks["fund"]["state"], "WAITING")
        self.assertEqual(checks["freshness"]["state"], "NORMAL")

    def test_export_is_idempotent_and_keeps_prior_revisions_and_input_bytes(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, out = root/"source",root/"out"
            source.mkdir()
            for name in FILES:
                (source/name).write_text("original\nbody")
            manifest={n:hash_file(source/n) for n in FILES}
            base = {"checks":{"jobs":{"state":"WAITING","detail":{"phase":"pending"}}}}
            day = export_bundle(out,source,manifest,str(D),base)
            first = day.resolve()
            self.assertEqual(export_bundle(out,source,manifest,str(D),base).resolve(),first)
            self.assertEqual(hash_file(day/"daily_research.json"),manifest["daily_research.json"])
            self.assertIn("等待",(day/"daily_research.md").read_text())
            next_state = {"checks":{"jobs":{"state":"NORMAL","detail":{}}}}
            next_dir=export_bundle(out,source,manifest,str(D),next_state)
            self.assertNotEqual(next_dir.resolve(),first)
            self.assertTrue((first/"run_status.json").is_file())
            self.assertEqual(read_json(next_dir/"run_status.json"),next_state)
            (next_dir/"daily_research.json").write_text("corrupt")
            with self.assertRaises(ValueError):
                export_bundle(out,source,manifest,str(D),next_state)
