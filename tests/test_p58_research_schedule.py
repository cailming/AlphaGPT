"""Check post-close scheduling without a source connection, model, or production cron."""
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


@unittest.skipUnless(shutil.which("flock"), "Ubuntu schedule uses flock")
class SchedulerTests(unittest.TestCase):
    def execute(self, hour, minute, current_panel=False, patch_enabled=False, research_enabled=False,
                acceptance_enabled=False, phase="post", weekly=False, day="2026-11-27"):
        source = Path(__file__).resolve().parents[1]
        script = next(p for p in (source/"ashare/p58_research_schedule.sh", source/"code/p58_research_schedule.sh")
                      if p.exists())
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            root = folder/"reports/p58/run"
            root.mkdir(parents=True)
            if research_enabled:
                (root/"p66").mkdir()
                (root/"p66/schedule.enabled").touch()
            if acceptance_enabled:
                (root/"p67").mkdir()
                (root/"p67/schedule.enabled").touch()
            if patch_enabled:
                (root/"p65/quote-patch-daily").mkdir(parents=True)
            if weekly:
                (root/"p68").mkdir()
                (root/"p68/week.enabled").touch()
            for lane in ("portfolio","group_c"):
                (root/lane).mkdir()
                (root/lane/"policy.json").touch()
            fake_bin = folder/"bin"
            fake_bin.mkdir()
            clock = fake_bin/"date"
            clock.write_text(f'#!/bin/bash\ncase "$1" in\n+%F) echo {day};;\n+%H) echo {hour};;\n'
                             f'+%H%M) echo {hour}{minute};;\n*) echo {day}T{hour}:{minute}:00+08:00;;\nesac\n')
            clock.chmod(0o700)
            calls = folder/"calls.log"
            (root/"mode.sh").write_text('echo "$*" >> "$MOCK_CALLS"\n[[ $1 != ashare.p58_fund_snapshot ]]\n')
            if current_panel:
                for child in ("old/ledger/timely/2026-11-27/manifest.json","follow/panel/timely/2026-11-27/manifest.json",
                              "follow/panel/reports/2026-11-27/panel_report_audit.json"):
                    path = folder/child
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            env = dict(os.environ, PATH=str(fake_bin)+":"+os.environ["PATH"], MOCK_CALLS=str(calls),
                       ALPHAGPT_P5_NEXT_ROOT=str(folder/"old"), ALPHAGPT_P5_FOLLOW_ROOT=str(folder/"follow"))
            job = subprocess.run(["bash",str(script),phase,str(root)],env=env,capture_output=True,text=True)
            return job.returncode, calls.read_text() if calls.exists() else ""

    def test_preclose_does_not_touch_any_lane(self):
        self.assertEqual(self.execute("08","40"), (0, ""))

    def test_weekly_report_follows_preopen_and_expires_after_last_weekly_maturity(self):
        args = dict(phase="preopen", acceptance_enabled=True, weekly=True)
        for day in ("2026-11-30", "2026-12-14"):
            status, calls = self.execute("08", "40", day=day, **args)
            self.assertEqual(status, 0)
            self.assertEqual(calls.splitlines()[-1].split()[0], "ashare.p68_weekly")
        _, calls = self.execute("08", "40", day="2026-12-15", **args)
        self.assertNotIn("ashare.p68_weekly", calls)

    def test_late_missing_reports_and_failing_fund_allow_independent_accounts(self):
        status, calls = self.execute("23","35")
        self.assertEqual(status, 1)
        self.assertIn("ashare.p58_monitor", calls)
        self.assertIn("ashare.p58_group_c report", calls)
        self.assertIn("ashare.p6_portfolio_run run", calls)
        self.assertNotIn("ashare.p58_group_c capture", calls)
        self.assertNotIn("p55_nightly", calls)

    def test_accounts_proceed_even_without_current_c_manifest(self):
        _, calls = self.execute("18","10",current_panel=True)
        self.assertIn("ashare.p58_group_c capture", calls)
        self.assertIn("ashare.p6_portfolio_run run", calls)

    def test_quote_patch_runs_last_and_requires_todays_frozen_manifests(self):
        _, calls = self.execute("18", "10", current_panel=True, patch_enabled=True)
        self.assertIn("ashare.p65_enhanced_audit --scheduled-day 2026-11-27", calls.splitlines()[-1])
        self.assertIn("/quote-patch-daily/runs/2026-11-27", calls.splitlines()[-1])
        _, missing_parents = self.execute("18", "10", patch_enabled=True)
        self.assertNotIn("ashare.p65_enhanced_audit", missing_parents)

    def test_research_jobs_follow_existing_jobs_and_report_runs_last(self):
        status, calls = self.execute("22","10",current_panel=True,research_enabled=True)
        self.assertEqual(status, 1)  # The simulated fund snapshot fails independently.
        modules = [line.split()[0] for line in calls.splitlines()]
        self.assertLess(modules.index("ashare.p6_portfolio_run"), modules.index("ashare.p66_first_open"))
        self.assertEqual(modules[-4:], ["ashare.p66_calendar","ashare.p66_explore",
                                       "ashare.p66_fund_research","ashare.p66_daily_report"])

    def test_preopen_does_not_invoke_nightly_or_production_jobs(self):
        status, calls = self.execute("08","40",acceptance_enabled=True,phase="preopen")
        self.assertEqual(status, 0)
        self.assertEqual([s.split()[0] for s in calls.splitlines()],
                         ["ashare.p67_fund_preopen","ashare.p67_daily_export"])

    def test_acceptance_uses_settled_accounts_and_published_daily_report(self):
        _, calls = self.execute("22","10",current_panel=True,research_enabled=True,acceptance_enabled=True)
        modules = [s.split()[0] for s in calls.splitlines()]
        self.assertGreater(modules.index("ashare.p67_account_acceptance"),modules.index("ashare.p66_explore"))
        self.assertEqual(modules[-3:],["ashare.p66_daily_report","ashare.p67_research_acceptance","ashare.p67_daily_export"])


if __name__ == "__main__":
    unittest.main()
