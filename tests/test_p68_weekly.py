import csv
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from ashare.p4_action_pipeline import atomic_json
from ashare.p4_subset_inputs import hash_file
from ashare.p55_daily import CHINA
from ashare.p67_daily_export import FILES, export_bundle
from ashare.p68_weekly import DAYS, daily_archive, publish


class WeeklyArchiveTests(unittest.TestCase):
    def test_daily_requires_original_report_and_matching_formal_day(self):
        now = datetime(2026, 11, 30, 20, tzinfo=CHINA)
        day = DAYS[0]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / "p66/daily/revisions" / day / now.isoformat().replace(":", "-")
            original.mkdir(parents=True)
            atomic_json(original / "daily_research.json", {"market": {"date": day, "stocks": 2}, "generated_at": now.isoformat()})
            (original / "research_progress.csv").write_text("formal_date\n" + day + "\n")
            (original / "daily_research.md").write_text("# Daily\n")
            source_files = {n: hash_file(original / n) for n in FILES}
            atomic_json(original / "report_files.json", source_files)
            out = root / "agu/alphagpt/daily"
            summary = {"state": "NORMAL", "expected_session": day, "checks": {}}
            export_bundle(out, original, source_files, day, summary)
            self.assertEqual(daily_archive(root, day, now)["stocks"], 2)
            with self.assertRaises(ValueError):
                daily_archive(root, day, now - timedelta(minutes=1))
            (original / "daily_research.md").write_text("changed")
            with self.assertRaises(ValueError):
                daily_archive(root, day, now)

    def test_empty_before_close_is_reusable_and_tampering_is_detected(self):
        now = datetime(2026, 11, 30, 9, tzinfo=CHINA)
        first = {"status": "WAITING", "accounts_with_candidates": 12, "cash_only_accounts": 6}
        data = {"daily": {}, "portfolio": {"rows": [], "first_open": first},
                "model": {"rows": []}, "fund": {"rows": []}}
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            first = publish(out, data, now)
            self.assertEqual(first, publish(out, data, now + timedelta(minutes=5)))
            with (first / "weekly_portfolio_metrics.csv").open() as handle:
                reader = csv.DictReader(handle)
                self.assertIn("trade_amount", reader.fieldnames)
                self.assertEqual(list(reader), [])
            second = publish(out, data | {"cutoff_status": "CHANGED"}, now + timedelta(minutes=10))
            self.assertNotEqual(first, second)
            self.assertEqual((out / "latest").resolve(), second)
            (first / "weekly_research.md").write_text("changed")
            with self.assertRaises(ValueError):
                publish(out, data, now)
            self.assertEqual((out / "latest").resolve(), second)
