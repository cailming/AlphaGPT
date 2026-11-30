from datetime import date, datetime, time
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from ashare import p68_week_funds as week


class WeeklyFundTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / "p66/fund"
        self.out.mkdir(parents=True)
        (self.out / "policy.json").write_text("{}")
        self.day = date(2026, 12, 1)
        self.signal = date(2026, 11, 30)
        self.source = week.FUNDS[1]
        self.asof = datetime.combine(self.day, time(8, 32), week.CHINA)

    def stamp(self, path, at):
        epoch = week.timestamp(at).timestamp()
        os.utime(path, (epoch, epoch))

    def capture(self, duplicates=False, late=False):
        frame = pd.DataFrame({"stock_code": ["000001", "000001" if duplicates else "000002"],
                              "total": [1., 0.], "holding": [None, None]})
        folder = self.out / "predictions" / str(self.day) / self.source
        folder.mkdir(parents=True)
        path = folder / "manifest.json"
        raw = self.root / "fund" / str(self.signal) / "next-open/r00001"
        raw.mkdir(parents=True)
        ready = "2026-11-30T22:01:00+08:00"
        stats = {}
        for name in week.SOURCES:
            blob = raw / (name + ".parquet")
            blob.write_bytes(b"mock raw")
            self.stamp(blob, ready)
            stats[name] = {"rows": 300, "file_sha256": week.hash_file(blob)}
        from ashare.p58_fund_snapshot import VERSION
        snapshot = {"version": VERSION, "sources": stats, "signal_date": str(self.signal),
                    "snapshot_at": ready, "files_ready_at": ready, "data_read_started_at": ready,
                    "read_only_repeatable_read": True, "formal_stocks_at_observation": 300,
                    "phase": "next-open", "availability": "EVENING_OBSERVATION_FOR_FOLLOWING_SESSION"}
        manifest = raw / "manifest.json"
        manifest.write_text(json.dumps(snapshot))
        self.stamp(manifest, ready)
        scores = folder / "scores.parquet"
        scores.write_bytes(b"mock scores")
        published = "2026-11-30T22:02:00+08:00"
        rec = {"track": "PREOPEN_RESEARCH", "signal": str(self.signal), "source": self.source,
               "policy_sha256": week.hash_file(self.out / "policy.json"), "scores_sha256": week.hash_file(scores),
               "entry": str(self.day), "snapshot_at": ready, "files_ready_at": ready, "snapshot": str(manifest),
               "snapshot_sha256": week.hash_file(manifest), "captured_at": published,
               "deadline": "2026-12-01T09:15:00+08:00", "pool_size": 2,
               "factors": week.score_summary(frame, self.source)}
        path.write_text(json.dumps(rec))
        for p in (folder, path, scores):
            self.stamp(p, rec["deadline"] if late else published)
        return frame

    def test_immutable_scores_before_future_open_do_not_imply_cron_or_labels(self):
        frame = self.capture()
        with patch.object(week, "parquet_read", return_value=frame):
            report = week.collect(self.root, [str(self.day), "2026-12-02"], self.asof)
        self.assertEqual(len(report["rows"]), 2)
        total = next(row for row in report["rows"] if row["factor"] == "total")
        self.assertEqual(set(total) - set(week.COLUMNS), set())
        self.assertEqual((total["top10"], total["scored"], total["pending_labels"]), ("000001,000002", 2, 2))
        self.assertIsNone(total["rank_ic"])
        holding = next(row for row in report["rows"] if row["factor"] == "holding")
        self.assertEqual(holding["status"], "SOURCE_FIELD_UNAVAILABLE")
        self.assertEqual(report["entries"][str(self.day)]["preopen"]["status"], "WAITING_FOR_0840")
        self.assertEqual(report["entries"]["2026-12-02"]["sources"][self.source]["status"], "AWAITING_PUBLICATION")

    def test_duplicate_stock_keys_and_late_install_fail_verification(self):
        frame = self.capture(duplicates=True)
        with patch.object(week, "parquet_read", return_value=frame), self.assertRaisesRegex(ValueError, "Duplicate"):
            week.collect(self.root, [str(self.day)], self.asof)
        self.stamp(self.out / "predictions" / str(self.day) / self.source / "scores.parquet",
                   "2026-12-01T09:15:00+08:00")
        with self.assertRaisesRegex(ValueError, "publication window"):
            week.collect(self.root, [str(self.day)], self.asof)

    def test_only_cron_linked_receipt_proves_automatic_success(self):
        folder = self.root / "p67/preopen" / str(self.day)
        folder.mkdir(parents=True)
        path = folder / "084005.json"
        when = "2026-12-01T08:40:05+08:00"
        hashes = {n: hashlib.sha256(n.encode()).hexdigest() for n in week.FUNDS}
        receipt = {"started_at": when, "finished_at": when, "status": "COMPLETE", "entry": str(self.day),
                   "snapshot_attempted": False, "already_published": list(hashes),
                   "sources": {name: {"manifest_sha256": digest} for name, digest in hashes.items()}}
        path.write_text(json.dumps(receipt))
        self.stamp(path, when)
        now = self.asof.replace(hour=9, minute=16)
        with patch.object(week, "cron_receipts", return_value=[]):
            self.assertEqual(week.preopen(self.root, self.day, now, hashes)["status"], "AUTOMATIC_CHECK_UNVERIFIED")
        logs = self.root / "schedule-logs" / str(self.day)
        logs.mkdir(parents=True)
        (logs / "preopen.1.log").write_text(f"2026-12-01T08:40:01+08:00 fund_preopen START\n{path}\n{when} fund_preopen EXIT=0\n")
        with patch.object(week, "cron_receipts", return_value=["2026-12-01T08:40:01.053041+08:00"]):
            result = week.preopen(self.root, self.day, now, hashes)
            self.assertEqual(result["status"], "COMPLETE")
            self.assertFalse(result["runs"][0]["snapshot_attempted"])
            with self.assertRaisesRegex(ValueError, "differs"):
                week.preopen(self.root, self.day, now, {})
