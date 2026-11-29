from datetime import date, datetime, timedelta
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from ashare import p67_fund_preopen as check
from ashare.p4_action_pipeline import atomic_json
from ashare.p4_subset_inputs import hash_file


class PreopenTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"p66/fund"
        self.panel = self.root/"panel"
        self.legacy = self.root/"legacy"
        self.now = datetime(2026,11,30,8,40,tzinfo=check.scores.CHINA)
        self.day = date(2026,11,27)
        self.target = self.now.date()
        self.out.mkdir(parents=True)
        self.policy = check.scores.freeze(self.out,self.now - timedelta(hours=12))
        self.v1, self.v2 = check.scores.FUNDS

    def manifest(self, source, when=None):
        when = when or self.now - timedelta(minutes=2)
        folder = self.out/"predictions"/str(self.target)/source
        folder.mkdir(parents=True)
        scores = folder/"scores.parquet"
        scores.write_bytes(b"frozen-bytes")
        path = folder/"manifest.json"
        atomic_json(path, {"source":source,"policy_sha256":self.policy,"signal":str(self.day),
                           "entry":str(self.target),"deadline":check.scores.cutoff(self.day).isoformat(),
                           "scores_sha256":hash_file(scores),"track":"PREOPEN_RESEARCH",
                           "snapshot_at":(when-timedelta(minutes=2)).isoformat(),
                           "files_ready_at":(when-timedelta(minutes=1)).isoformat(),
                           "captured_at":when.isoformat(),"factors":{"total":{"scored":2}}})
        for member in (path, scores, folder):
            os.utime(member, (when.timestamp(), when.timestamp()))
        return path

    def run_at(self, now=None):
        now = now or self.now
        return check.inspect(self.root,self.panel,self.legacy,now,clock=lambda:now)

    def panel_ready(self):
        for ledger in (self.legacy,self.panel):
            folder = ledger/"timely"/str(self.day)
            folder.mkdir(parents=True)
            (folder/"manifest.json").touch()

    def test_closed_unknown_deadline_and_no_database(self):
        with patch.object(check,"AShareDailyLoader") as loader:
            self.assertEqual(self.run_at(self.now-timedelta(days=1))["status"],"SCHEDULED_CLOSED")
            self.assertEqual(self.run_at(self.now.replace(year=2027,month=1,day=4))["reason"],"EXCHANGE_SCHEDULE_UNCONFIRMED")
            result = self.run_at(self.now.replace(hour=9,minute=15))
            self.assertEqual(result["sources"][self.v1]["reason"], "AUCTION_CUTOFF_PASSED")
            loader.assert_not_called()

    def test_completed_sources_do_not_load_database_or_rescore(self):
        first,second = [self.manifest(s) for s in (self.v1,self.v2)]
        before = (hash_file(first),hash_file(second))
        with patch.object(check,"AShareDailyLoader") as loader, patch.object(check.scores,"capture") as capture:
            result = self.run_at()
            loader.assert_not_called()
            capture.assert_not_called()
        self.assertEqual(result["status"],"COMPLETE")
        self.assertEqual(before,(hash_file(first),hash_file(second)))

    def test_one_missing_source_snapshot_then_only_missing_list_published(self):
        self.panel_ready()
        first=self.manifest(self.v1)
        before=hash_file(first)
        fresh=self.root/"fresh.json"
        fresh.write_text("{}")
        observation = {"status":"ARCHIVED","manifest":str(fresh)}
        rec = {"phase":"preopen","target_session":str(self.target)}
        outputs = iter([False, True])
        def capture(*args, **kwargs):
            if next(outputs):
                self.manifest(self.v2)
            return {"status":"SOURCE_OUTCOMES"}
        with patch.object(check,"AShareDailyLoader"), patch.object(check.scores,"capture",side_effect=capture), \
             patch.object(check.snapshots,"verified",return_value=rec), \
             patch.object(check.scores,"snapshot_visible",return_value=True), \
             patch.object(check.snapshots,"capture",return_value=observation) as snap:
            result=self.run_at()
        snap.assert_called_once()
        self.assertEqual(result["status"],"COMPLETE")
        self.assertEqual(result["already_published"],[self.v1])
        self.assertEqual(hash_file(first),before)

    def test_incomplete_or_too_late_observation_cannot_publish(self):
        self.panel_ready()
        with patch.object(check,"AShareDailyLoader"), patch.object(check.scores,"capture",return_value={}) as score, \
             patch.object(check.snapshots,"capture",return_value={"manifest":"unused"}), \
             patch.object(check.snapshots,"verified",return_value={"phase":"preopen"}), \
             patch.object(check.scores,"snapshot_visible",return_value=False):
            found=self.run_at()
        self.assertEqual(found["sources"][self.v2]["reason"],"SNAPSHOT_TIME_OR_TARGET_UNVERIFIED")
        self.assertEqual(score.call_count,1)

    def test_missing_previous_formal_abstains_without_using_stale_panel(self):
        self.manifest(self.v1)
        with patch.object(check,"AShareDailyLoader"), patch.object(check.scores,"capture") as score, \
             patch.object(check.snapshots,"capture",side_effect=ValueError(
                "No verified latest formal session before the scheduled opening auction")):
            result=self.run_at()
        score.assert_not_called()
        self.assertEqual(result["sources"][self.v1]["status"],"PUBLISHED")
        self.assertEqual(result["sources"][self.v2]["reason"],"LATEST_FORMAL_SESSION_OR_PREOPEN_TIME_UNCONFIRMED")

    def test_reject_late_or_changed_published_artifact(self):
        path = self.manifest(self.v1)
        score = path.parent/"scores.parquet"
        score.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"integrity"):
            self.run_at()
