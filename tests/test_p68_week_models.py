from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from ashare.p4_action_pipeline import atomic_json
from ashare.p4_subset_inputs import hash_file
from ashare.p55_daily import parse_clock
from ashare.p68_week_models import collect, patch_expiry, recovery, reports_asof, rollup


def metrics(day="2026-11-30", **changes):
    return {"day":day, "formal":"True", "captured":"True", "signal_matured":"True",
            "exit_date":"2026-12-08", "candidates":"100.0", "predictions":"20", "labels":"18",
            "rank_ic":"0", "top20_full":"False", "top10_net_excess":"0.01",
            "top20_net_excess":"", "portfolio_net_excess":"", **changes}


class WeekModelTests(unittest.TestCase):
    def test_recovery_checks_archived_normalization_score_and_capture_clock(self):
        day = "2026-12-07"
        with TemporaryDirectory() as tmp:
            reports = Path(tmp)
            root = reports/"p6/run"
            panel = reports/"ashare_p5_follow/pfollow.yFSC8U/panel"
            folder = panel/"timely"/day
            folder.mkdir(parents=True)
            atomic_json(panel/"policy.json",{"dependencies":{"frozen":"yes"}})
            model = {"weights_sha256":"weight","mean":[0.],"scale":[1.]}
            windows = reports/"ashare_p5_next/pnext.bT5Erw/paired18/transformer"
            windows.mkdir(parents=True)
            scaler = windows/"scaler.npz"
            np.savez(scaler,mean=model["mean"],scale=model["scale"])
            atomic_json(windows/"transformer_preflight.json",{"scaler":{"file":scaler.name,
                        "fit_fold":"train","sha256":hash_file(scaler)}})
            pred = folder/"scores.parquet"
            pred.write_bytes(b"frozen fixture")
            src = folder/"manifest.json"
            atomic_json(src,{"formal_session":True,"prospective_eligible":True, "capture_kind":"TIMELY",
                "capture_started_at":day+"T18:02:00+08:00","committed_at":day+"T18:04:00+08:00",
                "uses_future_labels":False,"policy_sha256":hash_file(panel/"policy.json"),
                "models":{"factors18":{"weights_sha256":"weight","predictions_file":pred.name}}})
            daily = {"market":{"date":day},"source_files":{str(src):{"sha256":hash_file(src)}},
                "models":{"group_c":{"predictions":0},"factors18":{"source":str(src),"track":"PROSPECTIVE",
                "predictions":1,"model_sha256":"weight","predictions_sha256":hash_file(pred)}}}
            frame = pd.DataFrame({"score":[.03],"model_sha256":["weight"]})
            with patch("ashare.p68_week_models.enhanced",side_effect=lambda *args:{}), \
                 patch("ashare.p68_week_models.dependencies",return_value=(model,{"frozen":"yes"})), \
                 patch("ashare.p68_week_models.parquet_read",return_value=frame):
                self.assertTrue(recovery(root,daily)["verified_predictions"]["factors18"]["finite_scores"])
                frame.loc[0,"score"] = np.nan
                with self.assertRaisesRegex(ValueError,"score"):
                    recovery(root,daily)
                model["scale"] = [2.]
                with self.assertRaisesRegex(ValueError,"normalization"):
                    recovery(root,daily)

    def test_patch_expiry_requires_a_completed_run_and_detects_attempt_without_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root/"schedule-logs/2026-12-08"
            d.mkdir(parents=True)
            log = d/"post.1.log"
            log.write_text("2026-12-08T20:01:00+08:00 post EXIT=0\n")
            now = parse_clock("2026-12-08T20:02:00+08:00")
            self.assertEqual(patch_expiry(root,now)["status"],"NO_PATCH_ATTEMPT_IN_COMPLETED_POST_RUNS")
            with log.open("a") as file:
                file.write("2026-12-08T21:00:00+08:00 quote_patch_diagnostic START\n")
            self.assertEqual(patch_expiry(root,now)["post_expiry_attempt_logs"],[])
            self.assertEqual(patch_expiry(root,parse_clock("2026-12-08T21:01:00+08:00"))["status"],
                             "OUTSIDE_FROZEN_WINDOW")

    def test_zero_ic_and_partial_top20_are_distinct(self):
        state = rollup("absolute","OWN","ALL",{"2026-11-30":20},[metrics()],{"status":"CURRENT"})
        self.assertEqual(state["rank_ic_days"],1)
        self.assertEqual(state["mean_rank_ic"],0)
        self.assertEqual(state["full_top20_days"],0)
        self.assertIsNone(state["top20_net_excess"])
        self.assertEqual(state["label_coverage"],.9)
        self.assertEqual(state["prediction_coverage"],.2)

    def test_shifted_exit_or_market_gap_cannot_count_as_mature(self):
        for row, gap in ((metrics(),["2026-12-03"]), (metrics(exit_date="2026-12-09"),[])):
            state = rollup("rank","OWN","ALL",{"2026-11-30":20},[row],
                           {"status":"CURRENT","missing_formal":gap})
            self.assertEqual(state["excluded_maturity_windows"],1)
            self.assertEqual(state["mature_label_days"],0)
            self.assertIsNone(state["label_coverage"])
            self.assertEqual(state["predictions"],20)

    def test_common_empty_allows_independent_results_and_retains_zero_signals(self):
        now = parse_clock("2026-12-09T08:40:00+08:00")
        d = "2026-11-30"
        report = {"market":{"date":d}, "generated_at":d+"T20:00:00+08:00",
                  "models":{k:{"predictions":n,"track":"PROSPECTIVE","day":d,"formal":True,"model_sha256":k}
                            for k,n in (("excess",20),("group_c",0))},
                  "calendar":{"status":"CURRENT"}}
        row = metrics(lane="excess",track="PROSPECTIVE",scope="OWN",support_group="ALL",model_sha256="excess")
        with TemporaryDirectory() as tmp, patch("ashare.p68_week_models.reports_asof",return_value={d:report}), \
             patch("ashare.p68_week_models.audited_table",side_effect=[({},[row],None),({},[],None)]), \
             patch("ashare.p68_week_models.recovery",return_value={}):
            out = collect(Path(tmp),[d],now)
        get = {(v["model"],v["scope"]):v for v in out["rows"] if v["support_group"] == "ALL"}
        self.assertEqual(get["excess","OWN"]["rank_ic_days"],1)
        self.assertIsNone(get["excess","COMMON7"]["prediction_coverage"])
        self.assertEqual(get["group_c","OWN"]["timely_capture_days"],1)
        self.assertEqual(get["group_c","OWN"]["scored_days"],0)

    def test_visible_revision_cutoff_and_archive_integrity(self):
        day = "2026-11-27"
        now = parse_clock("2026-11-30T08:40:00+08:00")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for version,stamp in (("a", "2026-11-27T18:05:00+08:00"), ("b", "2026-12-01T18:05:00+08:00")):
                folder = root/"p66/daily/revisions"/day/version
                folder.mkdir(parents=True)
                payload = folder/"daily_research.json"
                atomic_json(payload,{"generated_at":stamp,"market":{"date":day}})
                atomic_json(folder/"report_files.json",{payload.name:hash_file(payload)})
            self.assertTrue(reports_asof(root,["2026-11-30"],now)[day]["generated_at"].startswith(day))
            (folder/"daily_research.json").write_text("changed")
            with self.assertRaises(ValueError):
                reports_asof(root,["2026-11-30"],now)


if __name__ == "__main__":
    unittest.main()
