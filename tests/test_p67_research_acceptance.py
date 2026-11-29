import unittest

from ashare.p67_research_acceptance import cohort_window, fund_metrics, recovery_state


class ResearchAcceptanceTests(unittest.TestCase):
    def test_overdue_cohort_distinguishes_stale_evaluation_and_missing_session(self):
        sample = {"signal": "2026-11-27", "exit": "2026-12-07", "window_status": "READY"}
        calendar = {"status": "CURRENT", "missing_formal": []}
        self.assertEqual(cohort_window(sample, calendar, sample["exit"], None),
                         ("EVALUATION_BEHIND_EXIT", []))
        self.assertEqual(cohort_window(sample, calendar | {"status": "STALE"}, sample["exit"], sample["exit"]),
                         ("CALENDAR_REVIEW_PENDING", []))
        gap = ["2026-12-02"]
        self.assertEqual(cohort_window(sample, calendar | {"missing_formal": gap}, sample["exit"], None),
                         ("MISSING_PLANNED_FORMAL_SESSION", gap))

    def test_recovery_uses_both_formal_lanes_and_due_date(self):
        self.assertEqual(recovery_state("2026-11-27","2026-12-07",["2026-11-13"],[0,0]),"WAITING_FOR_CLEAN_WINDOW")
        self.assertEqual(recovery_state("2026-12-07",None,[],[100,0]),"DUE_REVIEW_ZERO_OR_PARTIAL")
        self.assertEqual(recovery_state("2026-12-07",None,[],[100,110]),"TIMELY_SCORES_OBSERVED")
        self.assertEqual(recovery_state("2026-12-07",None,[],[None,0]),"CAPTURE_MISSING")

    def test_first_cohort_preserves_missing_fields_and_cutoffs(self):
        def metrics(value):
            return {"eligible":200,"label_coverage":.9,"top":{k:{"mean":value} for k in ("10","20")}}
        values={"factor":metrics(.03),"paired_factor":metrics(.02),"paired_ma20":metrics(.01)}
        spec={"scored":200}
        self.assertAlmostEqual(fund_metrics(values,spec,"READY")["paired_top_k_excess_over_ma20"]["20"],.01)
        self.assertIsNone(fund_metrics(values,spec,"MISSING_PLANNED_FORMAL_SESSION")["metrics"])
        self.assertIsNone(fund_metrics(values,spec | {"unavailable_field":True},"READY")["metrics"])
        values["factor"]["label_coverage"]=.6
        self.assertEqual(fund_metrics(values,spec,"READY")["status"],"INSUFFICIENT_LABELS_OR_SCORES")
