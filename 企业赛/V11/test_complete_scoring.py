"""Exercise recovery boundaries and final-artifact retention for the full 35-point rule."""
import unittest

from objective_rules import event_points, historical_ratio, history_points, recovery_events, score_report


class StageRecoveryTests(unittest.TestCase):
    def test_recovery_uses_pre_drift_actual_and_stops_before_next_event(self):
        metrics=[.80,.64,.72,.60,.68]
        events=recovery_events("A",metrics,[1,3])
        self.assertEqual([e["recovered_at"] for e in events],[2,2])
        self.assertEqual(event_points(events),2.5)
        blocked=recovery_events("A",[.80,.64,.81],[1,2])
        self.assertIsNone(blocked[0]["recovered_at"])
        self.assertEqual(blocked[1]["recovered_at"],1)
        self.assertEqual(event_points(recovery_events("A",[.80,.60],[])),5)

    def test_error_ratio_recovers_at_tolerance_boundary(self):
        events=recovery_events("B",[90.,101.,100.],[1])
        self.assertEqual(events[0]["recovered_at"],2)
        events=recovery_events("C",[90.,101.,104.],[1])
        self.assertIsNone(events[0]["recovered_at"])

    def test_retention_based_on_same_rows_and_saturates_at_95_percent(self):
        self.assertEqual(historical_ratio("A",0.,.32),1.)
        self.assertEqual(historical_ratio("C",16.,0.),1.)
        self.assertAlmostEqual(historical_ratio("B",90.,100.),.90)
        self.assertAlmostEqual(historical_ratio("A",.80,.72),.90)
        self.assertAlmostEqual(history_points([.95,.90]),2.5*(1+.90/.95))

    def test_full_score_requires_explicit_history_and_drift_and_rank(self):
        stage={"stage_id":"s0","baseline":100.,"reference":80.,"actual":90.}
        report={"packages":{"A":[dict(stage,baseline=.50,reference=1.,actual=.75)],
                            "B":[stage],"C":[stage]},
                "drift_event_stages":{task:[] for task in "ABC"},
                "historical_batches":{task:[{"then":.9,"final":.9}] for task in "ABC"},
                "usage":{"cpu_core_seconds":3600,"gpu_seconds":0,"settled_tokens":0,"released_labels":0}}
        self.assertIsNone(score_report(report)["total_out_of_35"])
        report["other_best_efficiencies"]=[]
        s=score_report(report)
        self.assertEqual(s["recovery_points"],5.)
        self.assertEqual(s["retention_points"],5.)
        self.assertEqual(s["resource_points"],5)
        self.assertEqual(s["total_out_of_35"],25.)


class AuditCoverageTest(unittest.TestCase):
    def test_whole_engine_holdout_covers_unselected_condition(self):
        from benchmark import codes, partitions

        seed = 504
        units = [i for i in range(40)
                 if codes(("enterprise11-unit", seed, ("FD003", i))) % 4 != 0][:3]
        rows = [{"meta": {"source_subset":"FD003", "unit":unit, "cycle":cycle}}
                for unit in units for cycle in range(1,17)]
        _, _, held = partitions(rows, "C", seed)
        self.assertEqual(int(held.sum()), 16)
        for block in held.reshape(len(units),16):
            self.assertTrue(block.all() or not block.any())
