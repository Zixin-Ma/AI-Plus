"""Regression checks for the newly clarified stage-end and resource formulas."""
import unittest

import objective_rules as rules


class OfficialPartialScoreTest(unittest.TestCase):
    def test_two_metric_directions_and_equal_reference(self):
        self.assertAlmostEqual(rules.stage_gain("A", .6, .8, .7), .5)
        self.assertEqual(rules.stage_gain("C", 100, 80, 90), .5)
        self.assertEqual(rules.stage_gain("B", 100, 80, 105), -.25)
        with self.assertRaises(ValueError):
            rules.stage_gain("C", 100, 100, 90)

    def test_packet_means_and_minima_are_clipped_after_aggregation(self):
        score = rules.performance_points({"A":[.6],"B":[.3],"C":[-.1]})
        self.assertAlmostEqual(score["drift_points"], 4.5)
        self.assertAlmostEqual(score["worst_stage_points"], 1.5)
        self.assertAlmostEqual(score["combined_gain"], .8/3.)
        checked = rules.performance_points({"A":[-.2,1.9],"B":[.3],"C":[-.1]})
        self.assertAlmostEqual(checked["drift_points"], 5.75)
        self.assertAlmostEqual(checked["worst_stage_points"], .5)

    def test_endpoint_uses_its_last_selected_artifact_not_earlier_peak(self):
        rows = [{"stage":0,"round":1,"static":[100,60],"metrics":[80,66],"stage_gain":.2},
                {"stage":0,"round":2,"static":[100,60],"metrics":[105,59],"stage_gain":-.05},
                {"stage":1,"round":3,"static":[100,60],"metrics":[95,54],"stage_gain":.1}]
        endpoints = rules.stage_endpoints("B", rows)
        self.assertEqual([r["round"] for r in endpoints], [2,3])
        self.assertEqual([r["static_relative_change"] for r in endpoints], [-.05,.1])

    def test_cost_and_efficiency_rank_buckets(self):
        self.assertAlmostEqual(rules.compute_cost(3600, 0, 20000, 500), 1.52)
        scores = list(range(10,0,-1))
        got = [rules.resource_points(x,[other for other in scores if other!=x])[0] for x in scores]
        self.assertEqual(got, [5,5,4,4,3,3,2,2,1,1])
        self.assertEqual(rules.resource_points(.2,[]), (5,1.))
        self.assertEqual(rules.resource_points(.2,[.2,.2,.1]), (4,2.))
        self.assertEqual(rules.resource_points(0.,[0.]), (0,None))

    def test_unsettled_evidence_cannot_produce_positive_resource_points(self):
        data = {"packages": {task:[dict(stage_id=1,baseline=.5,reference=.75,actual=.625)] if task=="A"
                             else [dict(stage_id=1,baseline=100,reference=80,actual=90)] for task in "ABC"}}
        self.assertIsNone(rules.score_report(data)["resource_points"])
        data["usage"] = dict(cpu_core_seconds=3600,gpu_seconds=0,settled_tokens=0,released_labels=1000)
        data["other_best_efficiencies"] = [.9,.25,.1]
        checked = rules.score_report(data)
        self.assertAlmostEqual(checked["efficiency"], .25)
        self.assertEqual(checked["resource_rank"], 2.5)
        self.assertEqual(checked["resource_points"], 3)
        test = rules.performance_points({"A":[.2], "B":[.1], "C":[-.3+1.e-13]})
        self.assertEqual(test["combined_gain"], 0.)
