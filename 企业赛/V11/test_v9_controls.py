"""Checks at policy boundaries exposed by the V8 production receipts."""
import unittest

import numpy as np

import contest_submission as harness
from guard import log_nasa_cost
from policy import final_request


class TailAndReviewChecks(unittest.TestCase):
    def test_exact_nasa_objective_matches_in_normal_range(self):
        y = np.array([120., 50., 25., 80.])
        prediction = np.array([[92.], [61.], [25.], [84.]])
        error = prediction[:, 0] - y
        direct = np.expm1(np.maximum(error / 10., -error / 13.)).mean()
        self.assertAlmostEqual(log_nasa_cost(y, prediction), np.log1p(direct))
        self.assertTrue(np.isfinite(log_nasa_cost(y, prediction + 10000)))

    def test_c_tail_regression_can_veto_small_rmse_improvement(self):
        parent = dict(primary=47.06135, floor=.07675, tail_log_risk=11.)
        candidate = dict(primary=46.91770, floor=.08083, tail_log_risk=11.19414, memory_loss=.00733)
        self.assertFalse(harness.eligible("C", parent, candidate))

    def test_c_tail_rescue_is_bounded_by_rmse_and_memory(self):
        parent = dict(primary=47.15897, floor=.08017, tail_log_risk=12.)
        candidate = dict(primary=47.32155, floor=.08108, tail_log_risk=11.25106,
                         memory_loss=.02273, allowed=True)
        self.assertTrue(harness.eligible("C", parent, candidate))
        prompt = final_request("C", {}, {"parent": parent, "candidate": candidate})[0]["content"]
        self.assertIn("NASA savings % +52", prompt)
        self.assertIn("Measured preference candidate", prompt)
        self.assertFalse(harness.eligible("C", parent, dict(candidate, primary=48.)))
        self.assertFalse(harness.eligible("C", parent, dict(candidate, memory_loss=.11)))

    def test_small_positive_f1_is_presented_with_direction_and_units(self):
        parent = dict(primary=.9765848, floor=0., allowed=True)
        candidate = dict(primary=.9783283, floor=-.00317, allowed=True)
        prompt = final_request("A", {}, {"parent": parent, "candidate": candidate})[0]["content"]
        self.assertIn("macro F1 pp +0.174", prompt)
        self.assertIn("worst-group gain pp -0.32", prompt)
        self.assertIn("Measured preference candidate", prompt)

    def test_repeat_followup_requires_exact_input_and_same_parent(self):
        previous = dict(method="refit", deployed="parent", stable_followup=False,
                        training_signature="train", validation_signature="val",
                        evaluated_parent="checkpoint", scores={"candidate":{"allowed":False}})
        check = harness.stable_engine_followup
        self.assertTrue(check(previous, "train", "val", "checkpoint", True))
        self.assertFalse(check(previous, "replacement", "val", "checkpoint", True))
        self.assertFalse(check(previous, "train", "changed", "checkpoint", True))
        self.assertFalse(check(previous, "train", "val", "history", True))
        self.assertFalse(check(previous, "train", "val", "checkpoint", False))
        self.assertFalse(check(dict(previous, stable_followup=True), "train", "val", "checkpoint", True))
