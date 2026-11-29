"""Regression fixtures from the incremental NASA selection failure mode."""
import unittest
from unittest.mock import patch

import numpy as np

import contest_submission as harness
from guard import SignedTailPanel


class TestTailPolicy(unittest.TestCase):
    def test_small_visible_rmse_gain_no_longer_buy_seven_percent_nasa_regression(self):
        parent = {"tail_log_risk": 11.018716118964095}
        second = {"tail_log_risk": 11.096591738766751}
        with patch.object(harness,"NASA_POLICY","legacy"):
            self.assertTrue(harness.nasa_noninferior(parent,second,.003844))
        with patch.object(harness,"NASA_POLICY","tight"):
            self.assertFalse(harness.nasa_noninferior(parent,second,.003844))

    def test_fixed_reference_allows_real_rollback_towards_it(self):
        parent = {"tail_log_risk": 12.60,"fixed_tail_risk":12.}
        with patch.object(harness,"NASA_POLICY","anchor"):
            self.assertFalse(harness.nasa_noninferior(parent,{"tail_log_risk":12.59},.001))
            self.assertTrue(harness.nasa_noninferior(parent,{"tail_log_risk":12.30},.001))

    def test_condition_side_can_expose_hidden_compensation_in_total(self):
        parent = {"tail_log_risk":10.,"signed_tail":[4.,1.]}
        candidate = {"tail_log_risk":9.98,"signed_tail":[4.8,.8]}
        with patch.object(harness,"NASA_POLICY","strata"):
            self.assertFalse(harness.nasa_noninferior(parent,candidate,.001))

    def test_supported_signed_cells_stay_finite_at_large_exponents(self):
        x = np.arange(150,dtype=float)[:,None]
        panel = SignedTailPanel(x[:,0], np.repeat("regime",150), x)
        self.assertEqual(panel.score(x), [0.]*len(panel.score(x)))
        got=panel.score(x+10000.)
        self.assertGreater(max(got),900)
        self.assertTrue(np.isfinite(got).all())

    def test_first_adopted_expert_must_exist_in_history_and_host_artifacts(self):
        cfg = {"deployed":"candidate","head_family":"engine"}
        rows = [{"configuration":{"deployed":"parent"},"selected_artifact_id":"static"},
                {"configuration":cfg,"selected_artifact_id":"first"},
                {"configuration":cfg,"selected_artifact_id":"later"}]
        self.assertEqual(harness.initial_approved_engine(rows,{"first","later"}),"first")
        self.assertEqual(harness.initial_approved_engine(rows,{"later"}),"later")
        self.assertIsNone(harness.initial_approved_engine(rows,{"static"}))
