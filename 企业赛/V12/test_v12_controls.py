"""Protect distinct development controls from accidental route dispatch overlap."""
from types import SimpleNamespace
import unittest

from selection_study import configure


class RouteConfigurationChecks(unittest.TestCase):
    def test_refinements_have_distinct_step_and_risk_settings(self):
        cases = {
            "retryhalf": (.5, "tight"),
            "retryanchor": (.25, "anchor"),
            "retrystrata": (.25, "strata"),
        }
        for route, expected in cases.items():
            with self.subTest(route=route):
                state = SimpleNamespace(ENGINE_RETRY_SCALE=1., NASA_POLICY="tight", PAIRED_RISK={})
                configure(state, route)
                self.assertEqual((state.ENGINE_RETRY_SCALE,state.NASA_POLICY), expected)
                self.assertEqual(state.PAIRED_RISK, {})

    def test_combined_and_paired_controls_preserve_their_scopes(self):
        a=SimpleNamespace(PAIRED_RISK={}, ENGINE_NASA_WEIGHT=.025, MAX_RESCUE_RMSE_COST=.005)
        configure(a,"combined")
        self.assertEqual((a.ENGINE_RETRY_SCALE,a.ENGINE_NASA_WEIGHT,a.MAX_RESCUE_RMSE_COST),(.25,.005,.001))
        self.assertEqual(a.PAIRED_RISK,{})
        b=SimpleNamespace(ENGINE_NASA_WEIGHT=.025)
        configure(b,"pairedretry")
        self.assertEqual(b.ENGINE_RETRY_SCALE,.25)
        self.assertEqual(b.PAIRED_RISK,{"C":("relative",.35)})
        self.assertEqual(b.ENGINE_NASA_WEIGHT,.025)


if __name__=="__main__":
    unittest.main()
