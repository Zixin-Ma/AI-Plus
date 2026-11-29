"""Checks for one authorized trial, predecessor waiting, and formal quota preservation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import platform_trial as platform


class TrialLaunchChecks(unittest.TestCase):
    def test_uncertain_prior_request_cannot_be_resubmitted(self):
        with TemporaryDirectory(dir=platform.qualify.OUT) as directory:
            root=Path(directory)
            (root/"trial-request.json").write_text("{}")
            with patch.object(platform,"OUT",root), patch.object(platform,"locate_trial",return_value=None), \
                 patch.object(platform,"request") as request:
                with self.assertRaisesRegex(RuntimeError,"already issued"):
                    platform.start_trial(Mock(),"submission","digest")
                request.assert_not_called()

    def test_existing_trial_is_recovered_without_another_post(self):
        prior={"id":"existing","mode":"trial"}
        with patch.object(platform,"locate_trial",return_value=prior), \
             patch.object(platform,"write") as write,patch.object(platform,"request") as request:
            platform.start_trial(Mock(),"submission","digest")
            write.assert_called_once_with("run.json",prior)
            request.assert_not_called()

    def test_pending_predecessor_is_observed_until_terminal(self):
        first={"id":"earlier","mode":"trial","status":"running","progress":{"round":9}}
        last={"id":"earlier","mode":"trial","status":"completed"}
        session=Mock()
        session.get.return_value=SimpleNamespace(ok=True,json=lambda:{"report":{}})
        with patch.object(platform,"request",side_effect=[{"items":[first]},{"items":[last]}]) as request, \
             patch.object(platform,"write") as write,patch.object(platform.time,"sleep") as sleep:
            result=platform.wait_for_predecessor(session,"earlier",45)
            self.assertEqual(result,last)
            self.assertEqual(request.call_count,2)
            self.assertTrue(all(call.args[1]=="GET"for call in request.call_args_list))
            sleep.assert_called_once_with(45)
            self.assertEqual(write.call_args.args[0],"predecessor-finished.json")

    def test_changed_formal_usage_is_detected(self):
        with patch.object(platform,"load",return_value={"formal_used":3}), \
             patch.object(platform,"request",return_value={"formal_usage":{"used":4}}):
            with self.assertRaisesRegex(ValueError,"Formal usage"):
                platform.formal_unchanged(Mock())


if __name__=="__main__":
    unittest.main()
