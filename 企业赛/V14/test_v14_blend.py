"""Check exact line selection and serialized teacher reference semantics."""
import unittest
from types import SimpleNamespace

import numpy as np

import blend14


class ErrorLineTest(unittest.TestCase):
    def test_minimum_of_squared_error_is_a_candidate_share(self):
        reference=np.full((120,1),60.)
        z=blend14.ErrorLine(np.full(120,50.),np.repeat("known",120),
                            reference,np.full((120,1),65.))
        self.assertEqual(z.shares(np.full((120,1),20.),"mean"),(.125,.25))

    def test_supported_weak_cell_limits_a_profitable_pooled_direction(self):
        reference=np.full((120,1),20.)
        static=np.r_[np.full(60,20.),np.full(60,25.)][:,None]
        line=blend14.ErrorLine(np.zeros(120),np.repeat(("weak","strong"),60),reference,static)
        changed=np.r_[np.full(60,25.),np.zeros(60)][:,None]
        self.assertEqual(line.shares(changed,"mean"),(.25,.5))
        self.assertEqual(line.shares(changed,"cells"),())

    def test_teacher_reference_does_not_capture_a_nested_parent(self):
        model=SimpleNamespace(mean=np.zeros(1),scale=np.ones(1),meta={"task":"regression"},
                             params={k:np.arange(2.) for k in blend14.PARAMS})
        teacher=blend14.snapshot(model,{"life":np.asarray(2.)})
        before=teacher["blend_model_w1"].copy()
        mixed={**teacher,"blend_share":np.asarray(.25)}
        model.params["w1"][0]=20.
        nested=blend14.snapshot(model,mixed)
        ref, head=blend14.teacher(model,nested)
        np.testing.assert_array_equal(ref.params["w1"],before)
        self.assertEqual(head["life"],2.)
        self.assertNotIn("blend_share",head)


if __name__=="__main__":
    unittest.main()
