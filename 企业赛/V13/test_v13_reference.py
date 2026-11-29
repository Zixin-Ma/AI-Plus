"""Guard exact bounded expert mixtures, old artifacts, and non-growing references."""
import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import contest_submission as harness
import engine
import expert_mix
import guard
from serving import prepare

HERE=Path(__file__).resolve().parent
PUBLIC=HERE.parents[1]/"校赛/work"


class ExpertReferenceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        cls.model=harness.Model.load(PUBLIC/"C/checkpoint.npz")
        with (PUBLIC/"C/public/train.jsonl").open()as file:
            rows=[json.loads(next(file))for _ in range(384)]
        cls.x,cls.y,_=harness.projection(rows,cls.model,"C")
        cls.head=engine.fit_neural(cls.model,cls.x,cls.y,limit=384,epochs=1,width=8,curvature=False)
        cls.teacher=copy.deepcopy(cls.model)
        cls.teacher.params["b2"]+=.12
        cls.teacher_head=guard.freeze(dict(cls.head,life_offset=np.asarray(2.)),cls.model,.65)

    def test_mixture_matches_both_experts_and_both_inference_paths(self):
        snapshot=expert_mix.reference(self.teacher,self.teacher_head)
        student=harness.values("C",self.model,self.head,self.x[:32])
        teacher=harness.values("C",self.teacher,self.teacher_head,self.x[:32])
        for share in (0.,.125,.25,.5,1.):
            with self.subTest(share=share):
                head=expert_mix.attach(self.head,snapshot,share)
                expected=share*student+(1.-share)*teacher
                np.testing.assert_allclose(harness.values("C",self.model,head,self.x[:32]),expected,atol=1e-12)
                infer=prepare("C",self.model,head)
                actual=np.array([infer(row)["value"]for row in self.x[:32]])[:,None]
                np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=1e-12)

    def test_reference_is_copied_before_the_parent_is_mutated(self):
        source=copy.deepcopy(self.teacher)
        snapshot=expert_mix.reference(source,self.teacher_head)
        saved=snapshot["mentor_model_b2"].copy()
        source.params["b2"]+=100.
        np.testing.assert_array_equal(snapshot["mentor_model_b2"],saved)

    def test_repeated_updates_keep_one_fixed_reference(self):
        snapshot=expert_mix.reference(self.teacher,self.teacher_head)
        first=expert_mix.attach(self.head,snapshot,.25)
        second=expert_mix.attach(self.head,expert_mix.reference(self.model,first),.5)
        self.assertEqual(set(first),set(second))
        np.testing.assert_array_equal(first["mentor_model_b2"],second["mentor_model_b2"])
        self.assertFalse(any(key.startswith("mentor_head_mentor_")for key in second))

    def test_npz_roundtrip_keeps_the_exact_predictor(self):
        head=expert_mix.attach(self.head,expert_mix.reference(self.teacher,self.teacher_head),.25)
        with TemporaryDirectory(dir=HERE.parent/"work/v13")as folder:
            target=Path(folder)/"head.npz"
            np.savez_compressed(target,**head)
            loaded=harness.load_head(target)
            np.testing.assert_array_equal(harness.values("C",self.model,loaded,self.x[:12]),
                                          harness.values("C",self.model,head,self.x[:12]))

    def test_outer_offset_ramp_and_static_guard_have_explicit_order(self):
        snapshot=expert_mix.reference(self.teacher,self.teacher_head)
        rows=self.x[:24]
        student=harness.values("C",self.model,self.head,rows)
        teacher=harness.values("C",self.teacher,self.teacher_head,rows)
        teacher_infer=prepare("C",self.teacher,self.teacher_head)
        teacher_one=np.array([teacher_infer(row)["value"]for row in rows])[:,None]
        anchor=harness.values("C",self.model,{},rows)
        for share in (0.,.25,1.):
            for weight in (0.,.45,1.):
                for offset in (-4.,4.):
                    with self.subTest(share=share,weight=weight,offset=offset):
                        head=expert_mix.attach(self.head,snapshot,share)
                        head.update(life_offset=np.asarray(offset),life_ramp=np.asarray([20.,90.]))
                        head=guard.freeze(head,self.model,weight)
                        fraction=np.clip((student-20.)/70.,0.,1.)
                        shifted=np.maximum(student+offset*fraction,0.)
                        wrapped=weight*shifted+(1.-weight)*anchor
                        expected=share*wrapped+(1.-share)*teacher
                        np.testing.assert_allclose(harness.values("C",self.model,head,rows),
                                                   expected,atol=1e-11,rtol=1e-12)
                        if share==0.:
                            np.testing.assert_array_equal(
                                harness.values("C",self.model,head,rows),teacher)
                        infer=prepare("C",self.model,head)
                        actual=np.array([infer(row)["value"]for row in rows])[:,None]
                        np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=1e-12)
                        if share==0.:
                            np.testing.assert_array_equal(actual,teacher_one)

    def test_snapshot_isolates_metadata_scaler_and_teacher_correction(self):
        source=copy.deepcopy(self.teacher)
        correction=copy.deepcopy(self.teacher_head)
        source.meta["target_mean"]+=11.
        source.mean=source.mean+.2
        source.scale=source.scale*1.1
        expected=harness.values("C",source,correction,self.x[:24])
        snapshot=expert_mix.reference(source,correction)
        source.meta["target_mean"]+=100.
        source.mean+=100.
        source.scale*=10.
        source.params["w1"]+=10.
        correction["life_offset"]+=100.
        correction["ref_b2"]+=100.
        head=expert_mix.attach(self.head,snapshot,0.)
        np.testing.assert_allclose(harness.values("C",self.model,head,self.x[:24]),
                                   expected,atol=0.,rtol=0.)

    def test_complete_artifact_roundtrip_keeps_teacher_and_outer_guard(self):
        head=expert_mix.attach(self.head,expert_mix.reference(self.teacher,self.teacher_head),.25)
        head.update(life_offset=np.asarray(-3.),life_ramp=np.asarray([20.,90.]))
        head=guard.freeze(head,self.model,.45)
        expected=harness.values("C",self.model,head,self.x[:24])
        with TemporaryDirectory(dir=HERE.parent/"work/v13")as folder:
            folder=Path(folder)
            self.model.save(folder/"checkpoint.npz")
            np.savez_compressed(folder/"reference.npz",**self.model.params)
            np.savez_compressed(folder/"head.npz",
                                **{key:value for key,value in head.items()if not key.startswith("ref_")})
            model,restored,_=harness.artifact(folder)
            np.testing.assert_array_equal(harness.values("C",model,restored,self.x[:24]),expected)
            teacher,correction=expert_mix.restore(model,restored)
            self.assertEqual(teacher.meta,self.teacher.meta)
            for key in ("w1","b1","w2","b2"):
                np.testing.assert_array_equal(teacher.params[key],self.teacher.params[key])
            np.testing.assert_array_equal(teacher.mean,self.teacher.mean)
            np.testing.assert_array_equal(teacher.scale,self.teacher.scale)
            np.testing.assert_array_equal(harness.values("C",teacher,correction,self.x[:24]),
                                          harness.values("C",self.teacher,self.teacher_head,self.x[:24]))
            infer=prepare("C",model,restored)
            actual=np.array([infer(row)["value"]for row in self.x[:24]])[:,None]
            np.testing.assert_allclose(actual,expected,atol=1e-10,rtol=1e-12)

    def test_invalid_or_recursive_references_are_rejected(self):
        with self.assertRaises(ValueError):
            expert_mix.attach(self.head,{},1.1)
        head=expert_mix.attach(self.head,expert_mix.reference(self.teacher,self.teacher_head),.25)
        head["mentor_head_mentor_share"]=np.asarray(.2)
        with self.assertRaises(ValueError):
            expert_mix.restore(self.model,head)


if __name__=="__main__":
    unittest.main()
