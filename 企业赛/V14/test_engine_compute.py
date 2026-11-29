"""Regression tests for exact engine computation reuse, without private data files."""
import importlib.util
import io
from pathlib import Path
import unittest

import numpy as np

import engine
from baseline_model import Model


class EngineComputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng=np.random.default_rng(813)
        cls.x=rng.normal(size=(512,7))
        cls.y=np.maximum(1.,80.+12.*cls.x[:,0]-4.*cls.x[:,1])
        cls.model=Model("regression",[f"x{i}"for i in range(7)],[],
                        cls.x,cls.y,hidden=8)
        cls.head=engine.fit_neural(cls.model,cls.x,cls.y,limit=512,epochs=2,width=8)
        cls.head.update(ord_out=rng.normal(0.,.1,(8,3)),ord_bias=np.zeros(3))
        group,hidden=engine._ordinal_hidden(cls.model,cls.head,cls.x[:8])
        prior=engine._predict_prior(cls.model,cls.head,cls.x[:8])
        width=engine._ordinal_basis(cls.head,prior,group,hidden).shape[1]
        cls.head["ord_coef"]=rng.normal(0.,.02,width)
        cls.head.update(risk_knots=np.asarray([0.,40.,80.,120.,200.]),
                        risk_offsets=np.asarray([.2,-.1,.3,-.4,0.]))
        cls.anchor={"anchor_"+key:cls.model.params[key]for key in("w1","b1","w2","b2")}
        path=Path(__file__).resolve().parent.parent/"V12/engine.py"
        spec=importlib.util.spec_from_file_location("engine_before_compute_reuse",path)
        cls.reference=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.reference)

    def test_exact_ordinal_legacy_and_serialized_heads(self):
        legacy={key:value for key,value in self.head.items()if not key.startswith("ord_")}
        stream=io.BytesIO()
        np.savez(stream,**self.head)
        stream.seek(0)
        with np.load(stream,allow_pickle=False)as archive:
            restored={name:archive[name]for name in archive.files}
        variants=(self.x[:1],self.x[:127],self.x,
                  np.vstack((self.x[:8],np.full((1,7),1.e6),np.full((1,7),-1.e6))))
        for head in(self.head,legacy,restored):
            for rows in variants:
                with self.subTest(ordinal="ord_coef"in head,rows=len(rows)):
                    expected=self.reference.predict(self.model,head,rows)
                    actual=engine.predict(self.model,head,rows)
                    np.testing.assert_array_equal(actual,expected)

    def test_ordinal_backbone_computed_once(self):
        bound=self.model.predict
        calls=[]
        def counted(rows):
            calls.append(1)
            return bound(rows)
        self.model.predict=counted
        try:
            before=self.reference.predict(self.model,self.head,self.x[:127])
            self.assertEqual(len(calls),2)
            calls.clear()
            after=engine.predict(self.model,self.head,self.x[:127])
            self.assertEqual(len(calls),1)
            np.testing.assert_array_equal(before,after)
        finally:
            self.model.predict=bound

    def test_anchor_twins_and_mentor_shallow_copies_reuse(self):
        heads=[dict(self.head,**self.anchor,anchor_mix=np.asarray(alpha))
               for alpha in(.25,.65)for _ in range(4)]
        for rows in(self.x[:1],self.x[:127],self.x):
            cache=engine.CandidatePredictionCache(self.model)
            for head in heads:
                np.testing.assert_array_equal(cache.predict(head,rows),
                    self.reference.predict(self.model,head,rows))
            self.assertEqual(len(cache.cores),1)
            self.assertEqual(len(cache.anchors),1)
            self.assertFalse(next(iter(cache.cores.values())).flags.writeable)
            self.assertFalse(next(iter(cache.anchors.values())).flags.writeable)

    def test_distinct_core_input_and_anchor_identities(self):
        rows=self.x[:127]
        head=dict(self.head,**self.anchor,anchor_mix=np.asarray(.25))
        cache=engine.CandidatePredictionCache(self.model)
        cache.predict(head,rows)
        changed=dict(head,output=head["output"].copy())
        np.testing.assert_array_equal(cache.predict(changed,rows),engine.predict(self.model,changed,rows))
        self.assertEqual(len(cache.cores),2)
        self.assertEqual(len(cache.anchors),1)
        changed=dict(head,anchor_w1=head["anchor_w1"]+1.e-4)
        np.testing.assert_array_equal(cache.predict(changed,rows),engine.predict(self.model,changed,rows))
        self.assertEqual(len(cache.cores),2)
        self.assertEqual(len(cache.anchors),2)
        copied_rows=rows.copy()
        np.testing.assert_array_equal(cache.predict(head,copied_rows),engine.predict(self.model,head,copied_rows))
        self.assertEqual(len(cache.cores),3)
        self.assertEqual(len(cache.anchors),3)
        # The cache strongly retains the exact row/array objects while its keys are live.
        self.assertTrue(any(item[0]is copied_rows for item in cache.keepalive))

    def test_plain_then_anchor_and_predictions_do_not_mutate(self):
        head=dict(self.head,**self.anchor,anchor_mix=np.asarray(.25))
        plain={key:value for key,value in head.items()if key!="anchor_mix"}
        rows=self.x[:127]
        protected=[rows,self.model.mean,self.model.scale,*self.model.params.values(),
                   *[value for value in head.values()if isinstance(value,np.ndarray)]]
        copies=[value.copy()for value in protected]
        cache=engine.CandidatePredictionCache(self.model)
        np.testing.assert_array_equal(cache.predict(plain,rows),engine.predict(self.model,plain,rows))
        np.testing.assert_array_equal(cache.predict(head,rows),engine.predict(self.model,head,rows))
        self.assertEqual(len(cache.cores),1)
        self.assertEqual(len(cache.anchors),1)
        for actual,old in zip(protected,copies):np.testing.assert_array_equal(actual,old)


if __name__=="__main__":
    unittest.main()
