import copy
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from experiments.private_corrected_guard.engine import CorrectedGuardOurs
from experiments.private_corrected_guard.run import cases, seal_result, verify_seal
from experiments.early_cluster_guard.engine import GuardedOurs
from experiments.external_pilot.design import config
from experiments.private_prior.training import log_prior, private_workload_epoch
from experiments.public_scaling.head import Head


class TrainingTests(unittest.TestCase):
    def test_resume_checksum_before_completion_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'run.json';path.write_text('{"value":1}')
            with self.assertRaises(ValueError):verify_seal(path)
            seal_result(path);verify_seal(path)
            path.write_text('{"value":2}')
            with self.assertRaises(ValueError):verify_seal(path)

    def make(self, y, strength):
        a=object.__new__(CorrectedGuardOurs)
        a.all_clients=True; a.strength=strength; a.until=200; a.guard_stats=[]
        a.counts=[np.bincount(y,minlength=3)]*6
        a.all_log_priors=[log_prior(y,3)]*6
        return a

    def test_matrix_full_duration(self):
        cc=cases(config('pilot'))
        self.assertEqual(len(cc),12)
        for p in ('iid','dirichlet_0.1'):
            corrected=[c for c in cc if c['partition']==p and c['all_clients']]
            self.assertEqual({c['strength'] for c in corrected},{0,.1,.5,1,2})
            self.assertTrue(all(c['until']==200 for c in corrected))

    def test_old_corrected_clients_bitwise(self):
        rng=np.random.default_rng(12);x=rng.normal(size=(23,4));y=np.arange(23)%3
        cfg=SimpleNamespace(classes=3,private_epochs=1,private_batch=128,head_lr=.1)
        for client in (0,3):
            h=Head(4,3,14,client);old=copy.deepcopy(h)
            for rnd in (1,2,200):
                a=self.make(y,0)
                a.private_update(h,x,y,cfg,14,client,rnd)
                private_workload_epoch(old,x,y,cfg,14,client,rnd,None)
                np.testing.assert_array_equal(h.w,old.w)
                np.testing.assert_array_equal(h.b,old.b)

    def test_multibatch_gradient_independent_reference(self):
        # Independent softmax + weighted hinge derivative, no production loss helpers.
        rng=np.random.default_rng(72);x=rng.normal(size=(19,4));y=np.array([0]*13+[1]*4+[2]*2)
        cfg=SimpleNamespace(classes=3,private_epochs=1,private_batch=7,head_lr=.1)
        for strength in (0,.1,.5,1,2):
            h=Head(4,3,12,1);expected=copy.deepcopy(h);a=self.make(y,strength)
            for rnd in (1,200):
                order=np.random.default_rng(np.random.SeedSequence([12,401,1,rnd,0])).permutation(len(y))
                for offset in range(0,len(y),7):
                    ids=order[offset:offset+7];xb=x[ids];yb=y[ids]
                    raw=xb@expected.w.T+expected.b
                    s=raw+np.log(np.bincount(y)/len(y));s-=s.max(1,keepdims=True)
                    g=np.exp(s);g/=g.sum(1,keepdims=True);g[np.arange(len(ids)),yb]-=1;g/=len(ids)
                    # Compute hinge manually, including rare classes absent in some batches.
                    for i,label in enumerate(yb):
                        rivals=[k for k in range(3) if k!=label]
                        rival=max(rivals,key=lambda k:raw[i,k])
                        if .1+raw[i,rival]-raw[i,label]>0:
                            delta=strength*len(y)/(3*np.bincount(y)[label]*len(ids))
                            g[i,rival]+=delta;g[i,label]-=delta
                    expected.apply(g.T@xb,g.sum(0),.1)
                a.private_update(h,x,y,cfg,12,1,rnd)
                np.testing.assert_allclose(h.w,expected.w,rtol=1e-12,atol=1e-13)
                np.testing.assert_allclose(h.b,expected.b,rtol=1e-12,atol=1e-13)
            self.assertFalse(hasattr(h,'private_log_prior'))
            np.testing.assert_array_equal(a.all_log_priors[1],log_prior(y,3))
            self.assertEqual(a.guard_stats[-1]['active'],strength>0)

    def test_legacy_delegate_unchanged(self):
        rng=np.random.default_rng(11);x=rng.normal(size=(19,4));y=np.arange(19)%3
        cfg=SimpleNamespace(classes=3,private_epochs=1,private_batch=7,head_lr=.1)
        a=self.make(y,0);a.all_clients=False
        b=object.__new__(GuardedOurs);b.strength=0;b.until=0;b.guard_stats=[]
        h=Head(4,3,10,1);old=copy.deepcopy(h)
        a.private_update(h,x,y,cfg,10,1,1);b.private_update(old,x,y,cfg,10,1,1)
        np.testing.assert_array_equal(h.w,old.w);np.testing.assert_array_equal(h.b,old.b)

    def test_empty_clusters_rejected(self):
        with self.assertRaises(ValueError):log_prior(np.array([0,0,1]),3)


if __name__=='__main__':unittest.main()
