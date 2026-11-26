import copy
import unittest
from types import SimpleNamespace
import numpy as np
from experiments.early_cluster_guard.engine import GuardedOurs, margin_grad
from experiments.early_cluster_guard.run import cases
from experiments.external_pilot.design import config
from experiments.private_prior.training import private_workload_epoch
from experiments.public_scaling.head import Head, ce_loss_grad


class GuardTests(unittest.TestCase):
    def test_analytic_gradient_against_finite_difference(self):
        rng=np.random.default_rng(39)
        x=rng.normal(size=(7,3));w=rng.normal(size=(4,3));b=rng.normal(size=4)
        y=np.array([0,0,0,1,1,2,3]);counts=np.bincount(y)
        _,dw,db,_=margin_grad(x,y,w,b,counts)
        for parameter,gradient in ((w,dw),(b,db)):
            for index in np.ndindex(parameter.shape):
                old=parameter[index];eps=1e-6
                parameter[index]=old+eps;plus=margin_grad(x,y,w,b,counts)[0]
                parameter[index]=old-eps;minus=margin_grad(x,y,w,b,counts)[0]
                parameter[index]=old
                self.assertAlmostEqual((plus-minus)/(2*eps),gradient[index],places=7)

    def test_class_balanced_full_objective(self):
        x=np.array([[0.],[1.],[2.],[3.]])
        y=np.array([0,0,0,1]);w=np.array([[1.],[-1.]]);b=np.zeros(2)
        loss,*_=margin_grad(x,y,w,b,np.array([3,1]))
        logits=x@w.T+b
        per=np.maximum(0,.1+logits[np.arange(4),1-y]-logits[np.arange(4),y])
        self.assertAlmostEqual(loss,(per[:3].mean()+per[3:].mean())/2)

    def test_disabled_and_shutdown_reproduce_original_update(self):
        rng=np.random.default_rng(5);x=rng.normal(size=(17,4));y=np.arange(17)%3
        for client in (0,1,3,5):
            for strength,until,rnd in ((0,0,1),(.1,10,11),(1.,50,51),(1.,100,101),(1.,200,201)):
                batch=32 if client in (0,3) else 5
                cfg=SimpleNamespace(classes=3,private_epochs=1,private_batch=batch,head_lr=.1)
                h=Head(4,3,9,client);expected=copy.deepcopy(h)
                a=object.__new__(GuardedOurs);a.strength=strength;a.until=until;a.guard_stats=[]
                private_workload_epoch(expected,x,y,cfg,9,client,rnd,None)
                a.private_update(h,x,y,cfg,9,client,rnd)
                np.testing.assert_array_equal(h.w,expected.w);np.testing.assert_array_equal(h.b,expected.b)
                self.assertFalse(a.guard_stats[0]['active'])

    def test_active_update_combines_gradients_without_extra_step(self):
        rng=np.random.default_rng(3);x=rng.normal(size=(7,2));y=np.arange(7)%3
        cfg=SimpleNamespace(classes=3,private_epochs=1,private_batch=4,head_lr=.1)
        for client in (1,4):
            for strength,until in ((.1,10),(1.,200)):
                h=Head(2,3,7,client);expected=copy.deepcopy(h)
                a=object.__new__(GuardedOurs);a.strength=strength;a.until=until;a.guard_stats=[]
                a.counts=[np.bincount(y)]*6
                order=np.random.default_rng(np.random.SeedSequence([7,401,client,until,0])).permutation(7)
                for pos in (0,4):
                    ids=order[pos:pos+4]
                    _,dw,db=ce_loss_grad(x[ids],y[ids],expected.w,expected.b)
                    _,gw,gb,_=margin_grad(x[ids],y[ids],expected.w,expected.b,np.bincount(y))
                    expected.apply(dw+strength*gw,db+strength*gb,.1)
                a.private_update(h,x,y,cfg,7,client,until)
                np.testing.assert_array_equal(h.w,expected.w);np.testing.assert_array_equal(h.b,expected.b)
                self.assertTrue(a.guard_stats[0]['active'])

    def test_inactive_hinge_has_zero_gradient(self):
        x=np.eye(3);y=np.arange(3);w=2*np.eye(3);b=np.zeros(3)
        loss,dw,db,violations=margin_grad(x,y,w,b,np.ones(3))
        self.assertEqual(loss,0);self.assertEqual(violations,0)
        self.assertFalse(dw.any());self.assertFalse(db.any())

    def test_registered_matrix(self):
        matrix=cases(config('pilot'));self.assertEqual(len(matrix),18)
        for partition in ('iid','dirichlet_0.1'):
            cc=[c for c in matrix if c['partition']==partition]
            self.assertEqual(len(cc),9)
            self.assertEqual(sum(c['strength']==0 for c in cc),1)
            self.assertEqual({(c['until'],c['strength']) for c in cc if c['strength']},
                             {(e,s) for e in (10,50,100,200) for s in (.1,1.)})

if __name__=='__main__':unittest.main()
