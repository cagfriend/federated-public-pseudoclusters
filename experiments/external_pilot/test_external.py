import copy
import unittest
import numpy as np
import torch
from .common import Wire,SSLModel,model_digest
from .hetero import _centered_gram,_kernel_similarity
from .flesd import ensemble,distill_loss
from .fedmkd import _ema,_byol_loss,_nce

class MechanismTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(123);torch.set_num_threads(1)

    def test_cka_identity_scale_permutation_and_gradient(self):
        z=torch.randn(9,5,requires_grad=True);target=_centered_gram(z.detach())
        self.assertAlmostEqual(float(_kernel_similarity(_centered_gram(z*3),target)),1.,places=5)
        shuffled=target.flip(0).flip(1)
        loss=1-_kernel_similarity(_centered_gram(z),shuffled);loss.backward()
        self.assertGreater(float(z.grad.norm()),0)

    def test_flesd_exponent_before_average(self):
        a=torch.tensor([[1.,0.],[0.,1.]]);b=torch.ones(2,2)*.3
        expected=(torch.exp(a/.1)+torch.exp(b/.1))/2
        torch.testing.assert_close(ensemble([a,b]),expected)
        self.assertFalse(torch.allclose(expected,torch.exp((a+b)/.2)))
        q=torch.randn(2,3,requires_grad=True);anchors=torch.randn(4,3)
        loss=distill_loss(q,anchors,torch.ones(2,4));loss.backward()
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_byol_target_has_no_gradient_and_ema(self):
        m=SSLModel(16);enc=copy.deepcopy(m.encoder);proj=copy.deepcopy(m.projector)
        loss=_byol_loss(m,enc,proj,torch.rand(4,3072),12);loss.backward()
        self.assertTrue(all(p.grad is None for p in enc.parameters()))
        self.assertTrue(all(p.grad is None for p in proj.parameters()))
        old=next(enc.parameters()).detach().clone()
        with torch.no_grad():next(m.encoder.parameters()).add_(1)
        _ema(enc,m.encoder,.99)
        torch.testing.assert_close(next(enc.parameters()),old+.01)

    def test_wire_isolation_and_accounting(self):
        w=Wire();x=torch.ones(2,4);r=w.tensor(x,1,0,'up');r.zero_()
        self.assertEqual(float(x.sum()),8);up=w.total
        self.assertGreater(up,x.numel()*x.element_size())
        w.tensor(x,0,1,'down');before=w.total;w.tensor(x,0,0,'local')
        self.assertEqual(before,w.total);self.assertEqual(w.up,up);self.assertEqual(w.messages,2)

    def test_nce_instance_correspondence(self):
        x=torch.eye(6)
        self.assertLess(float(_nce(x,x,.2)),float(_nce(x,x.roll(1,0),.2)))

if __name__=='__main__':unittest.main()
