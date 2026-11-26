import unittest
import numpy as np
from experiments.external_pilot.ours import Ours
from experiments.external_pilot.common import Wire,SSLModel
from experiments.external_pilot.design import config
from threadpoolctl import threadpool_limits
import torch

class InitializationTests(unittest.TestCase):
    def test_same_fit_and_exact_center_head(self):
        cfg=config('smoke');torch.set_num_threads(1)
        generator=torch.Generator().manual_seed(70)
        private=[torch.rand(n,3072,generator=generator) for n in cfg['capacities']]
        public=torch.rand(cfg['public_size'],3072,generator=generator)
        def create(branch):
            torch.manual_seed(5);models=[SSLModel(w) for w in cfg['widths']]
            return Ours(models,cfg,Wire(),private,public,initialization=branch)
        with threadpool_limits(1):random=create('random');centers=create('centers')
        self.assertEqual(len(centers.generators),0)
        for c,h in enumerate(centers.heads):
            np.testing.assert_array_equal(centers.pseudo[c],random.pseudo[c])
            np.testing.assert_array_equal(centers.centers[c],random.centers[c])
            np.testing.assert_array_equal(h.w,2*centers.centers[c])
            np.testing.assert_array_equal(h.b,-np.sum(centers.centers[c]**2,axis=1))
            x=centers.private[c];prediction=(x@h.w.T+h.b).argmax(1)
            expected=((x[:,None]-centers.centers[c][None])**2).sum(2).argmin(1)
            np.testing.assert_array_equal(prediction,expected)
        for rnd in (1,2):
            centers.round(private,public,cfg['seed'],rnd)
            self.assertEqual(centers.audit(),6*cfg['public_size']//2)

if __name__=='__main__':unittest.main()
