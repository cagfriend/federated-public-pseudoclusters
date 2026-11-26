"""Observe the original method, then require the exact same update and traffic."""
import time
import unittest
from .common import Wire,model_digest
from .timing import Ledger,observe

class TimingTests(unittest.TestCase):
    def test_nested_stages_exclusive_and_wire_unchanged(self):
        import torch
        ledger=Ledger();wire=Wire()
        with observe(ledger,wire):
            start=time.perf_counter()
            with ledger.phase('compute_seconds'):
                wire.tensor(torch.ones(4),1,0,'test')
                with ledger.phase('aggregation_seconds'):sum(range(100))
            elapsed=time.perf_counter()-start
        self.assertLessEqual(sum(ledger.values.values()),elapsed)
        self.assertGreater(ledger.values['serialization_seconds'],0)
        self.assertGreater(ledger.values['aggregation_seconds'],0)
        self.assertEqual(wire.messages,1)

if __name__=='__main__':unittest.main()
