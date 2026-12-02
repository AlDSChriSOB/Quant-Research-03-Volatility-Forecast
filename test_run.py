import json,unittest
import numpy as np
import run
class Check(unittest.TestCase):
    def test_causal(self):
        x=.01*np.random.default_rng(4).lognormal(size=600)
        y=x.copy();y[550:]*=50
        a=run.predictions(x);b=run.predictions(y)
        np.testing.assert_allclose(a[:551],b[:551],equal_nan=True)
        self.assertFalse(np.allclose(a[551:],b[551:]))
    def test_block_and_evidence(self):
        self.assertEqual(run.block_ci(np.ones(31),5),[1.,1.])
        j=json.loads((run.ROOT/'metrics.json').read_text())
        self.assertEqual((1508,'EWMA 0.94'),(j['test_sessions'],j['best_overall_qlike']))
        self.assertTrue(all(a<=0<=b for a,b in j['har_minus_ewma_block_intervals'].values()))
