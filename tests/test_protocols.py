import unittest
import numpy as np
from data_utils import calibration_order, split_sessions, standardize
from align import mean_covariance, whitening_matrix
from writing import simulate


class ProtocolTests(unittest.TestCase):
    def test_nested_balanced_calibration(self):
        y=np.repeat(np.arange(4),20)
        order=calibration_order(y,42)
        self.assertEqual(len(set(order)),len(y))
        for k in (4,8,16,32):
            np.testing.assert_array_equal(np.bincount(y[order[:k]]),np.repeat(k//4,4))
        np.testing.assert_array_equal(order,calibration_order(y,42))

    def test_training_statistics_only(self):
        a=np.arange(48,dtype=float).reshape(4,2,6)
        tr,te=standardize(a,a+1000)
        np.testing.assert_allclose(tr.mean((0,2)),0,atol=1e-8)
        self.assertGreater(te.mean(),10)

    def test_whitening(self):
        x=np.random.default_rng(3).normal(size=(20,4,60))
        w=whitening_matrix(mean_covariance(x))
        aligned=np.einsum('cd,ndt->nct',w,x)
        np.testing.assert_allclose(mean_covariance(aligned),np.eye(4),atol=1e-8)

    def test_invalid_sessions(self):
        with self.assertRaises(ValueError): split_sessions(np.array(['only']))

    def test_baseline_import(self):
        import baseline
        self.assertTrue(callable(baseline.main))

    def test_perfect_controller_and_suggestions(self):
        p=np.eye(4)
        y=np.arange(4)
        plain=simulate(p,y,'the fox',seed=0)
        aided=simulate(p,y,'the fox',{'':['the '],'the ':['fox']},seed=0)
        self.assertTrue(plain['completed'])
        self.assertTrue(aided['completed'])
        self.assertLess(aided['attempts'],plain['attempts'])

    def test_rejection_stops_without_fake_completion(self):
        r=simulate(np.full((4,4),0.25),np.arange(4),'a',threshold=.9,max_attempts=5)
        self.assertFalse(r['completed'])
        self.assertEqual(r['rejected'],5)
        self.assertIsNone(r['selections_per_correct_character'])


if __name__=='__main__': unittest.main()
