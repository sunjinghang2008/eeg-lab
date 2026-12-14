import unittest
import numpy as np
from adaptation import (trial_covariances,alignment,align_covariances,log_features,
                        fit_ridge,design,adapted_weights,choose_strength)


class AdaptationTests(unittest.TestCase):
    def test_covariance_alignment_and_empty_calibration(self):
        X=np.random.default_rng(0).normal(size=(10,4,30))
        C=trial_covariances(X);reference=C.mean(0)
        W=alignment(C,reference)
        np.testing.assert_allclose(align_covariances(C,W).mean(0),np.eye(4),atol=1e-10)
        self.assertTrue(np.isfinite(alignment(C[:0],reference)).all())
        self.assertEqual(log_features(C[:0]).shape,(0,10))

    def test_dual_update_matches_direct_solution(self):
        rng=np.random.default_rng(0)
        F=rng.normal(size=(100,8));y=np.arange(100)%4
        head=fit_ridge(F,y)
        fc=rng.normal(size=(8,8));yc=np.arange(8)%4
        X=design(head,fc);Y=np.where(yc[:,None]==np.arange(4),1.,-1.);strength=10.
        direct=np.linalg.solve(X.T@X+strength*np.eye(X.shape[1]),X.T@Y+strength*head['weights'])
        np.testing.assert_allclose(adapted_weights(head,fc,yc,strength),direct,atol=1e-12)

    def test_no_labels_means_no_adaptation(self):
        rng=np.random.default_rng(0);F=rng.normal(size=(20,5));y=np.arange(20)%4
        head=fit_ridge(F,y)
        np.testing.assert_array_equal(adapted_weights(head,F[:0],y[:0],1.),head['weights'])
        strength,_=choose_strength(head,F[:0],y[:0],F,y)
        self.assertTrue(np.isinf(strength))


if __name__=='__main__':unittest.main()
