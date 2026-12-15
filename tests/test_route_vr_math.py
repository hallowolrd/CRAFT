"""NumPy-only tests run even without the GPU training environment."""
import itertools
import unittest
import numpy as np
from fed.route_vr_math import RouteCache, ht_estimates, finite_population_variance, sample_fedavg


class RouteVRMath(unittest.TestCase):
    def test_unequal_weights_exact_unbiased_and_variance(self):
        x=np.array([[2.,-1.],[4.,2.],[8.,2.],[10.,3.]],np.float32)
        p=np.array([.1,.2,.3,.4],np.float32)
        proxy=x-np.array([[1.,1.],[.5,1.],[.5,1.],[1.,1.]],np.float32)
        subsets=list(itertools.combinations(range(4),2))
        est,trace=ht_estimates(x,proxy,p,subsets)
        raw,raw_trace=ht_estimates(x,np.zeros_like(x),p,subsets)
        truth=p@x
        np.testing.assert_allclose(est.mean(axis=0),truth,rtol=1e-6,atol=1e-6)
        np.testing.assert_allclose(raw.mean(axis=0),truth,rtol=1e-6,atol=1e-6)
        self.assertAlmostEqual(trace,float(((est-truth)**2).sum(axis=1).mean()),places=5)
        self.assertLess(trace,raw_trace)
        full,trace=ht_estimates(x,proxy,p,[list(range(4))])
        np.testing.assert_allclose(full[0],truth,atol=1e-6)
        self.assertEqual(trace,0.)
        np.testing.assert_allclose(sample_fedavg(x,p,[[0,1]])[0],p[:2]@x[:2]/p[:2].sum())

    def test_route_conditioned_drift_retains_client_specificity(self):
        cache=RouteCache(2,[1,2],beta=0.)
        p=np.array([.5,.5])
        a=np.array([2.,0.],np.float32)
        def record(parts,a):
            parts=np.array(parts,np.float32)
            return dict(parts=parts,delta=parts.sum(axis=0),exposure=np.array(a,np.float32))
        r0=record([[4,2],[0,0]],a)
        r1=record([[0,0],[0,4]],[0,2])
        cache.update(0,{0:r0,1:r1},p)
        before=cache.predict(0)
        np.testing.assert_allclose(before['pair_drift'],r0['delta'])
        # Client 0 is absent. Another client's same-pair prototype changes,
        # while a different pair changes in the opposite direction.
        cache.update(1,{1:record([[6,2],[0,0]],[2,2])},p)
        pred=cache.predict(0)
        np.testing.assert_allclose(pred['cache_last'],[4,2])
        np.testing.assert_allclose(pred['pair_drift'],[6,2])
        self.assertEqual(cache.last[0]['round'],0)
        for arr in cache.predict(99).values(): np.testing.assert_array_equal(arr,0)
        with self.assertRaises(ValueError): cache.update(1,{},p)

    def test_zero_exposure_and_bad_proxy(self):
        cache=RouteCache(1,[1,2])
        z=np.zeros((2,1),np.float32)
        cache.update(0,{0:dict(delta=z[0],parts=z,exposure=np.zeros(2))},[1.])
        self.assertTrue(np.isfinite(cache.templates()).all())
        x=np.array([[0.],[1.]],np.float32);p=np.array([.5,.5])
        self.assertGreater(finite_population_variance(x-100*x,p,1),finite_population_variance(x,p,1))

if __name__=='__main__': unittest.main()
