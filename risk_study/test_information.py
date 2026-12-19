"""Run with python -B -m unittest discover -s risk_study."""
import unittest
from itertools import product
import numpy as np

from risk_information import (fixed_floor, moments, iso_knots, monotone_bound, gain_bound, groups,
                              neighbor_floor)
from verify_candidates import candidate, score


class RiskTests(unittest.TestCase):
    def test_exact_finite_design(self):
        # Exhaustively integrate over the independent test labels. No simulation tolerance.
        r = np.array([.1,.3,.5,.9])
        p = np.array([.25,.25,.65,.65])
        group = np.array([0,0,1,1])
        actual = np.zeros(3)
        for bits in product((0,1),repeat=8):
            y = np.array(bits).reshape(4,2)
            prob = np.prod(np.where(y, r[:,None], 1-r[:,None]))
            z, v = moments(y)
            actual += prob*np.array([fixed_floor(z,v,group), np.mean((p-z)**2-v),
                                      fixed_floor(z,v,np.zeros(4))])
        np.testing.assert_allclose(actual, [(.1**2+.2**2)/2, np.mean((p-r)**2), np.var(r)])

    def test_monotone_projection_and_ties(self):
        u = np.array([0.,0.,1.,2.,3.,4.])
        z = np.array([0.,1.,1.,0.,0.,1.])
        x, values = iso_knots(u,z,np.ones_like(u))
        fit = np.interp(u,x,values)
        residual = z-fit
        self.assertTrue((np.diff(fit)>=0).all())
        self.assertEqual(fit[0],fit[1])
        self.assertAlmostEqual(residual @ fit,0.)
        for step in x:
            self.assertLessEqual(residual @ (u>=step),1e-12)
        y = np.repeat(z[:,None],8,axis=1)
        self.assertLessEqual(monotone_bound(y,u)["lower_mse"],np.mean(residual**2))

    def test_nested_projection(self):
        y = np.repeat(np.tile([0,1],100)[:,None],4,axis=1)
        coarse = np.repeat(np.arange(5),40)
        fine = coarse*2 + y[:,0]
        lower = gain_bound(y,coarse,fine)["lower_gain"]
        self.assertGreater(lower,0)
        self.assertLessEqual(lower,.25)
        self.assertEqual(gain_bound(y,coarse,coarse)["lower_gain"],0)
        with self.assertRaises(AssertionError):
            gain_bound(y,coarse,y[:,0])

    def test_nearby_pairs_and_bins(self):
        z = np.array([.2,.7,.3,.9])
        u = np.array([0,5,0,6])
        self.assertEqual(groups(u,2)[0],groups(u,2)[2])
        self.assertAlmostEqual(neighbor_floor(z,np.zeros(4),u,2),(.1**2+.2**2)/4)

    def test_verifier_never_reads_outcomes(self):
        a = {(0,j):dict(text=str(j%3)) for j in range(2,10)}
        self.assertEqual(candidate(a,0),"2")
        self.assertAlmostEqual(score(dict(a=.2,b=.8,flip=False)),.8)
        self.assertAlmostEqual(score(dict(a=.8,b=.2,flip=True)),.8)


if __name__ == "__main__":
    unittest.main()
