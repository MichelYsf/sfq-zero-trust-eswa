"""Boundary tests and regression guards. Run with python -m unittest -v."""
import unittest
from fractions import Fraction as Q
from itertools import product
from model import (D, W, E, PI, SCALE, REF, score,
                   norm, worst, margin, friction, failure_roots, validate, decode)
from legacy import expectation


class ModelTests(unittest.TestCase):
    def test_clamp(self):
        self.assertEqual([norm(t,2,8) for t in (-1,2,3,8,10)], [0,0,Q(1,6),1,1])
        for hi in (0,1):
            with self.assertRaises(ValueError):
                norm(0,1,hi)

    def test_units(self):
        self.assertEqual(friction("K")[1], Q(26,200))
        self.assertEqual(friction("K",100)[1], 1)
        self.assertEqual(friction("P",100)[1], Q(1,10))
        self.assertEqual(friction("K",30)[1], friction("K",31)[1])

    def test_unit_invariance(self):
        for k in REF:
            x=200+D['policies']["PMDKC".index(k)]['add'][1]
            self.assertEqual(norm(Q(x,10000),0,Q(1,5)), norm(Q(x,100),0,20))

    def test_sign(self):
        for t in (0,Q(1,5),1):
            w=[1-t,0,0,0,t]
            before=score("K",w=w)
            old=E["K"][0]
            try:
                E["K"][0]+=Q(1,100)
                self.assertEqual(before-score("K",w=w), t*PI[0]/100)
            finally:
                E["K"][0]=old

    def test_range(self):
        v=[[int(x==y) for x in range(5)] for y in range(5)]
        for i,u,w,pi in product(REF,[1,100],v,v):
            self.assertTrue(0<=score(i,u,w,pi)<=1)

    def test_validation(self):
        old=W[:]
        try:
            W[0]=-1
            with self.assertRaises(ValueError): validate()
            W[0]=0
            with self.assertRaises(ValueError): validate()
        finally:
            W[:]=old
        validate()

    def test_tv(self):
        c=[3,1,4,1,5]
        self.assertEqual(worst(c,W,0),Q(14,5))
        self.assertEqual(worst(c,W,Q(3,10)),Q(17,10))
        self.assertEqual(worst(c,W,1),1)
        self.assertEqual(margin("K","C",1,"mix"),score("C")-score("K"))

    def test_integer_scale(self):
        for i in REF:
            self.assertTrue(all((x*SCALE).denominator==1 for x in friction(i)+E[i]))

    def test_roots(self):
        self.assertEqual(failure_roots("D","C"),[Q(1748,245),Q(7072,147)])
        self.assertEqual(failure_roots("P","K"),[Q(1021,147)])
        self.assertEqual(failure_roots("K","C"),[])

    def test_equal_profiles(self):
        self.assertEqual(decode((3**10-1)//2),("C=D=K=M=P",0,10))
        self.assertEqual(decode(0),("K<C<D<P<M",10,0))
        self.assertEqual(decode(3**10-1),("M<P<D<C<K",0,0))

    def test_normal_expectation(self):
        for sd in (.001,.1,1,5):
            self.assertAlmostEqual(expectation(.5,sd,0,1),.5,places=12)


if __name__ == "__main__":
    unittest.main()
