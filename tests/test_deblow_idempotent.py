from test_deblow_detect import options
from scripts import deblow
import unittest
import numpy as np


class Repeat(unittest.TestCase):
    def test_no_second_ground_pass(self):
        a = options((300,400,250,90))
        img = np.full((540,960,3),48,np.uint8)
        img[400:490,300:550] = [130,210,245]
        first = deblow.Processor(a).frame(img)
        second = deblow.Processor(a)
        again = second.frame(first)
        self.assertLess(first[495,425,1],img[495,425,1])
        self.assertAlmostEqual(second.rows[-1][6],1.,places=2)
        self.assertLessEqual(np.abs(again.astype(float)-first).max(),2)

    def test_zero_strength(self):
        a = options((50,80,160,60))
        a.strength = 0.
        img = np.full((200,320,3),230,np.uint8)
        np.testing.assert_array_equal(deblow.Processor(a).frame(img),img)
