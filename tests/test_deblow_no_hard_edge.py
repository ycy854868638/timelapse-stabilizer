from test_deblow_detect import options
from scripts import deblow
import unittest
import numpy as np


class Feather(unittest.TestCase):
    def test_continuous_boundary(self):
        img = np.full((540,960,3),25,np.uint8)
        img[300:,:] = 225
        a = options((360,365,240,90))
        a.ground = 0.
        out = deblow.Processor(a).frame(img)
        # Exclude the pre-existing step. Inspect both sides of the manual box.
        row = out[415,:,1].astype(float)
        grad = np.abs(np.diff(row))
        edge = np.r_[grad[350:370],grad[590:610]]
        inner = grad[370:590]
        self.assertLess(row[480],row[40])
        self.assertLessEqual(edge.max(),1.5*max(1,inner.max()))
        self.assertLessEqual(grad.max(),.06*row.mean())
        np.testing.assert_array_equal(out[:200],img[:200])
