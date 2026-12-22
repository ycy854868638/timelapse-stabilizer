from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import deblow


def options(box=None):
    return SimpleNamespace(target_l=150,strength="auto",ground=.15,chroma=.8,
                           texture=.08,reference=None,deblow_region=box)


class Detection(unittest.TestCase):
    def test_sky_and_dropouts(self):
        proc = deblow.Processor(options())
        img = np.full((540,960,3),22,np.uint8)
        img[80:175,:] = [160,220,252]
        np.testing.assert_array_equal(proc.frame(img),img)
        self.assertEqual(proc.rows[-1][7],0)
        img[405:490,300:550] = [40,185,255]
        out = proc.frame(img)
        self.assertEqual(proc.rows[-1][7],1)
        self.assertGreaterEqual(proc.rows[-1][2],378)
        self.assertLess(out[450,425,1],img[450,425,1])
        np.testing.assert_array_equal(out[:175],img[:175])
        proc.frame(np.zeros_like(img))
        self.assertEqual(proc.rows[-1][7],0)

    def test_region_bypasses_detection(self):
        from unittest.mock import patch
        with patch.object(deblow,"detect_source",side_effect=AssertionError):
            proc = deblow.Processor(options((.25,.1,.5,.25)))
            img = np.full((300,640,3),60000,np.uint16)
            out = proc.frame(img)
            self.assertEqual(out.dtype,np.uint16)
            self.assertLess(out[70,320,0],60000)
            np.testing.assert_array_equal(out[-1],img[-1])
