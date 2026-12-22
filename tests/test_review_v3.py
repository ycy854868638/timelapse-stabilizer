"""Doubao acceptance. TIMELAPSE_REVIEW_ROOT points to fresh default run outputs."""
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene_grade as sg, timelapse as tl


class ReviewGuards(unittest.TestCase):
    def test_manual_grid(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        a = SimpleNamespace(mode="moving",reg="grid",smooth=None,roi=None,input_info={})
        with patch.object(sg,"analyze",return_value={"selected":"nature"}):
            tl.prepare([1,2,3],a)
        self.assertEqual(a.plan["reg"],"grid")
        self.assertFalse(a.auto_reg)

    def test_stationary_conflict(self):
        trajectory = np.tile([0.,0.,0.,1.,80.,.9],(31,1))
        trajectory[12,0] = 82
        plan = dict(span_px=.72,jitter_px=.01,inlier_ratio=.958)
        self.assertTrue(tl.guard_static(trajectory,6040,4032,plan))
        self.assertTrue(plan["static_guard"]["locked"])
        self.assertFalse(trajectory[:,:3].any())

    def test_city_over_stellar(self):
        x = np.zeros((25,12))
        x[:8,0],x[:,11] = 10,.6
        self.assertEqual(sg.classify(x)["selected"],"stars")
        x[-2:,1],x[-2:,10] = 40,500
        self.assertEqual(sg.classify(x)["selected"],"city")

    def test_center(self):
        params = [16.,-3.,1.,1.01]
        T = tl._A_of(params,3840,2160)
        S = np.diag([2.,2.,1.])
        np.testing.assert_allclose(tl._params_from_T(np.linalg.inv(S)@T@S,2.,3840,2160),params)

    def test_reference_window(self):
        img = np.random.default_rng(51).integers(0,256,(320,480,3),dtype=np.uint8)
        src = (img.astype("uint16")**2)
        box,target = sg.reference_crop(src,img[12:282,:,::-1].copy())
        np.testing.assert_allclose(box,[0,12/320,1,282/320],atol=1/320)
        self.assertEqual(target.shape,(270,480,3))
        with self.assertRaises(ValueError):
            sg.reference_crop(src,img[:100])


@unittest.skipUnless(os.environ.get("TIMELAPSE_REVIEW_ROOT"),"需要豆包实拍复跑输出")
class RealSequence(unittest.TestCase):
    def baseline(self,folder,n,mode,raw,processed,crop):
        base = Path(os.environ["TIMELAPSE_REVIEW_ROOT"])
        override = os.environ.get("TIMELAPSE_REVIEW_"+folder)
        if override:
            root = base/override
        else:
            candidates = []
            for path in base.glob("*/analysis.json"):
                info = json.loads(path.read_text(encoding="utf-8-sig"))
                src = info.get("input",{})
                if (info.get("selected_mode")==mode and src.get("count")==n and
                        info.get("scene",{}).get("selected")=="nature" and not src.get("references")
                        and info.get("version")==tl.VERSION):
                    candidates.append(path.parent)
            self.assertEqual(len(candidates),1,
                f"未唯一定位 {folder} 完整默认输出，请设置 TIMELAPSE_REVIEW_{folder}，要求 {n} 帧")
            root = candidates[0]
        a = json.loads((root/"analysis.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(a["version"],tl.VERSION)
        self.assertEqual(a["selected_mode"],mode)
        self.assertEqual(a["scene"]["selected"],"nature")
        self.assertEqual(a["input"]["count"],n)
        self.assertNotIn("references",a["input"])
        self.assertEqual(a["crop"][:2],crop)
        qc = a["comparison"]
        self.assertEqual(qc["status"],"已测量")
        self.assertEqual(qc["frames"],n)
        self.assertEqual(qc["coverage"],1)
        for key,old,limit in zip(("jitter_px","flicker_ev"),raw,processed):
            tolerance = .0005 if key=="jitter_px" else .000005
            self.assertAlmostEqual(qc["raw"][key],old,delta=tolerance)
            self.assertLessEqual(qc["processed"][key],limit+tolerance)
        table = np.loadtxt(root/"shifts.csv",delimiter=",",skiprows=1)
        self.assertEqual(table.shape,(n,5))
        self.assertTrue(np.isfinite(table).all())
        return a

    def test_02(self):
        self.baseline("02",360,"static",
                      (.3955,.022258),(.008,.00337),[5976,3360])

    def test_06(self):
        a = self.baseline("06",200,"moving",
                          (1.06,.006057),(.0296,.00507),[5414,3044])
        self.assertEqual([round(x,1) for x in a["max_correction_px"]],[17.9,15.9])
        self.assertTrue(a["endpoint"]["trusted"])
        self.assertLessEqual(a["endpoint"]["relative_error"],.25)
        for key in ("grid","ecc"):
            self.assertIn("relative_error",a["registration_scores"][key])


if __name__ == "__main__":
    unittest.main()
