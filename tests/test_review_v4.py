"""Review v4. Execute on the independent acceptance machine."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import scene_grade as scene, timelapse as tl, check_endpoint


class Guards(unittest.TestCase):
    def test_lines(self):
        image = np.zeros((360,640,3),np.uint8)
        image[150::6,::6] = 255
        lines = np.int32([[10,5,82,64],[6,44,94,3],[3,0,3,90],[4,4,4,4]])
        for value,count in [(None,0),(lines[:1],0),(lines,1),(lines[:,None,:],1)]:
            with patch.object(scene.cv2,"HoughLinesP",return_value=value) as detector:
                features = scene.features(image)
                detector.assert_called_once()
                self.assertEqual(features[12],count)

    def test_cube_axes(self):
        axis = np.linspace(0,1,17,dtype="f")
        cube = np.stack(np.meshgrid(axis,axis,axis,indexing="ij"),axis=-1)
        image = np.array([[[0,37000,65535],[255,0,1024]]],np.uint16)
        expected = image[...,::-1].copy()
        np.testing.assert_allclose(scene.apply_cube(image,cube[...,::-1]),expected,atol=1)

    def test_block_before_encoder(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a = SimpleNamespace(source=root/"input",out=root/"result",grade=None,
                                width=3840,height=2160,no_master=False,cmd="run",
                                plan=dict(frames=3),mode="moving",roi=[0,0,1,1],tracking_files=[1,2,3])
            bad = np.array([[0.,0.,0.,1.],[250.,0.,0.,1.],[50.,0.,0.,1.]])
            with patch.object(tl,"open_sequence",return_value=a.tracking_files), \
                 patch.object(tl,"prepare"),patch.object(tl.subprocess,"Popen") as encoder, \
                 patch.object(tl,"_register",return_value=("grid",bad,5000,3000)), \
                 patch.object(tl,"inspect_track",return_value=dict(dx=555.,dy=0.,trusted=True,cc=None)):
                a.fps = 30
                with self.assertRaisesRegex(ValueError,"25%"):
                    tl.cmd_run(a)
                encoder.assert_not_called()
                self.assertFalse(list(a.out.glob("*.mp4")))
                self.assertTrue((a.out/"analysis.json").is_file())

    def test_endpoint_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            a = SimpleNamespace(plan=dict(frames=3),cmd="run",out=Path(folder),roi=[0,0,1,1])
            shifts = np.array([[0.,0.,0.,1.],[250.,0.,0.,1.],[50.,0.,0.,1.]])
            baseline = dict(dx=555.,dy=0.,trusted=True,cc=None)
            with patch.object(tl,"_register",return_value=("grid",shifts,5000,3000)), \
                 patch.object(tl,"inspect_track",return_value=baseline):
                with self.assertRaisesRegex(ValueError,"25%"):
                    tl.moving_track([],a)
            with self.assertRaises(SystemExit):
                check_endpoint.audit(a.out)
            shifts[-1,0] = 554
            tl.save_shifts(a.out,shifts)
            check_endpoint.audit(a.out)
            self.assertIsNone(tl.check_track_against_truth(shifts,dict(trusted=False)))


if __name__=="__main__":
    unittest.main()
