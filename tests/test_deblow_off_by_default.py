"""Compare the default CLI to the unextended core at the encoder input."""
import io
import os
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from test_media import Sink
from scripts import timelapse as tl


class OptIn(unittest.TestCase):
    def test_no_implicit_highlights(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"src"
            source.mkdir()
            rng = np.random.default_rng(755)
            image = rng.integers(10,115,(480,800,3),dtype=np.uint8)
            image[350:425,220:500] = (50,205,245)
            for i in range(4):
                cv2.imencode(".jpg",image)[1].tofile(source/f"{i}.jpg")
            def capture(module,name):
                frames = []
                class Recorder(Sink):
                    def write(self,data):
                        frames.append(bytes(data))
                        super().write(data)
                out = root/name
                args = ["tl","run",str(source),"--out",str(out),"--mode","static",
                        "--width","320","--height","180","--no-lock","--no-compare",
                        "--no-deflicker","--no-row-stabilize","--no-log"]
                with patch.object(sys,"argv",args),patch.object(module,"subprocess",Popen=Recorder),redirect_stdout(io.StringIO()):
                    module.main()
                self.assertFalse(list(out.glob("*deblow*")))
                self.assertEqual(len(frames),4)
                return frames
            with patch.object(tl,"_highlight_module",side_effect=AssertionError):
                default = capture(tl,"default")
            if os.environ.get("TIMELAPSE_V5_CORE"):
                # Extracted Git archive of the pre-extension core under an isolated package name.
                sys.path.insert(0,os.environ["TIMELAPSE_V5_CORE"])
                try:
                    from core_v5.scripts import timelapse as baseline
                    expected = capture(baseline,"baseline")
                finally:
                    sys.path.pop(0)
            else:
                with patch.object(tl,"cmd_run",tl._run):
                    expected = capture(tl,"bypass")
            for i,(a,b) in enumerate(zip(expected,default)):
                self.assertTrue(a==b,f"frame {i} changed")
