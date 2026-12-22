"""City lighting regression tests. No user files or rendered video required."""
import sys
from pathlib import Path
from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from test_media import Sink
from scripts import city_light as city, timelapse as tl, scene_grade as sg


class CityTests(unittest.TestCase):
    def test_ambient(self):
        tr = np.zeros((80,12))
        tr[:,10] = 3000
        for start,end,expected in [(190,65,"dusk"),(45,170,"dawn"),(54,59,"night"),(185,176,"day")]:
            tr[:,2] = np.linspace(start,end,80)
            self.assertEqual(sg.classify(tr)["selected"],"city")
            self.assertEqual(city.baseline(tr),expected)
        tr[:,2] = np.linspace(159,167,80)
        tr[:,3] = np.linspace(102,121,80)
        tr[:,9] = np.linspace(.012,.007,80)
        self.assertEqual(city.baseline(tr),"dawn")

    def test_events(self):
        base = np.zeros((160,182))
        base[:,-2:] = [90,45]
        for kind in ("flash","passing","ramp","exposure","switch","multiple"):
            data = base.copy()
            if kind == "flash":
                data[80,:18] = .25
            elif kind == "passing":
                data[np.arange(160),np.arange(160)%40] = .6
            elif kind == "ramp":
                data[:,:42] = np.linspace(0,.28,len(data))[:,None]
            else:
                data[80:,:16] = .16
                if kind == "exposure":
                    data[80:,-2:] *= 1.3
                if kind == "multiple":
                    data[120:,50:70] = .25
            events = city.detect(data)
            self.assertEqual([e["peak"] for e in events],
                             {"switch":[80],"multiple":[80,120]}.get(kind,[]),kind)
        guard = city.protection(160,events)
        self.assertTrue(np.all(guard[77:84]==0))
        self.assertTrue(np.all(guard[118:123]==0))
        self.assertEqual(guard[1],1)
        self.assertLess(np.abs(np.diff(guard)).max(),.12)

    def test_gradual(self):
        obs = np.zeros((240,182))
        obs[:,-2:] = [54,28]
        self.assertEqual(city.detect(obs),[])
        obs[:,:12] = np.clip((np.arange(240)-130)/45,0,1)[:,None]*.045
        events = city.detect(obs)
        self.assertTrue(any(130<=e["peak"]<=175 and e.get("type")=="gradual" for e in events))
        self.assertLess(city.protection(len(obs),events).min(),1.)

    def test_clock(self):
        ids = np.arange(100)
        tr = np.zeros((100,12))
        tr[:,2] = 55
        tr[65:,9] = .22
        tr[65:,7] = 1.
        spec = dict(ambient="night",events=[dict(start=65,end=65)])
        phase = sg.progress(ids,tr,"city",[0,99],100,city=spec)
        np.testing.assert_allclose(phase,sg.progress(ids,tr,"neutral",[0,99],100))
        self.assertTrue(np.all(np.diff(phase)>=0))

    def test_blue_lights(self):
        cv2.setNumThreads(3)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root/"source"
            src.mkdir()
            rng = np.random.default_rng(532)
            base = cv2.GaussianBlur(rng.integers(10,115,(360,640,3),dtype=np.uint8),(3,3),0)
            for x in range(8,635,14):
                cv2.line(base,(x,120),(x,314),(115,115,115),2)
                for y in range(132,285,32):
                    cv2.circle(base,(x,y),2,(160,190,228),-1)
            for i in range(32):
                img = base.copy()
                if i>=16:
                    for x in range(50,580,16):
                        cv2.circle(img,(x,242),6,(255,100,40),-1)
                img = cv2.convertScaleAbs(img,alpha=1.02 if i%2 else .98)
                cv2.imencode(".jpg",img)[1].tofile(src/f"{i}.jpg")
            look = root/"look.json"
            look.write_text(json.dumps({"static":[[.1,.5,.85,.85]],"sigma":2,
                "rgb_gain":[1.02,1,1],"areas":{"road":[.1,.5,.85,.85]},
                "smooth_areas":{"road":[0,31,3,.1]}}))
            for name,args in [("auto",[]),("regions",["--look",str(look)])]:
                out=root/name
                cmd=["tl","run",str(src),"--out",str(out),"--width","384","--height","216",
                     "--mode","static","--no-lock","--no-compare","--no-row-stabilize",
                     "--deflicker","--defl-sigma","2",*args]
                with patch.object(tl,"subprocess",Popen=Sink),patch.object(sys,"argv",cmd),redirect_stdout(io.StringIO()):
                    tl.main()
                result=json.loads((out/"analysis.json").read_text(encoding="utf8"))
                info=result["scene"]["city"]
                self.assertEqual(info["kind"],"switch_on")
                self.assertEqual(info["events"][0]["peak"],16)
                if name=="auto":
                    ev=np.loadtxt(out/"exposure.csv",delimiter=",",skiprows=1)
                    self.assertTrue(np.all(ev[15:17,2:]==0))
                    self.assertGreater(abs(ev[3,2]),.001)
                else:
                    with np.load(out/"correction.npz") as data:
                        np.testing.assert_allclose(data["corr"][16],[np.log2(1.02),0,0],atol=1e-6)
                        self.assertEqual(data["local"][16,0],0)


if __name__=="__main__":
    unittest.main(verbosity=2)
