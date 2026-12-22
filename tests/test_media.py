"""Run with python tests/test_media.py. No camera files or encoded movies are written."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from synthetic_dng import generate
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import timelapse as t, tl_media as media


class Sink:
    def __init__(self, args, **kw):
        self.args = args
        self.fmt = args[args.index("-pix_fmt") + 1]
        self.wh = tuple(map(int, args[args.index("-s")+1].split("x")))
        self.stdin = self
        self.stderr = io.BytesIO()
        self.frames = 0

    def write(self, data):
        dtype = np.uint16 if self.fmt == "bgr48le" else np.uint8
        image = np.frombuffer(data, dtype).reshape(*self.wh[::-1], 3)
        if self.frames == 0:
            self.first = image.copy()
        self.frames += 1

    def close(self):
        pass

    def wait(self):
        return 0


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(3)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.home = Path(cls.tmp.name)
        cls.raw = cls.home / "合成原片"
        generate(cls.raw, 12)
        cls.jpg = cls.home / "jpg"
        cls.jpg.mkdir()
        for i, path in enumerate(sorted(cls.raw.glob("*.DNG"), key=media.engine()[0].natural)):
            proxy = media.Frame(path, "raw", [1.]*4, None).proxy()
            cv2.imencode(".jpg", proxy)[1].tofile(cls.jpg / (path.stem + ".jpg"))
        cls.look = cls.home / "look.json"
        cls.look.write_text(json.dumps(dict(
            fps=25, static=[[.1,.1,.9,.8]], areas={"patch":[.3,.2,.6,.7]},
            smooth_areas={"patch":[0,11,2,.1]}, sigma=2, limit=.3,
            sdr={"ev":[[0,-.7],[11,-.3]]}, rgb_gain=[1,.98,.93])), encoding="utf8")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def command(self, *args):
        sinks = []
        def capture(*cmd, **kw):
            sinks.append(Sink(*cmd, **kw))
            return sinks[-1]
        output = io.StringIO()
        with patch.object(t, "subprocess", Popen=capture), redirect_stdout(output), \
                patch.object(sys, "argv", ["timelapse", *map(str, args)]):
            t.main()
        return sinks, output.getvalue()

    def run_case(self, source, name, *opts):
        out = self.home / name
        sinks, text = self.command("run", source, "--out", out, "--width", 480,
                                "--height", 270, "--no-verify", *opts)
        self.assertEqual(sinks[0].frames, 12)
        info = media.read_config(out / "analysis.json")
        report = (out/"report.txt").read_text(encoding="utf8")
        self.assertTrue(text.endswith(report))
        for heading in ("【已生效】","【未生效】","【需要你处理】"):
            self.assertIn(heading,report)
        return out, info, sinks[0]

    def test_direct_raw(self):
        _, text = self.command("inspect", self.raw)
        self.assertEqual(json.loads(text)["selected_mode"], "static")
        out, info, sink = self.run_case(self.raw, "raw_run", "--look", self.look, "--no-compare")
        self.assertEqual(info["input"]["type"], "raw")
        self.assertIn("row_stabilization", info)
        self.assertEqual(info["deflicker"], "look.static")
        self.assertEqual(info["input"]["wb"], [1,1,1,1])
        self.assertFalse(info["input"]["prealigned"])
        self.assertFalse((out / "exposure.csv").exists())
        self.assertIn("25.0", sink.args)
        with np.load(out / "correction.npz") as corr:
            self.assertGreater(np.max(abs(corr["local"])), 0)
            self.assertEqual(corr["corr"].shape, (12,3))
        cache = out / "develop"
        paths = media.cache_frames(cache / "cache.json", 0)
        from_raw = media.Frame(self.raw / "Frame10.DNG", "raw", [1.]*4, None).linear()
        self.assertTrue(np.array_equal(from_raw, np.load(paths[9])))
        self.assertEqual(sink.fmt, "bgr48le")
        b,g,r = sink.first.mean(axis=(0,1))
        self.assertTrue(r > g > b)
        self.assertGreater(np.unique(sink.first).size, 1024)
        # Feed the real 16-bit pipe and High10 encoder, discarding the bitstream.
        cmd = sink.args[:-3] + ["-f", "null", "-"]
        subprocess.run(cmd, input=sink.first.tobytes(), check=True, timeout=30)
        _, result, other = self.run_case(cache/"linear", "reused", "--look", self.look, "--no-compare")
        self.assertEqual(result["input"]["type"], "linear")
        self.assertTrue(np.array_equal(sink.first, other.first))
        self.assertFalse(any(self.home.rglob("*.mp4")))

    def test_raw_moving_and_jpg(self):
        moving = self.home / "pan"
        generate(moving, pan=6)
        _, info, sink = self.run_case(moving, "raw_moving", "--raw-width", 640, "--no-compare", "--deflicker")
        self.assertEqual(info["selected_mode"], "moving")
        self.assertEqual(info["input"]["size"], [640,360])
        self.assertNotIn("row_stabilization", info)
        self.assertEqual(sink.fmt, "bgr48le")
        _, _, classic = self.run_case(self.jpg, "classic", "--mode", "static", "--no-lock", "--no-compare")
        self.assertEqual(classic.fmt, "bgr24")
        _, _, graded = self.run_case(self.jpg, "graded", "--look", self.look,
                                     "--mode", "static", "--no-compare", "--win", 5)
        self.assertEqual(graded.fmt, "bgr48le")
        self.assertGreater(graded.first.mean(), 15000)
        _, _, compare = self.run_case(self.jpg, "comparison", "--look", self.look,
                                       "--mode", "moving", "--reg", "grid", "--no-master")
        self.assertEqual(compare.first.shape, (2160,1920,3))
        self.assertGreater(compare.first[:1080].mean(), compare.first[1080:].mean())

    def test_pairs(self):
        mixed = self.home / "mixed"
        mixed.mkdir()
        for src in [self.jpg, self.raw]:
            for p in src.iterdir():
                (mixed / p.name).write_bytes(p.read_bytes())
        for opt, expected in [([], "raw"), (["--input", "jpg"], "jpg")]:
            _, text = self.command("inspect", mixed, *opt)
            self.assertEqual(json.loads(text)["input"]["type"], expected)
            self.assertEqual(json.loads(text)["input"]["count"], 12)
        (mixed / "other.jpg").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "未配对"):
            self.command("inspect", mixed)

    def test_color_and_inputs(self):
        # A neutral JPG look must round-trip all 256 code values.
        x = media.TO_LINEAR
        self.assertTrue(np.array_equal(media.TO_DISPLAY[x], np.arange(256)))
        _, text = self.command("probe", self.raw, "--mode", "static", "--limit", 5)
        self.assertIn("分辨率", text)
        self.assertFalse((self.raw / "linear").exists())
        cache = self.home / "aligned"
        self.command("develop", self.raw, "--out", cache, "--width", 480, "--limit", 5,
                     "--align", .1,.1,.9,.9, "--margin", .04)
        self.assertEqual(media.read_config(cache / "cache.json")["align"], [.1,.1,.9,.9])
        with self.assertRaisesRegex(ValueError, "原始素材"):
            self.command("develop", self.raw, "--out", self.raw/"inside")
        invalid = self.home / "bad.json"
        invalid.write_text('{"sdr":{"sky":0.4}}', encoding="utf8")
        with self.assertRaisesRegex(ValueError, "ridge"):
            self.command("run", self.raw, "--out", self.home/"unused", "--look", invalid)
        self.assertFalse((self.home/"unused").exists())

    def test_reference_grades(self):
        refs = self.home/"refs"
        refs.mkdir()
        for i, gains in [(1,[.8,.95,1.04]),(6,[1.,1.,1.]),(12,[1.08,1.,.88])]:
            name = f"Frame{i}.jpg"
            image = cv2.imdecode(np.fromfile(self.jpg/name,np.uint8),cv2.IMREAD_COLOR)
            ref = np.uint8(np.clip(image*gains,0,255))
            cv2.imencode(".jpg",ref)[1].tofile(refs/name)
        out, info, sink = self.run_case(self.jpg,"refs-jpg","--references",refs,"--scene","city",
                                        "--no-deflicker","--no-compare")
        self.assertEqual(info["scene"]["selected"],"city")
        self.assertEqual(info["scene"]["reference_frames"],[0,5,11])
        with np.load(out/"reference_grade.npz") as data:
            self.assertTrue(np.all(np.diff(data["phase"])>=0))
            np.testing.assert_array_equal(data["phase"][[0,5,11]], [0,1,2])
            self.assertEqual(data["cubes"].shape,(3,33,33,33,3))
            self.assertTrue(np.isfinite(data["cubes"]).all())
            self.assertLess(data["cubes"][0,14,14,14,0],.415)
            self.assertLess(data["tables"][0,0,25000],23000)
            self.assertGreater(data["tables"][2,0,25000],25000)
        out, info, sink = self.run_case(self.raw,"refs-raw","--references",refs/"Frame1.jpg",
                                        "--scene","stars","--no-compare")
        self.assertEqual(sink.fmt,"bgr48le")
        self.assertEqual(info["scene"]["reference_frames"],[0])
        _,text = self.command("inspect",out/"develop","--references",refs)
        self.assertEqual(json.loads(text)["scene"]["reference_frames"],[0,5,11])
        with self.assertRaisesRegex(ValueError,"单独存放"):
            self.command("inspect",self.jpg,"--references",self.jpg)

    def test_scene_time(self):
        from scripts.scene_grade import progress, classify, fit
        tr = np.zeros((80,12))
        tr[:,2] = 135
        tr[40:,4] = np.linspace(0,3,40)
        self.assertEqual(classify(tr)["selected"],"nature")
        def clock(kind):
            return progress(np.arange(80),tr,kind,[0,79],80)
        self.assertLess(clock("nature")[39], .3)
        tr[:,4] = 0
        tr[:,2] = 35
        tr[:,0] = 20
        tr[:,11] = .75
        self.assertEqual(classify(tr)["selected"],"stars")
        tr[40:,9] = np.linspace(0,.18,40)
        np.testing.assert_allclose(clock("stars"),clock("neutral"))
        tr[15,9] = 1
        self.assertLess(clock("city")[39],.32)
        tr[:,1] = 70
        tr[:,10] = 3100
        self.assertEqual(classify(tr)["selected"],"city")
        x = np.random.default_rng(7).uniform(0,1,(128,128,3)).astype("f")
        with self.assertRaisesRegex(ValueError,"明暗结构"):
            fit(x,1-x)

    def test_cache_guards(self):
        cache = self.home / "strict"
        self.command("develop", self.raw, "--out", cache, "--width", 480, "--limit", 4,
                     "--wb", 1.1,1,1,1)
        marker = cache / "cache.json"
        meta = media.read_config(marker)
        self.assertEqual(meta["wb"], [1.1,1,1,1])
        with self.assertRaisesRegex(ValueError, "已存在"):
            self.command("develop", self.raw, "--out", cache)
        for invalid in [dict(linear="sRGB"), dict(order="BGR"), dict(count=5), dict(size=[1,1])]:
            marker.write_text(json.dumps({**meta, **invalid}), encoding="utf8")
            with self.assertRaises(ValueError):
                self.command("inspect", cache)
        marker.write_text(json.dumps(meta), encoding="utf8")
        np.save(cache/"linear/000002.npy", np.zeros((270,480,3), np.uint8))
        with self.assertRaisesRegex(ValueError, "uint16 RGB"):
            self.command("inspect", cache/"linear")


if __name__ == "__main__":
    unittest.main(verbosity=2)
