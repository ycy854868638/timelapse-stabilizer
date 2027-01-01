"""Independent regression tests for M0 input/color/RAW/reference/output fixes.

Run: python tests/test_m0_input.py
No camera files, network or real encoders are required; ffmpeg subprocesses
are replaced by in-memory sinks for the CLI sampling test.
"""
from contextlib import contextmanager, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import scene_grade as sg
from scripts import timelapse as tl
from scripts import tl_media as media


def write_gray_jpg(path, size=(60, 80), value=90):
    image = np.full((size[1], size[0], 3), value, np.uint8)
    cv2.imwrite(str(path), image)


class OrderingAndPreflight(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_natural_key_total_order(self):
        names = ["A1.jpg", "B1.jpg", "sun.jpg", "moon.jpg", "a2.jpg", "a10.jpg"]
        keys = {name: tl.natural_key(Path(name)) for name in names}
        self.assertEqual(len(set(keys.values())), len(names))
        self.assertLess(keys["A1.jpg"], keys["B1.jpg"])
        self.assertLess(keys["a2.jpg"], keys["a10.jpg"])
        self.assertNotEqual(keys["sun.jpg"], keys["moon.jpg"])
        first = [p.name for p in media.sort_paths([Path(n) for n in names], tl.natural_key)]
        for shift in range(1, len(names)):
            rotated = names[shift:] + names[:shift]
            self.assertEqual(
                [p.name for p in media.sort_paths([Path(n) for n in rotated], tl.natural_key)],
                first)

    def test_appledouble_files_do_not_change_raw_selection_or_cache_identity(self):
        names = ["frame1.CR3", "frame2.CR3", "frame10.CR3"]
        for name in names:
            (self.root / name).write_bytes(b"raw")
        _, before = media.cache_guard.inventory(self.root, {"cr3"})
        for name in names:
            (self.root / ("._" + name)).write_bytes(b"metadata")
        args = SimpleNamespace(source=self.root, input="auto", raw_ext=None,
                               limit=0, cmd="inspect", look=None, references=None)
        kind, files = media.select(args, (".jpg",), tl.natural_key)
        self.assertEqual(kind, "raw")
        self.assertEqual([f.name for f in files], names)
        inventory, after = media.cache_guard.inventory(self.root, {"cr3"})
        self.assertEqual(inventory, files)
        self.assertEqual(after, before)

    def test_select_is_stable_and_deterministic(self):
        for name in ("B1.jpg", "A1.jpg", "sun.jpg", "moon.jpg"):
            write_gray_jpg(self.root / name)
        args = SimpleNamespace(source=self.root, input="jpg", raw_ext=None, limit=0,
                               cmd="inspect", look=None, references=None)
        kind, files = media.select(args, (".jpg",), tl.natural_key)
        self.assertEqual(kind, "jpg")
        self.assertEqual([p.name for p in files], ["A1.jpg", "B1.jpg", "moon.jpg", "sun.jpg"])

    def test_preflight_warnings_and_hard_checks(self):
        for name in ("A1.jpg", "B1.jpg", "sun.jpg", "moon.jpg"):
            write_gray_jpg(self.root / name)
        files = media.sort_paths(list(self.root.glob("*.jpg")), tl.natural_key)
        report = media.sequence_preflight(files)
        codes = {item["code"] for item in report["warnings"]}
        self.assertIn("multiple_prefixes", codes)
        self.assertIn("duplicate_number", codes)
        self.assertTrue(report["requires_confirmation"])

        gap_dir = self.root / "gap"
        gap_dir.mkdir()
        for name in ("g001.jpg", "g003.jpg", "g004.jpg"):
            write_gray_jpg(gap_dir / name)
        files = media.sort_paths(list(gap_dir.glob("*.jpg")), tl.natural_key)
        report = media.sequence_preflight(files)
        gap = next(item for item in report["warnings"] if item["code"] == "number_gap")
        self.assertEqual(gap["missing"], [2])
        self.assertTrue(report["requires_confirmation"])

        size_dir = self.root / "size"
        size_dir.mkdir()
        write_gray_jpg(size_dir / "a1.jpg", (60, 80))
        write_gray_jpg(size_dir / "a2.jpg", (40, 50))
        with self.assertRaisesRegex(ValueError, "尺寸"):
            media.sequence_preflight(
                media.sort_paths(list(size_dir.glob("*.jpg")), tl.natural_key))

        orient_dir = self.root / "orient"
        orient_dir.mkdir()
        array = np.full((40, 60, 3), 80, np.uint8)
        Image.fromarray(array).save(orient_dir / "a1.jpg", quality=95)
        exif = Image.Exif()
        exif[274] = 6
        Image.fromarray(array).save(orient_dir / "a2.jpg", quality=95, exif=exif)
        with self.assertRaisesRegex(ValueError, "方向"):
            media.sequence_preflight(
                media.sort_paths(list(orient_dir.glob("*.jpg")), tl.natural_key))

        time_dir = self.root / "time"
        time_dir.mkdir()
        for index, day in enumerate((4, 3, 2), 1):
            stamp = Image.Exif()
            stamp[306] = f"2025:01:0{day} 00:00:00"
            Image.fromarray(array).save(time_dir / f"t{index:03d}.jpg", quality=95, exif=stamp)
        report = media.sequence_preflight(
            media.sort_paths(list(time_dir.glob("*.jpg")), tl.natural_key))
        self.assertIn("time_regression", {item["code"] for item in report["warnings"]})


class SixteenBitImages(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_16bit_rgb_tiff_preserves_depth_and_channels(self):
        rng = np.random.default_rng(11)
        rgb = rng.integers(0, 65536, (12, 16, 3), dtype=np.uint16)
        path = self.root / "rgb16.tiff"
        self.assertTrue(cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
        linear = media.Frame(path, "jpg", None, None).linear()
        self.assertEqual(linear.dtype, np.uint16)
        np.testing.assert_array_equal(linear, media.TO_LINEAR16[rgb])

        gradient = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        rgb = np.stack((gradient, 65535 - gradient, gradient // 3), axis=-1)
        ramp = self.root / "ramp16.tiff"
        self.assertTrue(cv2.imwrite(str(ramp), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
        linear = media.Frame(ramp, "jpg", None, None).linear()
        self.assertEqual(linear.dtype, np.uint16)
        self.assertGreater(np.unique(linear).size, 20000)
        direct = tl.imread_any(ramp)
        self.assertEqual(direct.dtype, np.uint16)
        np.testing.assert_array_equal(direct, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        self.assertGreater(np.unique(direct).size, 20000)

    def test_16bit_png_and_8bit_unchanged(self):
        rng = np.random.default_rng(12)
        rgb = rng.integers(0, 65536, (10, 14, 3), dtype=np.uint16)
        png = self.root / "rgb16.png"
        self.assertTrue(cv2.imwrite(str(png), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
        linear = media.Frame(png, "jpg", None, None).linear()
        self.assertEqual(linear.dtype, np.uint16)
        np.testing.assert_array_equal(linear, media.TO_LINEAR16[rgb])

        bgr = rng.integers(0, 256, (10, 14, 3), dtype=np.uint8)
        png8 = self.root / "eight.png"
        self.assertTrue(cv2.imwrite(str(png8), bgr))
        expected = cv2.LUT(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), media.TO_LINEAR)
        np.testing.assert_array_equal(media.Frame(png8, "jpg", None, None).linear(), expected)

    def test_unsupported_inputs_rejected(self):
        rgba = np.full((8, 8, 4), 120, np.uint8)
        for name, array in (("rgba.png", rgba), ("rgba.tiff", rgba)):
            path = self.root / name
            self.assertTrue(cv2.imwrite(str(path), array))
            with self.assertRaisesRegex(ValueError, "透明"):
                media.Frame(path, "jpg", None, None).linear()
        gray16 = (np.arange(64, dtype=np.uint16).reshape(8, 8) * 900)
        path = self.root / "gray16.png"
        self.assertTrue(cv2.imwrite(str(path), gray16))
        with self.assertRaisesRegex(ValueError, "16 位"):
            media.Frame(path, "jpg", None, None).linear()
        rgb16 = np.dstack([gray16, gray16, gray16])
        rgba16 = np.dstack([rgb16, gray16])
        path = self.root / "rgba16.tiff"
        self.assertTrue(cv2.imwrite(str(path), rgba16))
        with self.assertRaisesRegex(ValueError, "透明"):
            media.Frame(path, "jpg", None, None).linear()
        palette = Image.new("P", (8, 8))
        path = self.root / "palette.png"
        palette.save(path, transparency=0)
        with self.assertRaisesRegex(ValueError, "透明|调色板"):
            media.Frame(path, "jpg", None, None).linear()

    def test_icc_and_orientation(self):
        rgb = np.random.default_rng(13).integers(0, 256, (20, 30, 3), dtype=np.uint8)
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        tagged = self.root / "tagged.tiff"
        Image.fromarray(rgb).save(tagged, icc_profile=srgb)
        bgr, info = media.decode_photo(tagged)
        self.assertEqual(info["bit_depth"], 8)
        self.assertIn("sRGB", info["icc"])
        np.testing.assert_array_equal(bgr, rgb[:, :, ::-1])

        broken = self.root / "broken_icc.tiff"
        Image.fromarray(rgb).save(broken, icc_profile=b"not an icc profile")
        with self.assertRaisesRegex(ValueError, "ICC"):
            media.decode_photo(broken)

        array = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
        methods = {
            2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
            4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
            6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE,
            8: Image.Transpose.ROTATE_90}
        for orientation, method in methods.items():
            expected = np.asarray(Image.fromarray(array).transpose(method))
            np.testing.assert_array_equal(media._apply_orientation(array, orientation), expected)
        exif = Image.Exif()
        exif[274] = 6
        rotated = self.root / "rotated.jpg"
        Image.fromarray(rgb).save(rotated, quality=95, exif=exif)
        decoded, info = media.decode_photo(rotated)
        with Image.open(rotated) as opened:
            expected = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))[:, :, ::-1]
        self.assertEqual(info["orientation"], 6)
        np.testing.assert_array_equal(decoded, expected)


class RawPreflight(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    @staticmethod
    def fake_module(frames):
        class Sizes:
            def __init__(self, width, height):
                self.width, self.height = width, height

        class Raw:
            def __init__(self, spec):
                self.spec = spec
                self.sizes = Sizes(*spec.get("size", (640, 360)))
                self.camera_whitebalance = spec["wb"]
                self.white_level = 4095
                self.black_level = 64
                self.raw_image_visible = spec["pixels"]
                self.raw_colors_visible = spec["colors"]

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class Module:
            def imread(self, name):
                return Raw(frames[Path(name).name])

        return Module()

    def fake_frames(self, clipped_first=True):
        colors = np.tile([[0, 1], [3, 2]], (8, 8))
        clean = np.full((16, 16), 1000, np.uint16)
        clipped = np.full((16, 16), 4095, np.uint16) if clipped_first else clean.copy()
        return {
            "a.dng": dict(wb=[2.0, 1.0, 1.2, 1.0], pixels=clipped, colors=colors),
            "b.dng": dict(wb=[1.5, 1.0, 1.1, 1.0], pixels=clean, colors=colors),
            "c.dng": dict(wb=[1.7, 1.0, 1.3, 1.0], pixels=clean, colors=colors),
        }

    def test_raw_preflight_selects_neutral_frame_and_reports_clipping(self):
        frames = self.fake_frames(clipped_first=True)
        module = self.fake_module(frames)
        paths = [self.root / name for name in ("a.dng", "b.dng", "c.dng")]
        with patch.object(media, "decoder", return_value=module):
            info = media.raw_preflight(paths, None)
        self.assertEqual(info["selected_index"], 1)
        self.assertEqual(info["wb_source"], "frame:1")
        self.assertEqual(info["wb"], [1.5, 1.0, 1.1, 1.0])
        self.assertTrue(info["highlight_clipped"])
        self.assertGreater(info["max_clip_fraction"], .005)
        self.assertIn("highlight_clipped", {w["code"] for w in info["warnings"]})
        self.assertEqual(info["size"], [640, 360])

        with patch.object(media, "decoder", return_value=module):
            info = media.raw_preflight(paths, None, sample_count=2)
            self.assertIn(0, info["sampled_indices"])
        with patch.object(media, "decoder", return_value=module):
            info = media.raw_preflight(paths, [1.1, 1.0, 1.0, 1.0])
        self.assertEqual(info["wb_source"], "user")
        self.assertEqual(info["wb"], [1.1, 1.0, 1.0, 1.0])

    def test_raw_preflight_rejects_size_change(self):
        frames = self.fake_frames(clipped_first=False)
        frames["c.dng"]["size"] = (800, 600)
        module = self.fake_module(frames)
        paths = [self.root / name for name in ("a.dng", "b.dng", "c.dng")]
        with patch.object(media, "decoder", return_value=module):
            with self.assertRaisesRegex(ValueError, "尺寸|方向"):
                media.raw_preflight(paths, None)

    def test_raw_proxy_uses_half_size_development_when_small(self):
        calls = []

        class FakeSeq:
            def develop(self, raw, wb, half=False):
                calls.append(half)
                h, w = (50, 100) if half else (100, 200)
                return np.full((h, w, 3), 1000, np.uint16)

        class Raw:
            class Sizes:
                width, height = 200, 100

            sizes = Sizes()

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        class RawPy:
            def imread(self, path):
                return Raw()

        @contextmanager
        def fake_decoding(source):
            yield RawPy()

        with patch.object(media, "engine", return_value=(FakeSeq(), None)), \
                patch.object(media, "decoding", fake_decoding):
            proxy = media.Frame(self.root / "fake.dng", "raw", [1, 1, 1, 1], None).proxy(50)
        self.assertEqual(calls, [True])
        self.assertEqual(proxy.dtype, np.uint8)
        self.assertEqual(proxy.shape, (25, 50, 3))


class ReferenceAndColor(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_grade_ignores_legacy_audit_and_rejects_audit_recipe(self):
        args = SimpleNamespace(deflicker=None, defl_strength=None)
        grade = media.Grade(args, {"fps": 30, "_reference_audit": {"frames": [0]}}, 4, True)
        self.assertEqual(grade.config, {"fps": 30})
        with self.assertRaisesRegex(ValueError, "只读审计"):
            media.Grade(args, {"readonly": True, "recipe_file": "recipe.json"}, 4, True)

    def test_recipe_audit_manifest_lut_roundtrip(self):
        out = self.root / "artifacts"
        out.mkdir()
        config = {"fps": 25, "rgb_gain": [1, 1, 1]}
        frames = [0, 3]
        tables = np.tile(np.arange(65536, dtype="f"), (2, 3, 1))
        cubes = np.full((2, 33, 33, 33, 3), .5, "f")
        details = np.zeros((2, 2), "f")
        phase = np.array([0., .3, .6, 1., 1.])
        meta = dict(model="test", frames=frames, domain="SDR display BGR")
        assets = [dict(frame=0, sha256="a", source="r0.jpg"),
                  dict(frame=3, sha256="b", source="r3.jpg")]
        audit = sg.write_reference_artifacts(
            out, config, meta, frames, tables, cubes, details, phase,
            assets=assets, frame_count=5)
        self.assertTrue(audit["readonly"])
        self.assertTrue(audit["artifact_check"]["ok"])
        self.assertEqual(json.loads((out / "recipe.json").read_text(encoding="utf8")), config)
        self.assertNotIn("_reference_audit",
                         json.loads((out / "look.json").read_text(encoding="utf8")))
        self.assertEqual(json.loads((out / "reference_assets.json").read_text(encoding="utf8")),
                         {"count": 2, "assets": assets})
        self.assertTrue(sg.verify_reference_artifacts(out)["ok"])
        (out / "recipe.json").write_text(json.dumps({"fps": 24}), encoding="utf8")
        self.assertFalse(sg.verify_reference_artifacts(out)["ok"])

    def test_reference_grade_writes_transition_audit_and_reloads_recipe(self):
        out = self.root / "grade"
        out.mkdir()
        rng = np.random.default_rng(21)

        class Frame:
            def __init__(self, index):
                self.index = index

            def linear(self):
                g = (np.linspace(0, 1, 64)[None, :, None]
                     + np.linspace(0, 1, 48)[:, None, None]) / 2
                rgb = np.dstack((g, g * (.92 + .02 * self.index), g * (.98 - .01 * self.index)))
                return np.clip(np.rint(rgb * 65535), 0, 65535).astype(np.uint16)

        files = [Frame(i) for i in range(6)]
        refs = {}
        for frame in (0, 5):
            path = self.root / f"ref{frame}.jpg"
            cv2.imwrite(str(path), rng.integers(0, 256, (48, 64, 3), dtype=np.uint8))
            refs[frame] = path
        targets = {frame: np.full((48, 64, 3), .4 + .02 * frame, np.float32) for frame in refs}

        def apply(rgb, index):
            return np.clip(rgb, 0, 65535).astype(np.uint16)

        args = SimpleNamespace(
            matches=refs,
            ref_samples={frame: ([0, 0, 1, 1], targets[frame]) for frame in refs},
            ref_meta={frame: dict(style_only=True, source=str(refs[frame]), frame=frame,
                                  matched_by="explicit", crop=[0, 0, 1, 1], profile="测试")
                      for frame in refs},
            grade=SimpleNamespace(config={"fps": 30}, apply=apply),
            light_track=(np.array([0, 2, 4, 5]), np.zeros((4, 12))),
            plan={"scene": {"selected": "nature", "city": None}, "grade": {}},
            mode="static", input_info={}, reference_info={})
        sg.ReferenceGrade(args, files, out)
        self.assertEqual(sorted(p.name for p in out.iterdir()),
                         ["audit.json", "look.json", "recipe.json",
                          "reference_assets.json", "reference_grade.npz", "transition.csv"])
        audit = json.loads((out / "audit.json").read_text(encoding="utf8"))
        self.assertTrue(audit["artifact_check"]["ok"])
        self.assertEqual(audit["anchors"], [0, 5])
        transition = audit["transition"]
        self.assertEqual(transition["status"], "pass")
        self.assertEqual(transition["probe_frames"], [1, 2, 4])
        self.assertTrue(transition["checks"]["intermediate_sampled"])
        self.assertTrue(args.reference_info["transition"]["probe_frames"])
        assets = json.loads((out / "reference_assets.json").read_text(encoding="utf8"))
        self.assertEqual(assets["count"], 2)
        for item in assets["assets"]:
            digest = hashlib.sha256(Path(item["source"]).read_bytes()).hexdigest()
            self.assertEqual(item["sha256"], digest)
        self.assertNotIn("_reference_audit",
                         json.loads((out / "look.json").read_text(encoding="utf8")))
        recipe = json.loads((out / "recipe.json").read_text(encoding="utf8"))
        grade = media.Grade(SimpleNamespace(deflicker=None, defl_strength=None), recipe, 6, True)
        self.assertEqual(grade.config, recipe)

    def test_transition_check_detects_injected_intermediate_cast(self):
        class Frame:
            def __init__(self, index):
                self.index = index

            def linear(self):
                base = np.full((48, 64, 3), 0.5, np.float32)
                if self.index == 2:
                    base[..., 1] = .9
                return np.rint(base * 65535).astype(np.uint16)

        class Ref:
            def apply(self, image, index):
                if index == 2:
                    out = image.astype("f")
                    out[..., 2] = np.clip(out[..., 2] * 2.2, 0, 65535)
                    return out.astype(np.uint16)
                return image

        args = SimpleNamespace(
            matches={0: self.root / "a.jpg", 4: self.root / "b.jpg"},
            ref_samples={0: ([0, 0, 1, 1], np.zeros((48, 64, 3), np.float32)),
                         4: ([0, 0, 1, 1], np.zeros((48, 64, 3), np.float32))},
            grade=SimpleNamespace(config={}, apply=lambda rgb, i: rgb))
        files = [Frame(i) for i in range(5)]
        report = sg._transition_audit(args, files, Ref())
        self.assertTrue(report["checks"]["intermediate_sampled"])
        self.assertFalse(all(report["checks"][name] for name in
                             ("anchors_consistent", "temporal_chroma_stable",
                              "temporal_light_stable")))
        self.assertIn(report["status"], ("warning", "fail"))

    def test_dither_is_fixed_bounded_and_zero_mean(self):
        from scripts import output_quality as oq
        self.assertTrue(oq.DITHER_POLICY["temporal"].startswith("deterministic"))
        image = np.full((150, 140, 3), 32768, np.uint16)
        first = oq.dither_10bit(image)
        second = oq.dither_10bit(image)
        np.testing.assert_array_equal(first, second)
        delta = first.astype("f") - image.astype("f")
        self.assertLessEqual(np.abs(delta).max(), 32.0001)
        self.assertLess(abs(float(delta.mean())), .25)
        black = oq.dither_10bit(np.zeros((130, 130, 3), np.uint16))
        white = oq.dither_10bit(np.full((130, 130, 3), 65535, np.uint16))
        self.assertEqual(black.min(), 0)
        self.assertEqual(white.max(), 65535)
        with self.assertRaises(ValueError):
            oq.dither_10bit(np.zeros((8, 8), np.uint16))

    def test_align_frame_prefiltered_cli_sampling(self):
        source = self.root / "src"
        source.mkdir()
        rng = np.random.default_rng(31)
        gray = cv2.GaussianBlur(rng.integers(0, 256, (270, 480), dtype=np.uint8), (5, 5), 1)
        for index in range(4):
            cv2.imwrite(str(source / f"f{index+1:03d}.png"), np.roll(gray, index, axis=1))
        sinks = []

        class Sink:
            def __init__(self, args, **kwargs):
                self.args = args
                self.stdin = self
                self.stderr = io.BytesIO()
                self.bytes = 0
                self.frames = 0

            def write(self, data):
                self.bytes += len(data)
                self.frames += 1

            def close(self):
                pass

            def wait(self):
                return 0

        def capture(*args, **kwargs):
            sink = Sink(*args, **kwargs)
            sinks.append(sink)
            return sink

        output = self.root / "result"
        argv = ["timelapse", "run", str(source), "--out", str(output),
                "--width", "240", "--height", "135", "--no-master", "--no-verify",
                "--panel-mode", "resize", "--mode", "static", "--no-lock",
                "--no-row-stabilize", "--no-deflicker", "--no-log",
                "--fps", "25", "--preset", "ultrafast"]
        with patch.object(tl, "subprocess", Popen=capture), \
                patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
            tl.main()
        self.assertEqual(len(sinks), 1)
        self.assertEqual(sinks[0].bytes, 4 * 1920 * 1080 * 2 * 3)
        analysis = json.loads((output / "analysis.json").read_text(encoding="utf8"))
        self.assertEqual(analysis["crop"], [240, 134, 120, 68])
        crop_w, crop_h = analysis["crop"][:2]
        self.assertEqual(crop_w * 134, crop_h * 240)
        self.assertEqual(analysis["native_check"]["aspect"],
                         analysis["native_check"]["target_aspect"])
        self.assertFalse(analysis["lock"])
        self.assertTrue((output / "report.txt").is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
