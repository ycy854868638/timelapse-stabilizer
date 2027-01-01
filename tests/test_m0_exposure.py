"""E01/E02/E03 regressions using synthetic images only. No user media required."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import city_light as city
from scripts import timelapse as tl
from scripts import tl_media as media


def _write_ev_sequence(root, n=32, step=None, flicker=0.0, missing=()):
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.integers(40, 110, (180, 320), dtype=np.uint8), (5, 5), 1)
    base = cv2.cvtColor(base, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
    lin = tl._srgb_to_lin(base)
    root.mkdir(parents=True, exist_ok=True)
    files = []
    for i in range(n):
        ev = 0.04 * i
        if flicker:
            ev += flicker * (1 if i % 2 else -1)
        if step is not None and i >= step[0]:
            ev += step[1]
        img = tl._lin_to_srgb(np.clip(lin * (2 ** ev), 0, 1))
        if i in missing:
            img = np.zeros_like(img)
        path = root / f"{i:03}.png"
        cv2.imwrite(str(path), (img * 255 + 0.5).astype(np.uint8))
        files.append(path)
    return files


def _measure(files, shifts=None, strength=1.0):
    sides, details = [], {}
    with redirect_stdout(io.StringIO()):
        corr, ys, ev = tl.measure_flicker(
            files, shifts, [0, 0, 1, 1], sigma=10.0, limit=0.5,
            strength=strength, sides=sides, details=details)
    return corr, ys, ev, sides, details


class ExposureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.ramp = _write_ev_sequence(root / "ramp")
        cls.missing8 = _write_ev_sequence(root / "missing8", missing=tuple(range(12, 20)))
        cls.missing1 = _write_ev_sequence(root / "missing1", missing=(15,))
        cls.flick = _write_ev_sequence(root / "flick", flicker=0.05)
        cls.flick8 = _write_ev_sequence(
            root / "flick8", flicker=0.05, missing=tuple(range(12, 20)))
        cls.step = _write_ev_sequence(root / "step", step=(16, 0.5))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_strength_constant_ramp_with_missing(self):
        missing = ([(0.04, 0.04)] * 12 + [(np.nan, np.nan)] * 8
                   + [(0.04, 0.04)] * 12)
        value, note = tl.flicker_strength(missing)
        self.assertEqual(value, 0.0)
        self.assertIn("24/32", note)
        self.assertEqual(tl.flicker_strength([(0.04, 0.04)] * 32)[0], 0.0)
        flick = [(0.04 + f, 0.04 + f) for f in [0.05, -0.05] * 16]
        self.assertGreaterEqual(tl.flicker_strength(flick)[0], 0.8)
        one_side = [(0.04 + (0.05 if i % 2 else -0.05), 0.04) for i in range(32)]
        self.assertEqual(tl.flicker_strength(one_side)[0], 0.0)

    def test_ramp_missing_does_not_trigger_or_predict_across_gap(self):
        corr, ys, ev, sides, details = _measure(self.missing8)
        value, note = tl.flicker_strength(sides)
        self.assertEqual(value, 0.0, note)
        self.assertLess(float(np.abs(ev).max()), 0.01)
        self.assertEqual(int(details["bridged"].sum()), 0)
        self.assertLess(float(np.abs(ev[12:20]).max()), 1e-12)
        self.assertGreater(int((~details["valid"]).sum()), 0)
        for obs in details["observations"]:
            self.assertIsInstance(obs, tl.ExposureObservation)
            self.assertTrue(np.isfinite([obs.points, obs.saturation, obs.dispersion]).all())
        # A one-frame dropout is bridged only from two agreeing anchors.
        _, _, ev_short, sides_short, short = _measure(self.missing1)
        self.assertEqual(int(short["bridged"].sum()), 2)
        self.assertEqual(tl.flicker_strength(sides_short)[0], 0.0)
        self.assertLess(float(np.abs(ev_short).max()), 0.01)

    def test_periodic_flicker_is_reduced_with_and_without_gap(self):
        _, ys, ev, sides, details = _measure(self.flick)
        strength, note = tl.flicker_strength(sides)
        self.assertGreaterEqual(strength, 0.8, note)
        before = float(np.std(np.diff(ys)))
        after = float(np.std(np.diff(ys + ev)))
        self.assertLess(after, before * 0.6)
        self.assertEqual(int(details["valid"].sum()), 31)
        _, _, ev8, sides8, details8 = _measure(self.flick8)
        self.assertGreaterEqual(tl.flicker_strength(sides8)[0], 0.8)
        self.assertEqual(int(details8["bridged"].sum()), 0)
        self.assertLess(float(np.abs(ev8[12:20]).max()), 1e-12)
        self.assertLess(float(np.abs(ev8).max()), 0.08)

    def test_persistent_exposure_step_and_exif_evidence(self):
        _, _, _, _, details = _measure(self.step)
        obs = details["observations"]
        step_obs = obs[15]  # frame 16
        self.assertTrue(step_obs.valid)
        self.assertAlmostEqual(float(step_obs.step[0]), 0.5, delta=0.08)
        self.assertAlmostEqual(float(step_obs.sides[0]), 0.5, delta=0.08)
        self.assertAlmostEqual(float(step_obs.sides[1]), 0.5, delta=0.08)

        def exif(path):
            i = int(Path(path).stem)
            detail = dict(shutter=0.01 if i < 16 else 0.01 * 2 ** 0.5,
                          f_number=2.8, iso=200.0)
            return (0.0 if i < 16 else -0.5), detail

        with patch.object(tl, "_exif_ev", side_effect=exif):
            cands = tl.exif_exposure_steps(self.step, obs)
            full = tl.exif_exposure_steps(self.step, [None] + obs)
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]["frame"], 16)
        self.assertEqual(cands[0]["status"], "confirmed")
        self.assertIn("shutter", cands[0]["changes"])
        self.assertAlmostEqual(cands[0]["exif_delta_ev"], 0.5, places=4)
        self.assertEqual(full, cands)

        def wrong_way(path):
            i = int(Path(path).stem)
            return (0.0 if i < 16 else 0.5), dict(shutter=0.01, f_number=2.8, iso=200.0)

        with patch.object(tl, "_exif_ev", side_effect=wrong_way):
            conflict = tl.exif_exposure_steps(self.step, obs)
        self.assertEqual(conflict[0]["status"], "conflict")
        with patch.object(tl, "_exif_ev", side_effect=exif):
            only = tl.exif_exposure_steps(self.step, None)
        self.assertEqual(only[0]["status"], "exif_only")
        self.assertIsNone(only[0]["measured_ev"])

    def test_exif_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "exif.jpg"
            im = Image.fromarray(np.zeros((20, 30, 3), dtype=np.uint8))
            exif = im.getexif()
            exif[33434], exif[33437], exif[34855] = 1 / 100, 2.8, 200
            im.save(path, exif=exif)
            ev, detail = tl._exif_ev(path)
        self.assertIsNotNone(ev)
        expected = np.log2(2.8 * 2.8 * 100) - np.log2(2.0)
        self.assertAlmostEqual(ev, expected, places=5)
        self.assertAlmostEqual(detail["shutter"], 0.01)
        self.assertAlmostEqual(detail["f_number"], 2.8)
        self.assertAlmostEqual(detail["iso"], 200)

    def test_exposure_plan_separates_proposed_and_applied(self):
        guard = np.ones(32, dtype=float)
        guard[14:18] = 0.0
        a = SimpleNamespace(deflicker=None, defl_strength=None, defl_sigma=10,
                            defl_limit=0.5, roi=[0, 0, 1, 1], plan={},
                            light_guard=guard)
        with redirect_stdout(io.StringIO()):
            out = tl.exposure_plan(self.flick, None, a)
        self.assertIsNotNone(out)
        report = a.plan["exposure"]
        self.assertGreater(report["proposed"]["max_abs_ev"], 0.04)
        self.assertTrue(report["light_guard"])
        self.assertEqual(report["light_guard_min"], 0.0)
        self.assertEqual(float(np.abs(out[2][14:18]).max()), 0.0)
        self.assertGreater(float(np.abs(a.exposure_proposed_ev[14:18]).max()), 0.01)
        self.assertLessEqual(report["applied"]["max_abs_ev"],
                             report["proposed"]["max_abs_ev"] + 1e-9)
        self.assertEqual(report["observations"]["total"], 31)
        self.assertEqual(report["observations"]["valid"], 31)
        self.assertEqual(report["observations"]["missing"], 0)
        self.assertGreater(report["observations"]["min_points"], 0)
        for key in ("max_saturation", "max_dispersion", "bridged"):
            self.assertIn(key, report["observations"])

        b = SimpleNamespace(deflicker=None, defl_strength=0.5, defl_sigma=10,
                            defl_limit=0.5, roi=[0, 0, 1, 1], plan={})
        with redirect_stdout(io.StringIO()):
            outb = tl.exposure_plan(self.flick, None, b)
        manual = b.plan["exposure"]
        self.assertFalse(manual["light_guard"])
        self.assertAlmostEqual(manual["applied"]["max_abs_ev"],
                               0.5 * manual["proposed"]["max_abs_ev"], places=5)
        self.assertTrue(np.isfinite(outb[0]).all())

    def test_moving_shifts_initialize_exposure_matching(self):
        rng = np.random.default_rng(11)
        lin = cv2.GaussianBlur(rng.integers(30, 90, (360, 1600), dtype=np.uint8), (5, 5), 1)
        lin = cv2.cvtColor(lin, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
        lin = tl._srgb_to_lin(lin)
        pan, n = 40, 14
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = []
            for i in range(n):
                ev = 0.04 * i + 0.05 * (1 if i % 2 else -1)
                x0 = 30 + i * pan
                img = tl._lin_to_srgb(np.clip(lin[:, x0:x0 + 640] * (2 ** ev), 0, 1))
                path = root / f"{i:03}.png"
                cv2.imwrite(str(path), (img * 255 + 0.5).astype(np.uint8))
                files.append(path)
            shifts = np.zeros((n, 6))
            shifts[:, 0] = -pan * np.arange(n)
            shifts[:, 3] = 1.0
            _, _, _, sides_without, without = _measure(files, None)
            _, _, _, sides, with_shifts = _measure(files, shifts)
        valid_sides_plain = int(np.isfinite(np.asarray(sides_without)).all(axis=1).sum())
        valid_sides_shift = int(np.isfinite(np.asarray(sides)).all(axis=1).sum())
        self.assertGreater(valid_sides_shift, valid_sides_plain)
        self.assertGreaterEqual(int(with_shifts["valid"].sum()),
                                int(without["valid"].sum()))
        self.assertGreaterEqual(tl.flicker_strength(sides)[0], 0.8)


class GradeExposureTests(unittest.TestCase):
    def _report_grade(self):
        grade = object.__new__(media.Grade)
        grade.strength = 1.0
        return grade

    def test_report_exposure_splits_proposed_and_applied(self):
        n = 8
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            proposed_info = {"static_EV_before": [4, 0.4],
                             "static_EV_after": [4, 0.2],
                             "after_global_EV": {"patch": [4, 0.1]}}
            (out / "jumps.json").write_text(json.dumps(proposed_info))
            rel = np.arange(n) * 0.04
            with (out / "tracks.csv").open("w", encoding="utf-8-sig") as f:
                f.write("frame,relative_G_EV,correction_EV,red_delta_EV,blue_delta_EV,patch\n")
                for i in range(n):
                    f.write(f"{i},{rel[i]},0,0,0,0.5\n")
            proposed = np.zeros((n, 3), dtype="f")
            proposed[:, 1] = 0.1
            applied = proposed * 0.25
            local = np.full((n, 1), 0.04, dtype="f")
            guard = np.ones(n, dtype="f")
            guard[4] = 0.25
            a = SimpleNamespace(plan={})
            with redirect_stdout(io.StringIO()):
                self._report_grade()._report_exposure(
                    a, out, proposed, local, applied, local * 0.25, guard)
            report = json.loads((out / "exposure_report.json").read_text())
            jumps = json.loads((out / "jumps.json").read_text())
        self.assertAlmostEqual(report["proposed"]["max_abs_ev"], 0.1, places=5)
        self.assertAlmostEqual(report["applied"]["max_abs_ev"], 0.025, places=5)
        self.assertAlmostEqual(report["applied"]["max_abs_local"], 0.01, places=5)
        self.assertTrue(report["light_guard"])
        self.assertEqual(jumps["static_EV_after"], proposed_info["static_EV_after"])
        self.assertEqual(jumps["proposed"]["static_EV_after"], [4, 0.2])
        self.assertEqual(jumps["applied"]["applied_status"], "recomputed_from_tracks")
        expected = [int(np.argmax(np.abs(np.diff(rel + applied[:, 1]))) + 1),
                    round(float(np.max(np.abs(np.diff(rel + applied[:, 1])))), 5)]
        self.assertEqual(jumps["applied"]["static_EV_after"], expected)
        self.assertNotEqual(jumps["applied"]["static_EV_after"], 0.2)
        self.assertEqual(a.plan["exposure"], report)

    def test_report_without_tracks_does_not_relabel_proposed_as_applied(self):
        n = 5
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "jumps.json").write_text(json.dumps(
                {"static_EV_before": [2, 0.3], "static_EV_after": [2, 0.15]}))
            proposed = np.ones((n, 3), dtype="f") * 0.1
            a = SimpleNamespace(plan={})
            with redirect_stdout(io.StringIO()):
                self._report_grade()._report_exposure(
                    a, out, proposed, np.ones((n, 1), dtype="f"),
                    proposed * 0.5, np.ones((n, 1), dtype="f") * 0.5,
                    np.ones(n, dtype="f"))
            report = json.loads((out / "exposure_report.json").read_text())
        self.assertIsNone(report["applied"]["jumps"]["static_EV_after"])
        self.assertEqual(report["applied"]["jumps"]["applied_status"], "unmeasured")

    def test_prepare_applies_strength_guard_before_report(self):
        n = 6
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            grade = object.__new__(media.Grade)
            grade.corr = np.zeros((n, 3), dtype="f")
            grade.local = np.zeros((n, 2), dtype="f")
            grade.config = {}
            grade.transfer = None
            grade.use_regions = True
            grade.strength = 0.5
            grade.balance = np.array([0.1, 0.0, -0.1], dtype="f")

            class Plan:
                def measure(self, source, config, folder):
                    (folder / "jumps.json").write_text(json.dumps(
                        {"static_EV_before": [2, 0.4], "static_EV_after": [2, 0.1]}))
                    return (np.tile(np.array([0.1, 0.2, 0.3], dtype="f"), (n, 1)),
                            np.ones((n, 2), dtype="f"))

                def update(self, **kwargs):
                    pass

            grade.plan = Plan()
            guard = np.ones(n, dtype="f")
            guard[2] = 0.0
            a = SimpleNamespace(plan={}, light_guard=guard)
            with redirect_stdout(io.StringIO()):
                grade.prepare(a, out, None, False, 100, 100)
            report = json.loads((out / "exposure_report.json").read_text())
            with np.load(out / "correction.npz") as data:
                corr, local = data["corr"], data["local"]
        self.assertAlmostEqual(report["proposed"]["max_abs_ev"], 0.3, places=5)
        self.assertAlmostEqual(report["applied"]["max_abs_ev"], 0.15, places=5)
        self.assertTrue(report["light_guard"])
        np.testing.assert_allclose(corr[0], [0.15, 0.1, 0.05], atol=1e-6)
        np.testing.assert_allclose(corr[2], [0.1, 0.0, -0.1], atol=1e-6)
        np.testing.assert_allclose(local[2], [0.0, 0.0], atol=1e-6)


class CityExposureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        scene = cv2.GaussianBlur(
            rng.integers(15, 80, (360, 1200, 3), dtype=np.uint8), (5, 5), 1)
        scene[:150] = (scene[:150].astype("f") * 0.5 + 30).astype("u1")
        for x in range(280, 421, 20):
            for y in range(190, 271, 20):
                cv2.circle(scene, (x, y), 4, (160, 200, 255), -1)
        pan = 12
        frames = [scene[:, 50 + i * pan:50 + i * pan + 640].copy() for i in range(32)]
        switched = [f.copy() for f in frames]
        for i, frame in enumerate(switched):
            if i >= 16:
                x0 = 50 + i * pan
                for x in range(500, 621, 20):
                    for y in range(110, 171, 20):
                        cv2.circle(frame, (x - x0, y), 5, (180, 220, 255), -1)
        cls.pan_frames = frames
        cls.switch_frames = switched

    def test_event_evidence_and_edit_intervals(self):
        base = np.zeros((160, 182))
        base[:, -2:] = [90, 45]
        data = base.copy()
        data[80:, :16] = 0.16
        events = city.detect(data)
        self.assertEqual([e["peak"] for e in events], [80])
        event = events[0]
        for key in ("sky_delta", "road_delta", "confidence"):
            self.assertIn(key, event)
        self.assertGreater(event["confidence"], 0.7)
        self.assertIn("evidence", event)
        flash = base.copy()
        flash[80, :18] = 0.25
        self.assertEqual(city.detect(flash), [])
        exposure = base.copy()
        exposure[80:, :16] = 0.16
        exposure[80:, -2:] *= 1.3
        self.assertEqual(city.detect(exposure), [])
        passing = base.copy()
        passing[np.arange(160), np.arange(160) % 40] = 0.6
        self.assertEqual(city.detect(passing), [])
        edited = city.edit_events(events, add=[(30, 35), (50, 55, 60)],
                                  remove=[{"peak": 80}])
        self.assertEqual([(e["start"], e["peak"], e["end"]) for e in edited],
                         [(30, 32, 35), (50, 55, 60)])
        self.assertTrue(all(e["evidence"].get("manual") for e in edited))
        guard = city.protection(160, events)
        self.assertEqual(guard[80], 0.0)

    def test_moving_background_alignment_removes_pan_false_events(self):
        self.assertTrue(city.estimate_moving(self.pan_frames))
        self.assertFalse(city.estimate_moving([self.pan_frames[0]] * 10))
        fixed = city.detect(city.observe_sequence(self.pan_frames, moving=False),
                            moving=False)
        moving = city.detect(city.observe_sequence(self.pan_frames, moving=True),
                             moving=True)
        self.assertGreater(len(fixed), 0)
        self.assertEqual(moving, [])
        switched = city.detect(city.observe_sequence(self.switch_frames, moving=True),
                               moving=True)
        self.assertTrue(switched)
        self.assertLessEqual(abs(switched[0]["peak"] - 16), 2)
        self.assertGreater(switched[0]["confidence"], 0.5)
        self.assertEqual(city.protection(32, switched)[switched[0]["peak"]], 0.0)

    def test_monitor_uses_alignment_only_for_moving(self):
        ids = np.arange(32)
        track = np.zeros((32, 12))
        track[:, 2], track[:, 3], track[:, 9] = 40, 20, 0.1
        for moving, frames, method in (
                (True, self.switch_frames, "background_alignment"),
                (False, self.pan_frames, "fixed_tiles")):
            monitor = city.Monitor(32, moving=moving)
            for i, frame in enumerate(frames):
                monitor.observe(i, frame)
            a = SimpleNamespace(mode="moving" if moving else "static",
                                light_track=(ids, track), plan={"scene": {}},
                                grade=None, defl_sigma=10, win=0)
            with redirect_stdout(io.StringIO()):
                monitor.finish(a)
            info = a.plan["scene"]["city"]
            self.assertEqual(info["tracking"]["method"], method)
            if moving:
                self.assertTrue(info["events"])
                self.assertEqual(a.light_guard[info["events"][0]["peak"]], 0.0)
            else:
                self.assertEqual(info["tracking"]["max_shift_px"], 0.0)

    def test_city_guard_suppresses_global_deflicker_at_switch(self):
        rng = np.random.default_rng(532)
        base = cv2.GaussianBlur(
            rng.integers(10, 115, (360, 640, 3), dtype=np.uint8), (3, 3), 0)
        base = cv2.cvtColor(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY),
                            cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0
        for x in range(8, 635, 14):
            cv2.line(base, (x, 120), (x, 314), (0.45, 0.45, 0.45), 2)
            for y in range(132, 285, 32):
                cv2.circle(base, (x, y), 2, (0.9, 0.75, 0.6), -1)
        lin = tl._srgb_to_lin(base)
        frames, files = [], []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(32):
                img = base.copy()
                if i >= 16:
                    for x in range(50, 580, 16):
                        for y in range(180, 301, 24):
                            cv2.circle(img, (x, y), 6, (0.25, 0.4, 1.0), -1)
                ev = 0.04 * i + 0.05 * (1 if i % 2 else -1)
                out = tl._lin_to_srgb(np.clip(
                    tl._srgb_to_lin(np.clip(img, 0, 1)) * 2 ** ev, 0, 1))
                frame = (out * 255 + 0.5).astype(np.uint8)
                frames.append(frame)
                path = root / f"{i:03}.png"
                cv2.imwrite(str(path), frame)
                files.append(path)
            events = city.detect(city.observe_sequence(frames, moving=False))
            self.assertTrue(events)
            guard = city.protection(32, events, sigma=10)
            a = SimpleNamespace(deflicker=None, defl_strength=None, defl_sigma=10,
                                defl_limit=0.5, roi=[0, 0, 1, 1], plan={},
                                light_guard=guard)
            with redirect_stdout(io.StringIO()):
                out = tl.exposure_plan(files, None, a)
        self.assertIsNotNone(out)
        report = a.plan["exposure"]
        self.assertTrue(report["light_guard"])
        self.assertGreaterEqual(float(np.abs(guard).min()), 0.0)
        self.assertEqual(float(np.abs(out[2][guard == 0]).max()), 0.0)
        self.assertGreater(float(np.abs(a.exposure_proposed_ev[guard == 0]).max()), 0.03)
        self.assertLess(report["applied"]["max_abs_ev"], report["proposed"]["max_abs_ev"])


if __name__ == "__main__":
    unittest.main()
