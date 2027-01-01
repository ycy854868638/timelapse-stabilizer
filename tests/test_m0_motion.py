"""Independent regression tests for review items G01/G02/G03 and M01/M02/M03/M05."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import recognition as rc
from scripts import scene_grade as sg
from scripts import timelapse as tl


def texture(width=640, height=360, seed=7, marker=True):
    rng = np.random.default_rng(seed)
    small = rng.integers(40, 170, (45, 80, 3), dtype=np.uint8)
    img = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    img = cv2.GaussianBlur(img, (9, 9), 2.0)
    for _ in range(12):
        x0 = int(rng.integers(0, max(1, width - 80)))
        y0 = int(rng.integers(0, max(1, height - 60)))
        color = tuple(int(v) for v in rng.integers(30, 201, 3))
        cv2.rectangle(img, (x0, y0), (x0 + 60, y0 + 40), color, -1)
    if marker:
        cv2.circle(img, (width - 140, height - 110), 6, (255, 255, 255), -1)
    return img


def write_sequence(folder, base, count, shift_at=None, dx=0):
    h, w = base.shape[:2]
    files = []
    for i in range(count):
        img = base.copy()
        if shift_at == i:
            matrix = np.float32([[1, 0, dx], [0, 1, 0]])
            img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)
        path = folder / f"frame_{i:04d}.png"
        cv2.imwrite(str(path), img)
        files.append(path)
    return files


def marker_centroid(gray):
    mask = (gray > 245).astype(np.uint8)
    count, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        raise AssertionError("保留角标丢失")
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return centroids[index]


class StaticGuard(unittest.TestCase):
    def test_dim_city_uses_buildings_not_isolated_bright_pixels(self):
        # A bright sky outside the tracking region must not set its contrast.
        base = np.clip(texture(marker=False) * .28 + 5, 12, 56).astype(np.uint8)
        base[:116] = 135
        roi = [.07, .38, .93, .9]
        before = base.copy()
        with tempfile.TemporaryDirectory() as tmp:
            files = write_sequence(Path(tmp), base, 4, shift_at=1, dx=5)
            shifts, _, _, _ = tl.measure(files, roi, collect_samples=False)
            self.assertAlmostEqual(shifts[1][0], 5, delta=.25)
            self.assertAlmostEqual(shifts[1][1], 0, delta=.25)
            self.assertAlmostEqual(shifts[2][0], 0, delta=.1)
            np.testing.assert_array_equal(cv2.imread(str(files[0])), before)

    def test_blank_dark_ground_still_refuses_tracking(self):
        base = np.full((360, 640, 3), 22, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            files = write_sequence(Path(tmp), base, 3)
            with self.assertRaisesRegex(SystemExit, "特征点不足"):
                tl.measure(files, [.1, .2, .9, .9], collect_samples=False)


    def test_real_six_pixel_jolt_preserved_and_marker_residual(self):
        roi = [0.1, 0.1, 0.9, 0.9]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = texture()
            files = write_sequence(root, base, 81, shift_at=31, dx=6)
            info = rc.inspect_motion(files, roi)
            self.assertEqual(info["mode"], "static")
            self.assertNotIn(31, info["sample_indices"])

            shifts, width, height, _ = tl.measure(files, roi, collect_samples=False)
            before = shifts.copy()
            plan = dict(info)
            self.assertFalse(tl.guard_static(
                shifts, width, height, plan, files=files, roi=roi))
            guard = plan["static_guard"]
            self.assertFalse(guard["locked"])
            self.assertNotIn(31, guard["rejected"])
            self.assertEqual(guard["rejected"], [])
            self.assertTrue(guard["accepted"][31])
            self.assertEqual(guard["reason"][31], "real_motion_confirmed")
            self.assertAlmostEqual(shifts[31, 0], 6.0, delta=0.15)
            np.testing.assert_allclose(shifts[:, :4], before[:, :4], atol=1e-9)

            # 用保留下来的亮角标实测增稳后残差，而不是仅检查参数数组。
            source = cv2.imread(str(files[31]), cv2.IMREAD_GRAYSCALE)
            reference = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE)
            inverse = np.linalg.inv(tl._A_of(shifts[31, :4], width, height))
            aligned = cv2.warpAffine(source, inverse[:2], (width, height),
                                     flags=cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REFLECT)
            residual = np.linalg.norm(
                marker_centroid(aligned) - marker_centroid(reference))
            self.assertLess(residual, 0.5)

            self.assertEqual(guard["columns"], ["measured", "accepted", "reason"])
            self.assertEqual(len(guard["measured"]), 81)
            self.assertAlmostEqual(guard["measured"][31][0], 6.0, delta=0.15)

    def test_one_mismatched_frame_replaced_locally_not_whole_sequence(self):
        roi = [0.1, 0.1, 0.9, 0.9]
        with tempfile.TemporaryDirectory() as tmp:
            files = write_sequence(Path(tmp), texture(), 21)
            n = len(files)
            shifts = np.tile([0., 0., 0., 1., 80., 0.9], (n, 1))
            shifts[10, 0] = 20.0
            shifts[10, 4] = 90.0
            plan = dict(span_px=0.0, jitter_px=0.0, inlier_ratio=0.9,
                        sample_indices=list(range(0, n, 2)))
            self.assertTrue(tl.guard_static(
                shifts, 640, 360, plan, files=files, roi=roi))
            guard = plan["static_guard"]
            self.assertFalse(guard["locked"])
            self.assertEqual(guard["flagged"], [10])
            self.assertEqual(guard["replaced"], [10])
            self.assertEqual(guard["rejected"], [10])
            self.assertFalse(guard["accepted"][10])
            self.assertTrue(all(guard["accepted"][i] for i in range(n) if i != 10))
            self.assertAlmostEqual(shifts[10, 0], 0.0, delta=0.2)
            for i in range(n):
                if i != 10:
                    self.assertAlmostEqual(shifts[i, 0], 0.0, delta=1e-9)
                    self.assertAlmostEqual(shifts[i, 3], 1.0, delta=1e-9)
            self.assertTrue(plan["local_invalidations"])
            self.assertEqual(plan["local_invalidations"][0]["start"], 9)

    def test_equivalent_shift_decision_across_widths(self):
        for equivalent_px, flagged in ((2.0, False), (18.0, True)):
            decisions = []
            for width in (640, 1920, 6000):
                n = 21
                shift = equivalent_px * width / 1920.0
                shifts = np.tile([0., 0., 0., 1., 80., 0.9], (n, 1))
                shifts[10, 0] = shift
                plan = dict(span_px=0.0, jitter_px=0.0, inlier_ratio=0.9,
                            sample_indices=list(range(0, n, 2)))
                tl.guard_static(shifts, width, round(width * 9 / 16), plan)
                guard = plan["static_guard"]
                self.assertFalse(guard["locked"])
                self.assertEqual(guard["flagged"], [10] if flagged else [])
                self.assertTrue(guard["accepted"][10])
                self.assertAlmostEqual(shifts[10, 0], shift, places=6)
                decisions.append((tuple(guard["flagged"]), tuple(guard["rejected"]),
                                  guard["reason"][10], guard["accepted"][10]))
            self.assertEqual(len(set(decisions)), 1)
            if flagged:
                self.assertEqual(decisions[0][2], "strong_support_preserved")

    def test_small_alternating_texture_reviewed_before_blocking(self):
        roi = [0.05, 0.05, 0.95, 0.95]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = texture(160, 90, seed=17)
            files = []
            for i in range(21):
                img = base.copy()
                if i % 2:
                    matrix = np.float32([[1, 0, 1], [0, 1, 0]])
                    img = cv2.warpAffine(img, matrix, (160, 90),
                                         borderMode=cv2.BORDER_REFLECT)
                path = root / f"frame_{i:04d}.png"
                cv2.imwrite(str(path), img)
                files.append(path)
            shifts, width, height, _ = tl.measure(
                files, roi, collect_samples=False)
            before = shifts.copy()
            plan = dict(span_px=0.8, jitter_px=0.4, inlier_ratio=0.9,
                        roi=roi, sample_indices=list(range(0, len(files), 2)))
            decisions = []
            def accept(*args, **kwargs):
                decisions.append(args[1])
                return "accept", "real_motion_confirmed", {}
            with patch.object(tl, "_verify_static_outlier", side_effect=accept):
                self.assertFalse(tl.guard_static(
                    shifts, width, height, plan, files=files, roi=roi))
            self.assertTrue(decisions)
            guard = plan["static_guard"]
            self.assertFalse(guard["locked"])
            self.assertEqual(guard["rejected"], [])
            np.testing.assert_allclose(shifts, before, atol=1e-9)

            weak = np.tile([0., 0., 0., 1., 80., 0.9], (len(files), 1))
            weak[1::2, 0] = 1.0
            plan2 = dict(span_px=0.8, jitter_px=0.4, inlier_ratio=0.9,
                         roi=roi, sample_indices=list(range(0, len(files), 2)))
            checked = []
            def uncertain(*args, **kwargs):
                checked.append(args[1])
                return "uncertain", "insufficient_evidence", {}
            with patch.object(tl, "_verify_static_outlier", side_effect=uncertain):
                with self.assertRaisesRegex(ValueError, "固定机位跟踪不可靠"):
                    tl.guard_static(weak, width, height, plan2,
                                    files=files, roi=roi)
            self.assertTrue(checked)


class TrajectoryAngles(unittest.TestCase):
    def test_unwrap_before_smoothing_and_corner_consistency(self):
        w, h = 640, 360
        cases = [
            (np.linspace(160, 200, 41), 180.0, 0.5),
            (np.linspace(200, 160, 41), 180.0, 0.5),
            (np.linspace(-200, -160, 41), -180.0, 0.5),
            (np.r_[np.linspace(170, 180, 21), np.linspace(180, 170, 21)[1:]], 180.0, 2.0),
            (np.linspace(0, 540, 81), 270.0, 0.5),
        ]
        corners = np.array([[0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1],
                            [w - 1, h - 1, 1]], np.float64).T
        for angles, expected_mid, delta in cases:
            wrapped = (angles + 180) % 360 - 180
            shifts = np.column_stack([np.zeros(len(angles)), np.zeros(len(angles)),
                                      wrapped, np.ones(len(angles))])
            expanded = tl.normalize_trajectory(shifts)
            np.testing.assert_allclose(np.diff(expanded[:, 2]),
                                       np.diff(angles), atol=1e-7)
            smoothed = tl.smooth_path(shifts, 4)
            turn_error = ((smoothed[len(angles) // 2, 2] - expected_mid + 180.0)
                          % 360.0) - 180.0
            self.assertAlmostEqual(turn_error, 0.0, delta=delta)
            self.assertLess(np.abs(np.diff(smoothed[:, 2])).max(), 30.0)
            explicit = shifts.copy()
            explicit[:, 2] = angles
            reference = tl.smooth_path(explicit, 4)
            for i in (0, len(angles) // 4, len(angles) // 2,
                      3 * len(angles) // 4, len(angles) - 1):
                A = tl._A_of(smoothed[i, :4], w, h)
                B = tl._A_of(reference[i, :4], w, h)
                np.testing.assert_allclose(A @ corners, B @ corners, atol=1e-6)

    def test_integrate_and_stabilized_path_do_not_wrap(self):
        steps = [(0.0, 0.0, 30.0, 1.0)] * 9
        out = tl._integrate(steps, 1.0, 960, 540)
        self.assertTrue(np.all(np.diff(out[:, 2]) > 0))
        self.assertAlmostEqual(out[-1, 2], 270.0, places=5)

        angles = np.linspace(160, 200, 41)
        shifts = np.column_stack([np.zeros(41), np.zeros(41),
                                  (angles + 180) % 360 - 180, np.ones(41)])
        a = SimpleNamespace(smooth=4, median=0, smooth_rs=0,
                            no_scale_monotone=True, pan_ease=False)
        path = tl.stabilized_path(shifts, a)
        self.assertAlmostEqual(path[20, 2], 180.0, delta=0.5)


class CropAndFps(unittest.TestCase):
    def test_crop_aspect_exact_and_upscale_requires_explicit_flag(self):
        for out_w, out_h in ((1920, 1080), (1600, 1200), (1080, 1920), (641, 361)):
            cw, ch = tl._crop_for_avail(900, 700, out_w, out_h)
            self.assertEqual(cw * out_h, ch * out_w)
            self.assertLessEqual(cw, 900)
            self.assertLessEqual(ch, 700)
        self.assertEqual(tl._crop_for_avail(624, 344, 800, 600), (456, 342))

        with self.assertRaises(SystemExit):
            tl.fit_crop(640, 360, [np.eye(3)], 800, 600, margin=8)
        cw, ch, x0, y0 = tl.fit_crop(640, 360, [np.eye(3)], 800, 600,
                                     margin=8, allow_upscale=True)
        self.assertEqual(cw * 600, ch * 800)
        self.assertLess(cw, 800)
        self.assertGreaterEqual(x0, 0)
        self.assertGreaterEqual(y0, 0)

        cw, ch, _, _ = tl.fit_crop(3840, 2160, [np.eye(3)], 1920, 1080, margin=32)
        self.assertEqual(cw * 1080, ch * 1920)
        self.assertGreaterEqual(cw, 1920)

    def test_extra_zoom_keeps_aspect_and_bounds(self):
        cases = [
            (456, 342, 92, 9, 640, 360, 1.15, 800, 600),
            (3776, 2124, 32, 18, 3840, 2160, 1.2, 1920, 1080),
            (1080, 1920, 100, 60, 1280, 2040, 1.1, 540, 960),
        ]
        for cw, ch, x0, y0, ow, oh, extra, out_w, out_h in cases:
            nw, nh, nx, ny = tl._zoom_box(cw, ch, x0, y0, ow, oh, extra,
                                          (0.5, 0.5), out_w, out_h)
            self.assertEqual(nw * out_h, nh * out_w)
            self.assertLess(nw, cw)
            self.assertGreaterEqual(nx, 0)
            self.assertGreaterEqual(ny, 0)
            self.assertLessEqual(nx + nw, ow)
            self.assertLessEqual(ny + nh, oh)
            self.assertGreaterEqual(nw, 2)
            self.assertGreaterEqual(nh, 2)

    def test_rational_fps_names_and_validation(self):
        cases = [
            ("30", 30, 1, "30/1", "30p"),
            ("23.976", 24000, 1001, "24000/1001", "23.976p"),
            ("24000/1001", 24000, 1001, "24000/1001", "23.976p"),
            ("29.97", 30000, 1001, "30000/1001", "29.97p"),
            ("30000/1001", 30000, 1001, "30000/1001", "29.97p"),
            ("59.94", 60000, 1001, "60000/1001", "59.94p"),
            ("25/2", 25, 2, "25/2", "12.5p"),
        ]
        for value, num, den, ratio, label in cases:
            info = tl.fps_info(value)
            self.assertEqual((info["num"], info["den"], info["ratio"], info["label"]),
                             (num, den, ratio, label))
            self.assertAlmostEqual(info["value"], num / den, places=9)
        for bad in ("0", "-1", "abc", "24000/0"):
            with self.assertRaises(ValueError):
                tl.fps_info(bad)

    def test_ffmpeg_uses_decimal_integer_rate_and_rational_otherwise(self):
        self.assertEqual(tl._ffmpeg_rate(tl.fps_info("25")), "25.0")
        self.assertEqual(tl._ffmpeg_rate(tl.fps_info("30")), "30.0")
        self.assertEqual(tl._ffmpeg_rate(tl.fps_info("24000/1001")),
                         "24000/1001")
        self.assertEqual(tl._ffmpeg_rate(tl.fps_info("25/2")), "25/2")

    def test_no_master_proxy_scaling_allowed_master_still_rejects(self):
        proxy = SimpleNamespace(no_master=True, allow_upscale=False)
        info = tl._native_crop_check(proxy, 640, 360, 1920, 1080)
        self.assertTrue(info["upscaled"])
        self.assertTrue(info["comparison_proxy"])
        self.assertTrue(info["allow_upscale"])

        master = SimpleNamespace(no_master=False, allow_upscale=False)
        with self.assertRaisesRegex(ValueError, "隐式放大"):
            tl._native_crop_check(master, 640, 360, 1920, 1080)
        explicit = SimpleNamespace(no_master=False, allow_upscale=True)
        self.assertTrue(
            tl._native_crop_check(explicit, 640, 360, 1920, 1080)["upscaled"])

        shifts = np.tile([0., 0., 0., 1.], (3, 1))
        profile = SimpleNamespace(smooth=10, median=0, smooth_rs=0,
                                  no_scale_monotone=True, pan_ease=False,
                                  allow_upscale=False, no_master=True,
                                  auto_smooth=False)
        corr, crop = tl.trajectory(shifts, 640, 360, profile, 1920, 1080)
        self.assertLess(crop[0], 1920)
        self.assertEqual(len(corr), 3)
        profile.no_master = False
        with self.assertRaises(SystemExit):
            tl.trajectory(shifts, 640, 360, profile, 1920, 1080)


class RecognitionAndRows(unittest.TestCase):
    def test_short_and_featureless_sequences_stay_uncertain(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blank = np.zeros((360, 640, 3), np.uint8)
            files = write_sequence(root, blank, 10)
            short = rc.inspect_motion(files[:6], [0.1, 0.1, 0.9, 0.9], exclude=[[0, 0, .1, .1]])
            self.assertEqual(short["mode"], "uncertain")
            self.assertIn("少于 8 帧", short["kind"])
            self.assertEqual(short["exclude"], [[0, 0, .1, .1]])
            self.assertEqual(short["failed_frames"], [])

            info = rc.inspect_motion(files, [0.1, 0.1, 0.9, 0.9])
            self.assertEqual(info["mode"], "uncertain")
            self.assertEqual(info["tracked"], 0)
            self.assertEqual(len(info["failed_frames"]), 9)
            self.assertEqual(np.asarray(info["point_coverage"]).shape, (4, 4))
            self.assertTrue(all(p["reason"] == "insufficient_features"
                                for p in info["failed_frames"]))

    def test_roi_exclude_mask_applied(self):
        mask = tl._roi_mask((100, 200), [0.1, 0.1, 0.9, 0.9], [[0.2, 0.2, 0.4, 0.4]])
        self.assertEqual(mask[30, 60], 0)
        self.assertEqual(mask[50, 140], 255)
        self.assertEqual(mask[5, 5], 0)

        base = cv2.cvtColor(texture(640, 360, seed=13, marker=False), cv2.COLOR_BGR2GRAY)
        left = np.roll(base, 10, axis=1)
        right = np.roll(base, 2, axis=1)
        moved = np.concatenate([left[:, :320], right[:, 320:]], axis=1)
        diag = {}
        pair = rc._pair(base, moved, [0.05, 0.05, 0.95, 0.95],
                        diagnostics=diag, exclude=[[0.0, 0.0, 0.52, 1.0]])
        self.assertIsNotNone(pair)
        self.assertEqual(diag["status"], "ok")
        self.assertEqual(diag["exclude"], [[0.0, 0.0, 0.52, 1.0]])
        self.assertEqual(np.asarray(diag["coverage"]).shape, (4, 4))
        self.assertAlmostEqual(pair[0][0, 2], 2.0, delta=0.8)

        empty = {}
        self.assertIsNone(rc._pair(base, moved, [0.1, 0.1, 0.9, 0.9],
                                   diagnostics=empty, exclude=[[0.0, 0.0, 1.0, 1.0]]))
        self.assertEqual(empty["reason"], "insufficient_features")

    def test_long_gap_not_interpolated(self):
        long_gap = np.array([0.0] + [np.nan] * 7 + [8.0])
        filled = tl._fill_nan(long_gap, max_gap=5)
        self.assertTrue(np.isnan(filled[1:8]).all())
        self.assertEqual(tl._missing_intervals(filled, 5), [(1, 7)])
        short = tl._fill_nan([0.0, np.nan, np.nan, 3.0], max_gap=5)
        np.testing.assert_allclose(short, [0.0, 1.0, 2.0, 3.0])

    def test_ease_pan_preserves_turnback_by_default(self):
        n = 40
        path = np.zeros((n, 4))
        path[:, 0] = np.r_[np.linspace(0, 100, n // 2),
                           np.linspace(100, 0, n // 2)]
        path[:, 3] = 1.0
        out, dev = tl.ease_pan(path)
        np.testing.assert_array_equal(out, path)
        self.assertEqual(dev, 0.0)
        eased, dev = tl.ease_pan(path, allow_turnback=True)
        self.assertGreater(dev, 0.0)
        self.assertFalse(np.allclose(eased, path))
        np.testing.assert_allclose(eased[[0, -1], :2], path[[0, -1], :2])

        forward = np.zeros((30, 4))
        forward[:, 0] = np.linspace(0, 90, 30) ** 1.5 / 90 ** 0.5
        forward[:, 3] = 1.0
        out, _ = tl.ease_pan(forward)
        self.assertFalse(np.allclose(out[:, 0], forward[:, 0]))

    def test_exclude_applies_to_fixed_tracking_and_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = write_sequence(Path(tmp), texture(), 2)
            seen = {}
            real = tl.cv2.goodFeaturesToTrack
            def spy(image, maxCorners, quality, minDistance, mask=None, **kw):
                seen["mask"] = None if mask is None else mask.copy()
                return real(image, maxCorners, quality, minDistance,
                            mask=mask, **kw)
            roi = [0.05, 0.05, 0.95, 0.95]
            exclude = [[0.0, 0.0, 0.3, 1.0]]
            with patch.object(tl.cv2, "goodFeaturesToTrack", side_effect=spy):
                tl.measure(files, roi, collect_samples=False, exclude=exclude)
            mask = seen["mask"]
            h, w = mask.shape
            self.assertEqual(mask[h // 2, int(0.1 * w)], 0)
            self.assertEqual(mask[h // 2, int(0.6 * w)], 255)

        gray = texture(640, 360, seed=3, marker=False)[:, :, 0]
        masked = tl._mask_for_rows(gray, [[0.0, 0.0, 0.35, 1.0]])
        self.assertEqual(masked.shape, gray.shape)
        left = slice(0, int(0.35 * gray.shape[1]))
        self.assertLess(
            np.abs(np.diff(masked[:, left].astype(float), axis=1)).mean(),
            np.abs(np.diff(gray[:, left].astype(float), axis=1)).mean())
        np.testing.assert_allclose(masked[:, -80:], gray[:, -80:], atol=1)

        captured = {}
        paths = [Path("a"), Path("b")]
        def fake_measure(files, roi, collect_samples, rows=None,
                         monitor=None, exclude=None):
            captured["measure"] = exclude
            return (np.tile([0., 0., 0., 1., 80., .9], (len(paths), 1)),
                    640, 360, [])
        def fake_guard(shifts, w, h, plan, files=None, roi=None, exclude=None):
            captured["guard"] = exclude
            plan["static_guard"] = dict(locked=False, rejected=[],
                                        raw_peak_px=0.0)
            return False
        a = SimpleNamespace(row_stabilize=False, tracking_files=paths,
                            roi=[0.05, 0.05, 0.95, 0.95],
                            exclude=[[0., 0., .2, .2]], plan={},
                            no_lock=True, city_monitor=None)
        with patch.object(tl, "measure", side_effect=fake_measure), \
             patch.object(tl, "guard_static", side_effect=fake_guard):
            tl.static_track(paths, a, False)
        self.assertEqual(captured["measure"], a.exclude)
        self.assertEqual(captured["guard"], a.exclude)

    def test_ground_frame_receives_roi(self):
        class FakeGroundFrame:
            def __init__(self, source, reader, roi=None):
                self.source, self.reader, self.roi = source, reader, roi
            def set_roi(self, roi):
                self.roi = roi
        a = SimpleNamespace(roi=[0.1, 0.2, 0.8, 0.9],
                            no_lock=False, row_stabilize=True)
        with patch.object(tl.scene_grade, "analyze",
                          return_value={"selected": "stars"}), \
             patch.object(tl.scene_grade, "GroundFrame", FakeGroundFrame):
            scene = tl.tracking_inputs([11, 22], a)
        self.assertEqual(scene["tracking"], "ground_contours")
        self.assertEqual([f.roi for f in a.tracking_files], [a.roi, a.roi])
        self.assertTrue(a.no_lock)
        self.assertFalse(a.row_stabilize)


class LockDefaults(unittest.TestCase):
    def plan(self, mode="static"):
        return dict(mode=mode, selected_mode=mode, kind="近似固定", frames=8,
                    roi=[0.05, 0.4, 0.95, 0.78], tracking_scope={},
                    span_px=0.02, jitter_px=0.01, inlier_ratio=0.9)

    def run_prepare(self, **kwargs):
        values = dict(mode="static", smooth=None, reg="lk", roi=None, exclude=None,
                      lock_mountain=False, band=None, no_lock=False, verify=None,
                      no_compare=False, win=21, input_info={})
        values.update(kwargs)
        a = SimpleNamespace(**values)
        info = self.plan(values["mode"])
        with patch.object(sg, "analyze", return_value={"selected": "nature"}), \
             patch.object(tl, "inspect_plan", return_value=info):
            tl.prepare([1, 2, 3], a)
        return a

    def test_manual_static_defaults_lock_off(self):
        a = self.run_prepare(mode="static")
        self.assertTrue(a.no_lock)
        self.assertFalse(a.plan["lock"]["enabled"])
        self.assertEqual(a.plan["lock"]["reason"], "default_off")

    def test_explicit_mask_confirmation_enables_lock(self):
        for kwargs in (dict(lock_mountain=True), dict(band=[0.4, 0.5])):
            a = self.run_prepare(mode="static", **kwargs)
            self.assertFalse(a.no_lock)
            self.assertTrue(a.plan["lock"]["enabled"])
            self.assertEqual(a.plan["lock"]["reason"], "explicit_mask_confirmation")

    def test_moving_mode_disables_lock(self):
        a = self.run_prepare(mode="moving", reg="grid", lock_mountain=True)
        self.assertTrue(a.no_lock)
        self.assertFalse(a.plan["lock"]["enabled"])
        self.assertEqual(a.plan["lock"]["reason"], "moving_mode_no_static_skyline")

    def test_render_rejects_even_window_and_over_budget_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            def args(win):
                return SimpleNamespace(
                    source=source, out=root / f"out-{win}", width=640, height=360,
                    mode="static", no_master=False, panel_mode="source", grade=None,
                    no_lock=True, fps=30, win=win, cmd="run", plan={})
            with patch.object(tl, "open_sequence", return_value=[]), \
                 patch.object(tl, "prepare"):
                with self.assertRaisesRegex(ValueError, "正奇数"):
                    tl._render_run(args(4), None, None)
                budget = args(2000001)
                budget.no_lock = False
                budget.width, budget.height = 3840, 2160
                with self.assertRaisesRegex(ValueError, "4 GiB"):
                    tl._render_run(budget, None, None)

    def test_moving_endpoint_blocks_without_no_lock_before_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = SimpleNamespace(
                source=root / "input", out=root / "result", grade=None,
                width=3840, height=2160, no_master=False, cmd="run",
                plan=dict(frames=3), mode="moving", roi=[0, 0, 1, 1],
                tracking_files=[1, 2, 3])
            bad = np.array([[0., 0., 0., 1.], [250., 0., 0., 1.],
                            [50., 0., 0., 1.]])
            with patch.object(tl, "open_sequence", return_value=a.tracking_files), \
                 patch.object(tl, "prepare"), \
                 patch.object(tl.subprocess, "Popen") as encoder, \
                 patch.object(tl, "_register",
                              return_value=("grid", bad, 5000, 3000)), \
                 patch.object(tl, "inspect_track",
                              return_value=dict(dx=555., dy=0., trusted=True, cc=None)):
                a.fps = 30
                with self.assertRaisesRegex(ValueError, "25%"):
                    tl.cmd_run(a)
                encoder.assert_not_called()
                self.assertFalse(list(a.out.glob("*.mp4")))
                self.assertTrue((a.out / "analysis.json").is_file())


if __name__ == "__main__":
    unittest.main()
