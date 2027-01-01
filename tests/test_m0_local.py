"""Independent regressions for M04 row blending, S01 ground frames and H01 deblow."""
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import deblow, scene_grade, static_rows


def _options(box=None):
    return SimpleNamespace(target_l=150, strength="auto", ground=.15, chroma=.8,
                           texture=.08, reference=None, deblow_region=box)


# ---------------------------------------------------------------------------
# M04: held-out residual, partitions, blending and edge protection
# ---------------------------------------------------------------------------
def _ground_texture(seed=1, h=270, w=480):
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, (h//16, w//16), dtype=np.uint8)
    base = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_NEAREST)
    return cv2.GaussianBlur(base, (5, 5), 1.2)


def _shift_rows(image, field):
    rows = []
    grid = np.arange(image.shape[1])
    for y in range(image.shape[0]):
        rows.append(np.interp(grid + float(field[y]), grid, image[y]).astype(np.uint8))
    return np.stack(rows)


def _row_sequence(seed=1, count=48, wl=80, period=8, amp=.4):
    base = _ground_texture(seed)
    h, w = base.shape
    ys = np.arange(h)
    return [_shift_rows(base, amp*np.sin(2*np.pi*ys/wl)*
                        np.sin(2*np.pi*t/period)) for t in range(count)]


class StaticRowsBlend(unittest.TestCase):
    def test_post_blend_partitions_and_p95_improve(self):
        count = 48
        stabilizer = static_rows.RowStabilizer(count)
        for frame in _row_sequence():
            stabilizer.add(frame)
        self.assertTrue(stabilizer.active)
        self.assertTrue(stabilizer.blend_check["accepted"])
        self.assertLess(stabilizer.blend_check["p95_after"], stabilizer.blend_check["p95_before"])
        accepted = [c for c in stabilizer.checks if c["accepted"]]
        self.assertGreaterEqual(len(accepted), 2)
        for check in accepted:
            self.assertTrue(check["blend_accepted"])
            self.assertTrue(check["pre_accepted"])
            self.assertGreater(check["blend_gain"], 0)
            self.assertLess(check["p95_after_px"], check["p95_before_px"])
            self.assertLess(check["blend_after_px"], check["before_px"])
            self.assertTrue(check["regions"])
            for region in check["regions"].values():
                self.assertLessEqual(region["after_p95_px"],
                                     max(.95*region["before_p95_px"], .035))
        edge = np.stack([stabilizer.path[:, :, 0] - stabilizer.path[:, :, 1],
                         stabilizer.path[:, :, 0] + stabilizer.path[:, :, 1]])
        self.assertTrue(np.isfinite(edge).all())
        self.assertLessEqual(np.abs(edge).max(), 5.2)
        self.assertLessEqual(np.abs(np.diff(edge, axis=2)).max(), .06)

    def test_no_deformation_and_global_translation_are_controls(self):
        count = 48
        base = _ground_texture(1)
        static = static_rows.RowStabilizer(count)
        for _ in range(count):
            static.add(base)
        self.assertFalse(static.active)
        np.testing.assert_array_equal(static.path, np.zeros_like(static.path))
        self.assertFalse(static.blend_check["accepted"])
        self.assertTrue(all(c["reason"] == "flat" for c in static.checks))

        moving = static_rows.RowStabilizer(count)
        h, w = base.shape
        for t in range(count):
            matrix = np.float32([[1, 0, 3*np.sin(2*np.pi*t/8)], [0, 1, 0]])
            moving.add(cv2.warpAffine(base, matrix, (w, h),
                                      borderMode=cv2.BORDER_REPLICATE))
        self.assertFalse(moving.active)
        np.testing.assert_array_equal(moving.path, np.zeros_like(moving.path))

    def test_edge_bending_guard(self):
        h, w = 120, 160
        good = np.zeros((8, h+1, 2, 2), np.float32)
        self.assertTrue(static_rows._edge_ok(good))
        bent = np.zeros_like(good)
        bent[:, 55:, 0, 0] = .3
        self.assertFalse(static_rows._edge_ok(bent))
        outside = np.zeros_like(good)
        outside[:, :, 0, 1] = 6.
        self.assertFalse(static_rows._edge_ok(outside))

    def test_blend_failure_attenuates_to_zero(self):
        h, w = 120, 160
        xs = np.array([20, 60, 90, 130, 150], dtype=np.float64)
        ys = np.array([30, 45, 75, 95, 110], dtype=np.float64)
        points = np.array([(x, y) for y in ys for x in xs], dtype=np.float32)
        rng = np.random.default_rng(7)
        regions = {str(k): dict(count=5, median=.5, p95=.8) for k in range(6)}
        fake_metrics = dict(median=.6, p95=.8, worst_time=.7, regions=regions)
        fake_base = dict(median=.55, p95=.75, worst_time=.65, regions=regions)
        original = static_rows._fit_window

        def accepted_but_wrong(seq, mid):
            n = len(seq)
            actual = rng.normal(0, .45, (n-1, len(points), 2)).astype(np.float32)
            return dict(accepted=True, field=np.zeros((n, h+1, 2, 2), np.float32),
                        before=.6, after=.5, gain=1., points=points,
                        actual=actual, baseline_delta=actual*.9,
                        eligible=np.ones(len(points), bool),
                        before_metrics=fake_metrics, baseline_metrics=fake_base,
                        after_metrics=fake_metrics)

        static_rows._fit_window = accepted_but_wrong
        try:
            stabilizer = static_rows.RowStabilizer(12)
            for _ in range(12):
                stabilizer.add(np.zeros((h, w), np.uint8))
        finally:
            static_rows._fit_window = original
        self.assertFalse(stabilizer.active)
        np.testing.assert_array_equal(stabilizer.path, np.zeros_like(stabilizer.path))
        self.assertFalse(stabilizer.blend_check["accepted"])
        self.assertGreaterEqual(stabilizer.blend_check["gain"], 0)


# ---------------------------------------------------------------------------
# H01: layered feather check, moving light and temporal stability
# ---------------------------------------------------------------------------
class DeblowRegressions(unittest.TestCase):
    def setUp(self):
        self.img = np.full((540, 960, 3), 25, np.uint8)
        self.img[300:, :] = 225
        self.box = (360, 365, 240, 90)

    def test_feather_mask_and_quantization_layers(self):
        mask = deblow._ellipse_mask((540, 960), self.box, 0, 0,
                                    .56, .62, .78, .16)
        self.assertTrue(np.issubdtype(mask.dtype, np.floating))
        self.assertGreaterEqual(float(mask.min()), 0.)
        self.assertLessEqual(float(mask.max()), 1.)
        self.assertLessEqual(np.abs(np.diff(mask, axis=1)).max(), .03)
        self.assertLessEqual(np.abs(np.diff(mask, axis=0)).max(), .03)

        a8 = _options(self.box)
        a8.ground = 0.
        out8 = deblow.Processor(a8).frame(self.img)
        row8 = out8[415, :, 1].astype(float)
        grad8 = np.abs(np.diff(row8))
        edge8 = np.r_[grad8[350:370], grad8[590:610]]
        inner8 = grad8[370:590]
        self.assertLessEqual(edge8.max(), 1.5*max(1., inner8.max()))
        self.assertLessEqual(grad8.max(), .06*row8.mean())

        # The 16-bit path keeps the same geometric ramp; one 8-bit code is 257 codes.
        img16 = np.where(self.img == 25, 25*257, 225*257).astype(np.uint16)
        a16 = _options(self.box)
        a16.ground = 0.
        out16 = deblow.Processor(a16).frame(img16)
        self.assertEqual(out16.dtype, np.uint16)
        row16 = out16[415, :, 1].astype(float)/257.
        grad16 = np.abs(np.diff(row16))
        edge16 = np.r_[grad16[350:370], grad16[590:610]]
        self.assertLessEqual(edge16.max(), 1.5*max(1., grad16[370:590].max()))
        self.assertLessEqual(np.abs(out16.astype(float)-out8.astype(float)*257).max(), 257)

    def test_moving_light_tracks_without_scale_jumps(self):
        rng = np.random.default_rng(2)
        base = np.clip(np.full((540, 960, 3), 40, np.int16) +
                       rng.normal(0, 4, (540, 960, 3)), 0, 255).astype(np.uint8)
        base = cv2.GaussianBlur(base, (3, 3), .8)
        proc = deblow.Processor(_options())
        rows = []
        for t in range(12):
            img = base.copy()
            cv2.ellipse(img, (300+12*t, 430), (55, 35), 0, 0, 360,
                        (30, 175, 255), -1)
            img = cv2.GaussianBlur(img, (7, 7), 2)
            out = proc.frame(img)
            rows.append(proc.rows[-1])
            self.assertEqual(rows[-1][7], 1)
            # Background away from the moving source remains untouched.
            np.testing.assert_array_equal(out[:150, :150], img[:150, :150])
            self.assertLess(rows[-1][10], deblow.core_luma(img, tuple(rows[-1][1:5])))
        left = np.array([r[1] for r in rows], float)
        scales = np.array([r[6] for r in rows], float)
        self.assertTrue(np.all(np.diff(left) >= 0))
        self.assertGreater(left[-1]-left[0], 70)
        self.assertLessEqual(np.max(np.abs(np.diff(left))), 20)
        self.assertLessEqual(np.max(np.abs(np.diff(scales))), .0191)

    def test_temporal_scale_is_bounded(self):
        rng = np.random.default_rng(2)
        base = np.clip(np.full((540, 960, 3), 40, np.int16) +
                       rng.normal(0, 4, (540, 960, 3)), 0, 255).astype(np.uint8)
        base = cv2.GaussianBlur(base, (3, 3), .8)
        proc = deblow.Processor(_options())
        scales, cores = [], []
        for green, red in [(170, 235), (205, 255), (150, 220),
                           (220, 255), (160, 230), (210, 250)]:
            img = base.copy()
            cv2.ellipse(img, (430, 435), (58, 36), 0, 0, 360,
                        (30, green, red), -1)
            img = cv2.GaussianBlur(img, (7, 7), 2)
            proc.frame(img)
            row = proc.rows[-1]
            self.assertEqual(row[7], 1)
            self.assertLess(row[10], deblow.core_luma(img, tuple(row[1:5])))
            scales.append(row[6])
            cores.append(row[10])
        self.assertLessEqual(np.max(np.abs(np.diff(scales))), .0191)
        self.assertLess(max(cores)-min(cores), 40)
        self.assertTrue(all(.4 <= value <= 1. for value in scales))


# ---------------------------------------------------------------------------
# S01: star/ground separation, reliability and ROI reselection
# ---------------------------------------------------------------------------
def _sky_scene(ground=True, trails=False, cloud=False):
    rng = np.random.default_rng(3)
    h, w = 540, 960
    gray = np.full((h, w), 18, np.float32) + rng.normal(0, 1.2, (h, w))
    if ground:
        y0 = 330
        yy, xx = np.mgrid[0:h-y0, 0:w]
        texture = (128 + 55*np.sin(xx/14. + np.sin(yy/25.)*2) +
                   35*np.sin(yy/7. + xx/31.) + rng.normal(0, 18, (h-y0, w)))
        gray[y0:] = np.clip(texture, 20, 245)
        limit = (y0 + 25*np.sin(np.arange(w)/70.) +
                 12*np.sin(np.arange(w)/23.)).astype(int)
    else:
        limit = np.full(w, h)
    if cloud:
        yy, xx = np.mgrid[0:h, 0:w]
        cloud_field = (90*np.exp(-((yy-(150+30*np.sin(xx/90)))/35)**2) +
                       35*np.exp(-((yy-(230+20*np.sin(xx/60)))/22)**2))
        cloud_field *= yy < limit[None, :]
        gray = np.clip(gray + cloud_field, 0, 255)
    if trails:
        for _ in range(5):
            x0 = int(rng.integers(50, w-300))
            y0 = int(rng.integers(40, int(h*.42)))
            x1 = x0 + int(rng.integers(80, 160))
            y1 = y0 + int(rng.integers(-15, 15))
            if max(y0, y1) < limit.min():
                cv2.line(gray, (x0, y0), (x1, y1), 255, 2)
    for _ in range(140):
        y = int(rng.integers(5, int(h*.55)))
        x = int(rng.integers(5, w-5))
        if y < limit[x]:
            gray[y, x] = rng.uniform(180, 255)
    return cv2.cvtColor(np.clip(gray, 0, 255).astype(np.uint8),
                        cv2.COLOR_GRAY2BGR)


class GroundFrameReliability(unittest.TestCase):
    def test_stars_trails_and_clouds_do_not_contaminate_ground(self):
        image = _sky_scene(ground=True, trails=True, cloud=True)
        frame = scene_grade.GroundFrame("sky", lambda _: image)
        out = frame.proxy(640)
        self.assertEqual(out.shape, (360, 640, 3))
        self.assertTrue(frame.reliability["ground_position"]["reliable"])
        sky = frame.reliability["star_trail_continuity"]
        self.assertTrue(sky["reliable"])
        self.assertGreaterEqual(sky["stars"], 50)
        self.assertGreaterEqual(sky["streaks"], 1)
        self.assertLessEqual(sky["selected_fraction"], .05)
        self.assertGreaterEqual(sky["clean_raw_iou"], .68)
        self.assertGreater(frame.reliability["ground_position"]["texture"], 3.5)
        self.assertEqual(frame.support_mask.shape, (540, 960))
        preview = frame.preview()
        self.assertEqual(preview.shape, (540, 960, 3))
        self.assertEqual(preview.dtype, np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            saved = frame.save_support(Path(tmp)/"ground_support.png")
            self.assertTrue(saved.is_file())
            self.assertEqual(cv2.imread(str(saved)).shape, (540, 960, 3))

    def test_missing_ground_is_blocked_and_roi_reselects_it(self):
        for kwargs in (dict(ground=False), dict(ground=False, trails=True),
                       dict(ground=False, cloud=True)):
            image = _sky_scene(**kwargs)
            frame = scene_grade.GroundFrame("sky", lambda _, image=image: image)
            with self.assertRaises(ValueError) as caught:
                frame.proxy(640)
            self.assertEqual(str(caught.exception), scene_grade.GROUND_ERROR)
            self.assertFalse(frame.reliability["reliable"])
            self.assertFalse(frame.reliability["ground_position"]["reliable"])

        image = _sky_scene(ground=True, trails=True)
        selected = scene_grade.GroundFrame("sky", lambda _: image,
                                           roi=(.05, .48, .95, .95))
        selected.proxy(640)
        self.assertTrue(selected.reliability["ground_position"]["manual_roi"])
        self.assertTrue(selected.reliability["ground_position"]["reliable"])
        self.assertTrue(selected.reliability["reliable"])
        # Selecting only empty sky cannot invent a ground contour.
        empty = scene_grade.GroundFrame("sky", lambda _: image,
                                        roi=(0., 0., 1., .25))
        with self.assertRaises(ValueError) as caught:
            empty.proxy(640)
        self.assertEqual(str(caught.exception), scene_grade.GROUND_ERROR)


if __name__ == "__main__":
    unittest.main()
