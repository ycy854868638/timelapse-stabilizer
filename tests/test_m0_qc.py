"""Q01-Q03 contracts: publish gates, comparison dedupe/cleanup, ROI projection and QC."""
import errno
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import recognition as rec
from scripts import timelapse as tl


ROOT = Path(__file__).resolve().parents[1]
FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")


def small_sequence(folder, count=12, width=480, height=270):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)
    texture = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (3, 3), 0.8)
    for i in range(count):
        dx = 0.4 if i % 2 else 0.0
        matrix = np.float32([[1, 0, dx], [0, 1, 0]])
        frame = cv2.warpAffine(texture, matrix, (width, height),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        cv2.imwrite(str(folder / f"frame_{i:03d}.png"), frame)


def encode_master(path, frames, fps=25, size=(160, 90)):
    cmd = [
        FFMPEG, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{size[0]}x{size[1]}", "-r", str(fps), "-i", "-",
        "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p10le",
        "-c:v", "libx264", "-preset", "ultrafast", "-profile:v", "high10",
        "-pix_fmt", "yuv420p10le",
        "-color_primaries", "bt709", "-color_trc", "bt709",
        "-colorspace", "bt709", "-color_range", "tv",
        "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
        "-movflags", "+faststart", str(path),
    ]
    result = subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames),
                            capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr.decode("utf-8", "replace")[-500:])


class ProjectionTests(unittest.TestCase):
    def test_project_roi_maps_source_crop_and_output(self):
        mapped = rec.project_roi([0.2, 0.2, 0.6, 0.6], (640, 360),
                                 crop=(40, 20, 400, 300),
                                 transform=[[1.5, 0, 100], [0, 1.5, 50]],
                                 output_size=(200, 150))
        np.testing.assert_allclose(mapped["source"], [0.2, 0.2, 0.6, 0.6])
        np.testing.assert_allclose(mapped["raw"],
                                   [88 / 400, 52 / 300, 344 / 400, 196 / 300])
        np.testing.assert_allclose(
            mapped["output"],
            [(128 - 100) / 1.5 / 200, (72 - 50) / 1.5 / 150,
             (384 - 100) / 1.5 / 200, (216 - 50) / 1.5 / 150])
        self.assertNotAlmostEqual(mapped["raw"][0], mapped["output"][0])

    def test_project_roi_clamps_to_crop(self):
        mapped = rec.project_roi([0.0, 0.0, 1.0, 1.0], (640, 360),
                                 crop=(80, 40, 320, 180))
        np.testing.assert_allclose(mapped["raw"], [0.0, 0.0, 1.0, 1.0])
        np.testing.assert_allclose(mapped["output"], [0.0, 0.0, 1.0, 1.0])


class DeliveryStatusTests(unittest.TestCase):
    def test_uncertain_tracking_is_not_green(self):
        plan = dict(
            published=True,
            comparison=dict(
                status="跟踪不足，需人工复核", coverage=0.5,
                raw=dict(jitter_px=0.5, flicker_ev=0.04),
                processed=dict(jitter_px=0.1, flicker_ev=0.01),
                warnings=["检查跟踪区域和运动类型"]),
        )
        text = "\n".join(tl.delivery.summary(plan))
        self.assertNotIn("增稳抖动", plan["delivery_summary"]["已生效"])
        self.assertNotIn("亮度波动", plan["delivery_summary"]["已生效"])
        self.assertIn("跟踪不足", text)

    def test_worse_status_is_not_green(self):
        plan = dict(
            published=True,
            comparison=dict(
                status="变差",
                raw=dict(jitter_px=0.5, flicker_ev=0.02),
                processed=dict(jitter_px=0.1, flicker_ev=0.05)),
        )
        text = "\n".join(tl.delivery.summary(plan))
        self.assertFalse(plan["delivery_summary"]["已生效"])
        self.assertIn("变差", text)


class EncodingLifecycleTests(unittest.TestCase):
    def test_staging_rollback_and_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "master.mp4"
            staging = tl._EncodingFiles()
            temp = staging.stage(target)
            self.assertEqual(temp.parent, root)
            self.assertTrue(temp.name.startswith(".encoding-"))
            with self.assertRaisesRegex(ValueError, "重复"):
                staging.stage(target)
            temp.write_bytes(b"partial")
            staging.publish(target)
            self.assertTrue(target.is_file())
            self.assertFalse(temp.exists())
            staging.cleanup()
            self.assertFalse(target.exists())  # not committed -> no formal name
            self.assertEqual(list(root.iterdir()), [])

            staging = tl._EncodingFiles()
            temp = staging.stage(target)
            temp.write_bytes(b"complete")
            staging.publish(target)
            staging.commit()
            staging.cleanup()
            self.assertEqual(target.read_bytes(), b"complete")
            self.assertEqual(list(root.iterdir()), [target])

    def test_cleanup_kills_child_and_removes_fragment(self):
        if not shutil.which("sleep"):
            self.skipTest("需要 sleep 命令")
        proc = subprocess.Popen(
            [sys.executable, "-c",
             "import sys,time;sys.stderr.write('x'*20000);sys.stderr.flush();time.sleep(30)"],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(lambda: proc.stdin.close() if proc.stdin else None)
        enc = tl._Encoder(proc, None)
        deadline = time.monotonic() + 5
        while enc._size < 100 and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertGreaterEqual(enc._size, 100)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "a.mp4"
            temp = root / ".encoding-test.mp4"
            temp.write_bytes(b"fragment")
            staging = tl._EncodingFiles()
            staging.files[target] = temp
            staging.active.append(enc)
            staging.cleanup()
            self.assertFalse(temp.exists())
            self.assertIsNotNone(enc.poll())
            self.assertEqual(staging.active, [])
        self.assertIn("x" * 100, enc.stderr_text)

    def test_missing_ffprobe_fails_color_verification(self):
        info = rec.verify_video("does-not-exist.mp4")
        self.assertFalse(info["ok"])
        self.assertIn("文件不存在或为空", info["errors"])


class MasterQualityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FFMPEG or not FFPROBE:
            raise unittest.SkipTest("需要 ffmpeg 和 ffprobe")
        cv2.setNumThreads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.count = 24
        cls.fps = 25
        cls.size = (640, 360)
        cls.crop = (40, 20, 400, 225)
        cls.out_size = (160, 90)
        rng = np.random.default_rng(23)
        base = rng.integers(0, 256, (cls.size[1], cls.size[0], 3), dtype=np.uint8)
        cls.base = cv2.GaussianBlur(base, (5, 5), 1.2)
        cls.transform = [[2.0, 0, 60], [0, 2.0, 30]]
        cls.roi = [0.2, 0.2, 0.5, 0.5]
        M = np.asarray(cls.transform, dtype=np.float64)
        aligned = cv2.warpAffine(cls.base, M, cls.out_size,
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REFLECT_101)
        cls.master = cls.root / "master-160x90-25p.mp4"
        encode_master(cls.master, [aligned] * cls.count, fps=cls.fps, size=cls.out_size)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def source(self, i):
        # Alternating 2 px source jitter: high-frequency motion in the raw panel.
        return np.roll(self.base, 2 if i % 2 else 0, axis=1)

    def test_quality_measured_from_decoded_master_with_projected_roi(self):
        result = rec.check_master_quality(
            self.master, self.source, self.roi, self.count,
            crop=self.crop, source_size=self.size, transform=self.transform,
            output_size=self.out_size, fps=self.fps,
            ffprobe=FFPROBE, ffmpeg=FFMPEG)
        self.assertEqual(result["status"], "已测量")
        self.assertEqual(result["frames"], self.count)
        self.assertEqual(result["measurement"], "decoded_master_plus_source_crop")
        self.assertGreaterEqual(result["coverage"], 0.9)
        self.assertGreater(result["raw"]["jitter_px"], result["processed"]["jitter_px"])
        self.assertTrue(result["improved"]["jitter_px"])
        self.assertTrue(result["regions"])
        self.assertTrue(result["worst_1s"])
        self.assertGreaterEqual(result["peak_frame"], 1)
        self.assertIsNotNone(result["motion_retained"])
        coord = result["coordinate_system"]
        self.assertEqual(coord["source"], "original_frame_normalized")
        self.assertEqual(coord["crop"], list(self.crop))
        self.assertEqual(coord["output_size"], list(self.out_size))
        raw_expected = [(128 - 40) / 400, (72 - 20) / 225,
                        (320 - 40) / 400, (180 - 20) / 225]
        out_expected = [(128 - 60) / 2 / 160, (72 - 30) / 2 / 90,
                        (320 - 60) / 2 / 160, (180 - 30) / 2 / 90]
        np.testing.assert_allclose(result["roi_raw"], raw_expected, atol=1e-4)
        np.testing.assert_allclose(result["roi_output"], out_expected, atol=1e-4)
        self.assertNotAlmostEqual(result["roi_raw"][0], result["roi_output"][0])
        self.assertIn("processed", result["independent"])
        self.assertEqual(len(result["independent"]["processed"]), 2)

    def test_frame_count_mismatch_is_rejected(self):
        result = rec.check_master_quality(
            self.master, self.source, self.roi, self.count - 1,
            crop=self.crop, source_size=self.size, transform=self.transform,
            output_size=self.out_size, fps=self.fps,
            ffprobe=FFPROBE, ffmpeg=FFMPEG)
        self.assertEqual(result["status"], "帧数异常")
        self.assertFalse(result["integrity"]["ok"])

    def test_timestamps_must_be_monotonic(self):
        real = rec._probe_metadata
        stamps = list(np.arange(self.count) / self.fps)
        stamps[5], stamps[6] = stamps[6], stamps[5]

        def fake(path, probe, ffmpeg=None):
            meta = real(path, probe, ffmpeg)
            meta["timestamps"] = stamps
            return meta

        with patch.object(rec, "_probe_metadata", side_effect=fake):
            info = rec.verify_video(
                self.master, self.count, self.out_size[0], self.out_size[1], self.fps,
                pix_fmt="yuv420p10le",
                color=dict(color_primaries="bt709", color_transfer="bt709",
                           color_space="bt709", color_range="tv"),
                ffprobe=FFPROBE, ffmpeg=FFMPEG)
        self.assertFalse(info["checks"]["timestamps"])
        self.assertFalse(info["ok"])


class FakeProc:
    """In-memory encoder process for failure paths (no ffmpeg child)."""
    def __init__(self, exit_code=0, write_error=None):
        self.stdin = self
        self.stderr = io.BytesIO(b"fake encoder failure" if exit_code else b"")
        self.exit_code = exit_code
        self.write_error = write_error
        self.closed = False
        self.killed = False
        self.waited = False

    def write(self, data):
        if self.write_error is not None:
            raise self.write_error
        return len(data)

    def close(self):
        self.closed = True

    def poll(self):
        return self.exit_code if self.waited else None

    def kill(self):
        self.killed = True
        self.exit_code = -9

    def wait(self):
        self.waited = True
        return self.exit_code


class RunSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(2)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.source = cls.root / "src"
        small_sequence(cls.source)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_main(self, out, *options, patch_subprocess=None):
        argv = ["timelapse.py", "run", str(self.source), "--out", str(out),
                "--no-log", "--mode", "static", "--scene", "nature",
                "--no-lock", "--no-row-stabilize", "--no-deflicker",
                "--width", "160", "--height", "90", "--fps", "25",
                "--preset", "ultrafast", *map(str, options)]
        if FFMPEG:
            argv += ["--ffmpeg", FFMPEG]
        stdout, stderr = io.StringIO(), io.StringIO()
        patcher = patch.object(tl, "subprocess", Popen=patch_subprocess) if patch_subprocess else None
        try:
            if patcher:
                patcher.start()
            with patch.object(sys, "argv", argv), redirect_stdout(stdout), redirect_stderr(stderr):
                tl.main()
        finally:
            if patcher:
                patcher.stop()
        return stdout.getvalue(), stderr.getvalue()

    @unittest.skipUnless(FFMPEG and FFPROBE, "需要 ffmpeg 和 ffprobe")
    def test_no_compare_with_verify_measures_decoded_master(self):
        out = self.root / "master_only"
        stdout, _ = self.run_main(out, "--no-compare", "--verify")
        info = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        self.assertTrue(info["integrity"]["ok"])
        self.assertTrue(info["integrity"]["master"]["ok"])
        self.assertEqual(info["integrity"]["master"]["decoded_frames"], 12)
        self.assertEqual(info["quality"]["status"], "已测量")
        self.assertTrue(info["quality"]["verified"])
        self.assertEqual(info["quality"]["measurement"],
                         "decoded_master_plus_source_crop")
        self.assertFalse(info["quality"]["requires_user_confirmation"])
        self.assertEqual(info["delivery_decision"]["action"], "published")
        self.assertFalse(info["delivery_decision"]["user_confirmation_required"])
        self.assertFalse((out / "compare-1080p.mp4").exists())
        names = [p.name for p in out.iterdir()]
        self.assertIn("master-160x90-25p.mp4", names)
        self.assertFalse([name for name in names if name.startswith("unchecked-")])
        report = (out / "report.txt").read_text(encoding="utf-8")
        self.assertIn("画质证据: 已测量", report)
        self.assertTrue(stdout)

    @unittest.skipUnless(FFMPEG and FFPROBE, "需要 ffmpeg 和 ffprobe")
    def test_real_run_measures_decoded_master_and_keeps_formal_names(self):
        out = self.root / "measured"
        stdout, _ = self.run_main(out)
        info = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        self.assertTrue(info["integrity"]["ok"])
        self.assertTrue(info["integrity"]["master"]["ok"])
        self.assertEqual(info["integrity"]["master"]["decoded_frames"], 12)
        self.assertTrue(all(c["ok"] for c in info["integrity"]["comparisons"].values()))
        self.assertEqual(info["quality"]["status"], "已测量")
        self.assertTrue(info["quality"]["verified"])
        self.assertEqual(info["quality"]["measurement"], "decoded_master_plus_source_crop")
        self.assertFalse(info["quality"]["requires_user_confirmation"])
        self.assertEqual(info["delivery_decision"]["action"], "published")
        self.assertFalse(info["delivery_decision"]["user_confirmation_required"])
        comp = info["comparison"]
        for key in ("coordinate_system", "roi_source", "roi_raw", "roi_output",
                    "coverage", "worst_1s", "peak_frame", "motion_retained",
                    "regions", "independent", "warnings"):
            self.assertIn(key, comp)
        report = (out / "report.txt").read_text(encoding="utf-8")
        self.assertIn("文件完整性（母版）: 通过", report)
        self.assertIn("画质证据: 已测量", report)
        self.assertFalse(list(out.glob(".encoding-*")))
        self.assertIn("master-160x90-25p.mp4", "\n".join(p.name for p in out.iterdir()))
        self.assertIn("compare-1080p.mp4", "\n".join(p.name for p in out.iterdir()))
        self.assertTrue(stdout)

    @unittest.skipUnless(FFMPEG and FFPROBE, "需要 ffmpeg 和 ffprobe")
    def test_skipped_verification_is_not_green(self):
        out = self.root / "noverify"
        self.run_main(out, "--no-compare")
        info = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        self.assertTrue(info["integrity"]["master"]["ok"])
        self.assertEqual(info["quality"]["status"], "跳过（--no-compare）")
        self.assertFalse(info["quality"]["verified"])
        self.assertTrue(info["quality"]["requires_user_confirmation"])
        self.assertEqual(info["delivery_decision"]["action"], "not_published")
        self.assertTrue(info["delivery_decision"]["user_confirmation_required"])
        report = (out / "report.txt").read_text(encoding="utf-8")
        self.assertIn("画质证据: 跳过（--no-compare）", report)
        self.assertIn("需用户确认保留", report)
        names = [p.name for p in out.iterdir()]
        self.assertIn("unchecked-master-160x90-25p.mp4", names)
        self.assertNotIn("master-160x90-25p.mp4", names)
        self.assertFalse([p for p in out.glob(".encoding-*")])

    @unittest.skipUnless(FFMPEG and FFPROBE, "需要 ffmpeg 和 ffprobe")
    def test_no_verify_still_checks_integrity(self):
        out = self.root / "integrity_only"
        self.run_main(out, "--no-verify")
        info = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        self.assertTrue(info["integrity"]["ok"])
        self.assertTrue(info["integrity"]["master"]["ok"])
        self.assertTrue(all(c["ok"] for c in info["integrity"]["comparisons"].values()))
        self.assertEqual(info["quality"]["status"], "跳过（--no-verify）")
        self.assertFalse(info["quality"]["verified"])
        self.assertTrue(info["delivery_decision"]["user_confirmation_required"])
        self.assertIn("unchecked-master-160x90-25p.mp4",
                      [p.name for p in out.iterdir()])

    @unittest.skipUnless(FFMPEG and FFPROBE, "需要 ffmpeg 和 ffprobe")
    def test_unconfirmed_quality_retains_unchecked_until_accept_quality(self):
        not_improved = dict(
            status="无改善", frames=12, coverage=1.0,
            raw=dict(jitter_px=0.5, flicker_ev=0.02),
            processed=dict(jitter_px=0.5, flicker_ev=0.02),
            measurement="decoded_master_plus_source_crop",
            requires_user_confirmation=True)
        out = self.root / "quality_unchecked"
        with patch.object(tl, "check_master_quality", return_value=not_improved):
            self.run_main(out, "--no-compare", "--verify")
        info = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        self.assertTrue(info["integrity"]["master"]["ok"])
        self.assertNotIn("published", info)
        self.assertEqual(info["delivery_decision"]["action"], "not_published")
        self.assertTrue(info["delivery_decision"]["user_confirmation_required"])
        names = [p.name for p in out.iterdir()]
        self.assertIn("unchecked-master-160x90-25p.mp4", names)
        self.assertNotIn("master-160x90-25p.mp4", names)
        self.assertIn("画质证据: 无改善", (out / "report.txt").read_text(encoding="utf-8"))

        accepted = self.root / "quality_accepted"
        with patch.object(tl, "check_master_quality", return_value=not_improved):
            self.run_main(accepted, "--no-compare", "--verify", "--accept-quality")
        info = json.loads((accepted / "analysis.json").read_text(encoding="utf-8"))
        self.assertTrue(info["integrity"]["master"]["ok"])
        self.assertEqual(info["delivery_decision"]["action"], "published")
        self.assertFalse(info["delivery_decision"]["user_confirmation_required"])
        self.assertTrue(info["delivery_decision"]["accepted_by_user"])
        names = [p.name for p in accepted.iterdir()]
        self.assertIn("master-160x90-25p.mp4", names)
        self.assertFalse([name for name in names if name.startswith("unchecked-")])

    @unittest.skipUnless(FFMPEG and FFPROBE, "需要 ffmpeg 和 ffprobe")
    def test_integrity_failure_blocks_publication(self):
        out = self.root / "blocked"
        failure = dict(ok=False, simulated=False, decoded_frames=0,
                       checks=dict(decodable=False, frames=False, timestamps=False,
                                   size=False, color=False, fps=False),
                       errors=["模拟解码失败"])
        with patch.object(tl, "verify_video", return_value=failure):
            with self.assertRaises(SystemExit) as ctx:
                self.run_main(out, "--accept-quality")
        self.assertIn("完整性", str(ctx.exception))
        self.assertFalse(list(out.glob("master-*.mp4")))
        self.assertFalse(list(out.glob(".encoding-*")))
        info = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
        self.assertEqual(info["delivery_decision"]["action"], "blocked")
        self.assertNotIn("published", info)
        self.assertFalse((out / "compare-1080p.mp4").exists())

    def test_encoder_failure_waits_all_and_cleans_hidden_fragments(self):
        out = self.root / "encfail"
        created = []

        def failed(*args, **kwargs):
            proc = FakeProc(exit_code=1)
            created.append(proc)
            return proc

        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                self.run_main(out, "--panel-mode", "both", patch_subprocess=failed)
        self.assertIn("编码失败", str(ctx.exception))
        self.assertTrue(all(p.waited and p.closed for p in created))
        self.assertFalse(list(out.glob("*.mp4")))
        self.assertFalse(list(out.glob(".encoding-*")))

    def test_disk_full_during_write_kills_encoders_and_leaves_no_master(self):
        out = self.root / "diskfull"
        created = []

        def full(*args, **kwargs):
            proc = FakeProc(exit_code=0, write_error=OSError(errno.ENOSPC, "No space left"))
            created.append(proc)
            return proc

        with self.assertRaises(OSError):
            self.run_main(out, "--no-compare", patch_subprocess=full)
        self.assertTrue(created)
        self.assertTrue(all(p.killed and p.waited for p in created))
        self.assertFalse(list(out.glob("master-*.mp4")))
        self.assertFalse(list(out.glob(".encoding-*")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
