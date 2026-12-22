"""Run only in the verification environment. Cache tests use disposable fixtures."""
import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import timelapse as tl, cache_guard, cache_clean, tl_media, scene_grade


class Endpoint(unittest.TestCase):
    def estimate(self,values):
        def chain(frames,key,roi,trace):
            dx = next(values,None)
            if dx is None:
                return None
            transform = np.eye(3)
            transform[0,2] = dx
            return transform,.7
        blank = np.zeros((16,24),np.float32)
        with patch.object(tl,"_proxy_gray",return_value=(blank,1)), \
             patch.object(tl,"_gray",return_value=blank), \
             patch.object(tl,"_roi_match",return_value=None), \
             patch.object(tl,"_chain_check",side_effect=chain):
            return tl.inspect_track(list(range(180)),[0,0,1,1],960,540)

    def test_single_chain_is_insufficient(self):
        result = self.estimate(iter([80]))
        self.assertFalse(result["trusted"])
        self.assertEqual(result["reason"],"insufficient_consensus")

    def test_staggered_checks(self):
        result = self.estimate(iter([81,None,None,79,80]))
        self.assertTrue(result["trusted"])
        self.assertEqual(result["agreeing"],3)
        self.assertAlmostEqual(result["dx"],80)

    def test_bridge_requires_both_sources(self):
        a = np.array([174.,60.,-20.,1.07])
        paths = np.array([[171,47,-19.5,1.065],[162,53,-19.8,1.071],[169,41,-21.75,1.067]])
        self.assertIsNone(tl._bridge_consensus([a],paths,6000))
        self.assertIsNone(tl._bridge_consensus([a,a+80],paths,6000))
        self.assertIsNone(tl._bridge_consensus([a,a],paths+100,6000))
        self.assertIsNotNone(tl._bridge_consensus([a,a],paths,6000))

    def test_conflicting_paths(self):
        self.assertFalse(self.estimate(iter([80,110]))["trusted"])

    def test_chain_records_failed_interval(self):
        trace = {}
        frame = np.zeros((100,100),np.uint8)
        with patch.object(tl,"_pair",return_value=None):
            self.assertIsNone(tl._chain_check({0:frame,6:frame},(0,6),[0,0,1,1],trace))
        self.assertEqual(trace["pair"],[0,6])
        self.assertEqual(trace["status"],"failed")


class Cache(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.raw = self.home/"raw"
        self.raw.mkdir()
        self.out = self.home/"results"/"one"
        dev = self.out/"develop"
        self.linear = dev/"linear"
        self.linear.mkdir(parents=True)
        self.marker = dev/"cache.json"
        rows = ["index,file"]
        for i in range(3):
            (self.raw/f"{i}.nef").write_bytes(b"fixture")
            np.save(self.linear/f"{i:06d}.npy",np.zeros((2,4,3),np.uint16))
            rows.append(f"{i},{i}.nef")
        (dev/"registration.csv").write_text(chr(10).join(rows),encoding="utf8")
        meta = dict(source=str(self.raw),size=[4,2],count=3,margin=0.,align=None,
                    wb=[1]*4,linear="sRGB uint16",start=0,stride=1)
        meta["fingerprint"] = cache_guard.seal(meta,cache_guard.inventory(self.raw,tl_media.RAW_EXT)[1],None,0)
        self.marker.write_text(json.dumps(meta),encoding="utf8")
        analysis = dict(frames=3,input=dict(count=3,size=[4,2],type="raw",cache="develop"))
        (self.out/"analysis.json").write_text(json.dumps(analysis),encoding="utf8")
        for name in ("master.mp4","report.txt","look.json"):
            (self.out/name).write_bytes(b"keep")

    def test_source_count(self):
        (self.raw/"3.nef").write_bytes(b"added")
        with self.assertRaisesRegex(ValueError,"原片"):
            tl_media.cache_frames(self.marker,0)

    def test_source_timestamp(self):
        f = self.raw/"0.nef"
        os.utime(f,(1000000000,1000000000))
        with self.assertRaisesRegex(ValueError,"修改时间"):
            tl_media.cache_frames(self.marker,0)

    def double_edit(self,key,value):
        meta = tl_media.read_config(self.marker)
        meta[key] = meta["fingerprint"]["settings"][key] = value
        self.marker.write_text(json.dumps(meta),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"指纹校验失败"):
            tl_media.cache_frames(self.marker,0)

    def test_double_margin(self):
        self.double_edit("margin",.02)

    def test_double_align(self):
        self.double_edit("align",[.1,.2,.8,.9])

    def test_settings(self):
        for opts in (dict(margin=.02),dict(align=[0,0,1,1]),dict(wb=[2,1,1,1])):
            with self.assertRaisesRegex(ValueError,"不匹配"):
                tl_media.cache_frames(self.marker,0,SimpleNamespace(**opts))

    def test_changed_record_cannot_be_reused(self):
        meta = tl_media.read_config(self.marker)
        meta["margin"] = .02
        self.marker.write_text(json.dumps(meta),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"显影参数"):
            tl_media.cache_frames(self.marker,0)

    def test_clean_preview_and_confirm(self):
        a = SimpleNamespace(out=None,root=self.out.parent,yes=False)
        before = set(self.out.rglob("*"))
        cache_clean.clean(a)
        self.assertEqual(set(self.out.rglob("*")),before)
        a.yes = True
        cache_clean.clean(a)
        self.assertEqual(before-set(self.out.rglob("*")),
                         {self.linear/f"{i:06d}.npy" for i in range(3)})
        with self.assertRaisesRegex(ValueError,"已回收"):
            tl_media.cache_frames(self.marker,0)

        for path in (self.out,self.marker.parent,self.linear):
            args = SimpleNamespace(input="linear",source=path,raw_ext=None,limit=0)
            with self.assertRaisesRegex(ValueError,"已回收.*cache.json 仍在"):
                tl_media.select(args,(),None)

    def delivery(self,owned=True):
        master = self.out/"master-3840x2160-30p.mp4"
        compare = self.out/"compare-1080p.mp4"
        master.write_bytes(b"delivery")
        compare.write_bytes(b"comparison")
        path = self.out/"analysis.json"
        info = tl_media.read_config(path)
        info["published"] = cache_clean.published(master,[compare],owned)
        path.write_text(json.dumps(info),encoding="utf8")
        return SimpleNamespace(out=self.out,decision="final",yes=False,remove_compare=False),master,compare

    def test_yes_never_implies_final(self):
        a,master,compare = self.delivery()
        a.decision = None
        a.remove_compare = True
        cache_clean.finalize(a)
        a.yes = True
        with self.assertRaisesRegex(ValueError,"--decision final"):
            cache_clean.finalize(a)
        with patch.object(sys,"argv",["tl","finalize","--out",str(self.out),"--yes"]):
            with self.assertRaisesRegex(ValueError,"--decision final"):
                tl.main()
        self.assertFalse((self.out/"finalization.json").exists())
        self.assertTrue(master.exists() and compare.exists())
        self.assertEqual(len(list(self.linear.glob("*.npy"))),3)

    def test_failure_report_never_authorizes_reclamation(self):
        a,master,compare = self.delivery()
        path = self.out/"analysis.json"
        info = tl_media.read_config(path)
        info.update(stopped_at="参考帧复核")
        path.write_text(json.dumps(info),encoding="utf8")
        with self.assertRaisesRegex(ValueError,"中断"):
            cache_clean.clean(SimpleNamespace(out=None,root=self.out.parent,yes=True))
        a.decision,a.yes = "final",True
        with self.assertRaisesRegex(ValueError,"没有本版"):
            cache_clean.finalize(a)
        self.assertEqual(len(list(self.linear.glob("*.npy"))),3)
        self.assertTrue(master.exists() and compare.exists())

    def test_no_delivery_files(self):
        with self.assertRaisesRegex(ValueError,"--out.*analysis.json"):
            cache_clean.finalize(SimpleNamespace(out=self.home/"results",decision=None,yes=False))

    def test_decisions_and_repeat(self):
        a,master,compare = self.delivery()
        cache_clean.finalize(a)
        self.assertFalse((self.out/"finalization.json").exists())
        for decision in ("adjust","later"):
            a.decision = decision
            cache_clean.finalize(a)
            self.assertEqual(len(list(self.linear.glob("*.npy"))),3)
        a.decision,a.yes = "final",True
        cache_clean.finalize(a)
        cache_clean.finalize(a)
        self.assertFalse(list(self.linear.glob("*.npy")))
        self.assertEqual(tl_media.read_config(self.out/"finalization.json")["removed"],3)
        self.assertTrue(compare.exists() and master.exists() and self.marker.exists())

    def test_changed_master_blocks(self):
        a,master,_ = self.delivery()
        master.write_bytes(b"changed")
        a.yes = True
        with self.assertRaises(ValueError):
            cache_clean.finalize(a)
        self.assertEqual(len(list(self.linear.glob("*.npy"))),3)

    def test_changed_compare_blocks_before_cache(self):
        a,_,compare = self.delivery()
        compare.write_bytes(b"replacement")
        a.remove_compare = a.yes = True
        with self.assertRaises(ValueError):
            cache_clean.finalize(a)
        self.assertEqual(len(list(self.linear.glob("*.npy"))),3)

    def test_compare_requires_opt_in_and_external_cache_stays(self):
        a,master,compare = self.delivery(False)
        a.yes = True
        cache_clean.finalize(a)
        self.assertTrue(compare.exists())
        a.remove_compare = True
        cache_clean.finalize(a)
        self.assertFalse(compare.exists())
        self.assertTrue(master.exists())
        self.assertEqual(len(list(self.linear.glob("*.npy"))),3)

    def test_no_master_record(self):
        with self.assertRaisesRegex(ValueError,"母版"):
            cache_clean.finalize(SimpleNamespace(out=self.out,decision="final",yes=True))
        self.assertEqual(len(list(self.linear.glob("*.npy"))),3)

    def test_staging_failure_only_owns_temporary_media(self):
        job = tl._EncodingFiles()
        temp = job.stage(self.out/"sample.mp4")
        temp.write_bytes(b"incomplete")
        job.cleanup()
        self.assertFalse(temp.exists())
        self.assertTrue((self.out/"master.mp4").exists())

    def test_reject_source_and_foreign_file(self):
        with self.assertRaises(ValueError):
            cache_clean.clean(SimpleNamespace(out=self.raw,root=None,yes=True))
        (self.linear/"other.npy").write_bytes(b"keep")
        with self.assertRaises(ValueError):
            cache_clean.plan(self.out)
        self.assertEqual(len(list(self.linear.glob("*.npy"))),4)


class Tone(unittest.TestCase):
    def test_matched_contrast_unchanged(self):
        rng = np.random.default_rng(42)
        cube = rng.random((10,10,10,3),dtype=np.float32)
        sample = lambda v:v.reshape(-1,3)
        result,_ = scene_grade._shadow_fit(cube,sample(cube),sample,np.arange(1000)%2==0)
        np.testing.assert_array_equal(result,cube)
