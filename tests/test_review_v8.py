"""Contracts for the v9 feature request and v10 review of v8."""
import io
import json
from contextlib import redirect_stdout
from unittest.mock import patch
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import timelapse as tl


class Span(unittest.TestCase):
    def test_small_span(self):
        g = tl._ground_span(.29,3.71)
        self.assertIsNone(g["relative_error"])
        self.assertEqual(g["status"],"not_required")
        self.assertNotIn("%",tl._ground_message(g))

    def test_one_large_is_not_exempt(self):
        self.assertEqual(tl._ground_span(.29,9)["status"],"failed")
        self.assertEqual(tl._ground_span(10,10)["status"],"ok")

class ColorAudit(unittest.TestCase):
    def test_standard_pairs(self):
        from scripts.reference_qc import delta_e00
        left = [[50,2.6772,-79.7751],[50,3.1571,-77.2803],[50,0,0]]
        right = [[50,0,-82.7485],[50,0,-82.7485],[50,-1,2]]
        np.testing.assert_allclose(delta_e00(left,right),[2.0425,2.8615,2.3669],atol=.0001)
        np.testing.assert_allclose(delta_e00(left,right),delta_e00(right,left),atol=1e-8)

    def test_pre_encode_sample_is_not_a_verified_master(self):
        from scripts.reference_qc import Audit
        image = np.random.default_rng(19).integers(0,256,(160,240,3),dtype=np.uint8)
        a = SimpleNamespace(reference_info=dict(frames=[dict(frame=1,style_only=False)],unresolved=[]),
                            ref_targets={1:image})
        audit = Audit(a)
        audit.base[1] = image//2
        audit.output[1] = image
        audit.finish(None)
        item = a.reference_info["frames"][0]
        self.assertEqual(len(item["checks"]),5)
        self.assertEqual(item["sample_judgement"],"pass")
        self.assertEqual(a.reference_info["judgement"],"unavailable")
        self.assertEqual(item["measurement"],"before_encode")


class References(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.refs = root/"refs"
        self.refs.mkdir()
        self.paths = [root/f"AAA_{i+2:04}.jpg" for i in range(4)]
        self.rng = np.random.default_rng(48)
        for path in self.paths:
            self.picture(path)
        self.a = SimpleNamespace(references=self.refs,ref_at=None,ref_match="auto",
                                 ref_time_tolerance=2.,input_info={},
                                 grade=SimpleNamespace(apply=self.base))

    @staticmethod
    def base(rgb,i):
        return tl.tl_media.TO_DISPLAY[rgb][...,::-1].astype(np.uint16)*257

    def picture(self,path,h=320,w=480):
        arr = self.rng.integers(0,256,(h,w,3),dtype=np.uint8)
        Image.fromarray(arr).save(path,quality=96)

    def resolve(self):
        from scripts.reference_match import resolve
        resolve(self.a,self.paths,"jpg",lambda i:tl.tl_media.Frame(self.paths[i],"jpg",None,None).linear())
        return self.a.reference_info

    def test_t1_only_cropped_first_frame_matches(self):
        with Image.open(self.paths[0]) as image:
            image.crop((0,21,480,291)).save(self.refs/"-360.jpg",quality=96)
        self.picture(self.refs/"独立风景.jpg",270)
        before = {p:p.read_bytes() for p in self.refs.iterdir()}
        ref = self.resolve()
        self.assertEqual(list(self.a.matches),[0])
        self.assertTrue(ref["frames"][0]["unique_first_alignment"])
        self.assertEqual(ref["frames"][0]["matched_by"],"single")
        self.assertEqual(ref["unresolved"][0]["file"],"独立风景.jpg")
        self.assertEqual(before,{p:p.read_bytes() for p in self.refs.iterdir()})

    def test_t2_unpaired(self):
        self.picture(self.refs/"external.jpg")
        ref = self.resolve()
        item = ref["frames"][0]
        self.assertEqual(item["matched_by"],"single")
        self.assertTrue(item["style_only"])
        self.assertFalse(self.a.ref_targets)
        self.assertIn("未确认同机位","".join(tl.delivery.summary(dict(reference=ref,published=True))))
        cube,shift = tl.scene_grade.style_cube(self.a.ref_samples[0][1],np.full((32,32,3),.25,"f"))
        self.assertEqual(cube.shape,(33,33,33,3))
        self.assertTrue(np.isfinite(cube).all())
        self.assertTrue(np.all(np.abs(shift)<=[4,3,3]))

    def test_t3_unresolved_reasons(self):
        for name in ("a.jpg","b.jpg"):
            self.picture(self.refs/name)
        with self.assertRaises(ValueError) as failure:
            self.resolve()
        for part in ("a.jpg","b.jpg","480×320","无同名","无前导数字","无 EXIF","--ref-at first"):
            self.assertIn(part,str(failure.exception))
        self.assertEqual(len(self.a.reference_info["unresolved"]),2)

    def test_t4_explicit_position(self):
        for name in ("x.jpg","y.jpg"):
            self.picture(self.refs/name)
        self.a.ref_at = ["first"]
        info = self.resolve()
        self.assertEqual(info["frames"][0]["matched_by"],"explicit")
        self.assertEqual(self.a.matches[0].name,"x.jpg")
        self.assertEqual(info["unresolved"][0]["file"],"y.jpg")
        self.a.ref_at = ["first,last"]
        self.assertEqual([x["frame"] for x in self.resolve()["frames"]],[0,3])

    def test_t5_aspect_does_not_imply_alignment(self):
        path = self.refs/"look.jpg"
        self.picture(path,300,390)
        ref = self.resolve()
        self.assertIn("色差可能来自内容差异","".join(tl.delivery.summary(dict(reference=ref,published=True))))
        self.picture(path,160,480)
        with self.assertRaisesRegex(ValueError,"25%"):
            self.resolve()

    def test_index_and_name_sorted_by_time(self):
        (self.refs/"003山.jpg").write_bytes(self.paths[3].read_bytes())
        (self.refs/self.paths[1].name).write_bytes(self.paths[1].read_bytes())
        items = self.resolve()["frames"]
        self.assertEqual([(x["frame"],x["matched_by"]) for x in items],[(1,"name"),(3,"index")])

    def test_exif_tie_and_tolerance(self):
        from datetime import datetime,timedelta
        from scripts import reference_match as rm
        start = datetime(2025,5,6)
        times = [start,start+timedelta(seconds=4)]
        for delay,expected in [(1,0),(2,"ambiguous_time"),(8,"too_far")]:
            attempt = {}
            with patch.object(rm,"timestamp",return_value=start+timedelta(seconds=delay)):
                i,method,delta = rm.assignment(self.refs/"x.jpg",{},self.paths,attempt,"exif",
                                               False,None,times,2.)
            if expected==0:
                self.assertEqual((i,method,delta),(0,"exif",1.))
            else:
                self.assertIsNone(i)
                self.assertEqual(attempt["exif"],expected)


class Delivery(unittest.TestCase):
    def check_sections(self,text):
        headers = ["【已生效】","【未生效】","【需要你处理】"]
        self.assertEqual([s for s in text.splitlines() if s.startswith("【")],headers)

    def test_t6_without_reference(self):
        plan = dict(published=True,comparison=dict(raw=dict(jitter_px=.097,flicker_ev=.04),
                      processed=dict(jitter_px=.0995,flicker_ev=.02)))
        result = "\n".join(tl.delivery.summary(plan))
        self.check_sections(result)
        self.assertIn("仿色未请求",result)
        self.assertIn("无改善",result)
        self.assertNotIn("增稳",str(plan["delivery_summary"]["已生效"]))
        self.assertIn("亮度波动",str(plan["delivery_summary"]["已生效"]))

    def test_t7_lights_are_not_an_action(self):
        values = dict(jitter_px=.0007,flicker_ev=.02)
        plan = dict(published=True,scene={"city":{"events":[{"peak":12}]}},
                    comparison=dict(raw=values,processed=values,status="无改善"))
        text = "\n".join(tl.delivery.summary(plan))
        self.check_sections(text)
        self.assertIn("无改善，集中亮灯",text)
        self.assertFalse(plan["delivery_summary"]["需要你处理"])
        self.assertFalse(plan["delivery_summary"]["已生效"])

    def test_disabled_corrections_are_not_improvements(self):
        plan = dict(published=True,strength=0,static_guard=dict(locked=True),lock=False,
                    comparison=dict(raw=dict(jitter_px=.02,flicker_ev=.01),
                                    processed=dict(jitter_px=.01,flicker_ev=.005)))
        text = "\n".join(tl.delivery.summary(plan))
        self.assertFalse(plan["delivery_summary"]["已生效"])
        for term in ("强度为零","停用几何补偿","仿色未请求"):
            self.assertIn(term,text)

    def test_manual_review_and_override(self):
        plan = dict(published=True,frames=183,input=dict(cache_state="override"),
                    endpoint=dict(trusted=False,track_xy=[176.5,62.4],checks=[dict(endpoint=[171,47])]))
        text = "\n".join(tl.delivery.summary(plan))
        for word in ("--verify","缓存不匹配","176.5/62.4","171.0/47.0","182"):
            self.assertIn(word,text)
        self.assertNotIn("已验证",text)

    def test_failure_and_old_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = SimpleNamespace(source=root/"src",out=root/"result")
            def stop(args):
                args.run_stage = "机位和场景识别"
                args.plan = dict(selected_mode="uncertain")
                raise SystemExit("需要确认")
            stream = io.StringIO()
            with redirect_stdout(stream),patch.object(tl,"_run",side_effect=stop):
                with self.assertRaises(SystemExit):
                    tl.cmd_run(a)
            report = (a.out/"report.txt").read_text(encoding="utf8")
            self.check_sections(report)
            self.assertEqual(report,stream.getvalue())
            self.assertIn("--mode static",report)
            info = json.loads((a.out/"analysis.json").read_text(encoding="utf8"))
            self.assertFalse(info["delivery_summary"]["已生效"])
            fresh = SimpleNamespace(source=a.source,out=a.out)
            with self.assertRaisesRegex(ValueError,"新的 --out"):
                tl.cmd_run(fresh)
            self.assertEqual(report,(a.out/"report.txt").read_text(encoding="utf8"))
            self.assertEqual(len(list(root.glob("result-failed-*/report.txt"))),1)

    def test_no_master_and_truncation(self):
        plan = dict(no_master=True,reference=dict(unresolved=[dict(file=str(i),reason="duplicate")
                                                             for i in range(7)]))
        lines = tl.delivery.summary(plan)
        self.assertEqual(lines[1].strip(),"无")
        self.assertIn("--no-master","".join(lines))
        self.assertEqual(len(lines)-lines.index("【需要你处理】")-1,4)
        self.assertEqual(len(plan["delivery_summary"]["需要你处理"]),7)


if __name__=="__main__":
    unittest.main()
