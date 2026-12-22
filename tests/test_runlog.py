"""No media, network access or subprocess needed."""
from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import timelapse as tl, runlog


class LogTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.logs = Path(temp.name)/"logs"
        self.secret = "SENSITIVE_DO_NOT_LOG"
        self.source = Path(temp.name)/self.secret
        self.stdout = io.StringIO()

    def invoke(self,cmd,*opts):
        argv = ["timelapse",cmd,str(self.source),*map(str,opts)]
        with patch.object(sys,"argv",argv),redirect_stdout(self.stdout),redirect_stderr(io.StringIO()):
            tl.main()

    def events(self):
        path, = self.logs.glob("*.jsonl")
        text = path.read_text(encoding="utf-8")
        self.assertNotIn(self.secret,text)
        rows = [json.loads(line) for line in text.splitlines()]
        self.assertEqual(len({r["run_id"] for r in rows}),1)
        self.assertEqual([r["seq"] for r in rows],list(range(1,len(rows)+1)))
        times = [r["elapsed_ms"] for r in rows]
        self.assertEqual(times,sorted(times))
        return rows

    def test_inspect(self):
        def fake(a):
            runlog.event("input",kind="jpg",frames=8)
            runlog.decision({"selected_mode":"static","kind":self.secret},{"selected":"nature"})
            runlog.event("progress",stage=self.secret)
            print("{}")
        with patch.object(tl,"cmd_inspect",fake):
            self.invoke("inspect","--log-dir",self.logs)
        self.assertEqual(json.loads(self.stdout.getvalue()),{})
        rows = self.events()
        self.assertEqual(rows[-1]["status"],"success")
        self.assertIn("decision",[r["event"] for r in rows])
        self.assertTrue(any("duration_ms" in r for r in rows))

    def test_input_failure(self):
        with self.assertRaises(ValueError):
            self.invoke("probe","--log-dir",self.logs)
        rows = self.events()
        self.assertEqual(rows[-1]["status"],"failed")
        self.assertTrue(any(r["event"]=="error" and r["stage"]=="input" for r in rows))
        self.assertEqual(rows[-1]["module"],"tl_media")
        self.assertGreater(rows[-1]["line"],0)

    def test_exit_and_privacy(self):
        with patch.object(tl,"cmd_run",side_effect=SystemExit(self.secret)):
            with self.assertRaises(SystemExit):
                self.invoke("run","--out",self.logs.parent/"output","--log-dir",self.logs)
        self.assertEqual(self.events()[-1]["error_type"],"SystemExit")

    def test_disabled(self):
        with patch.object(runlog.Path,"home",return_value=self.logs):
            with self.assertRaises(ValueError):
                self.invoke("develop","--out",self.logs.parent/"cache","--no-log")
        self.assertFalse(self.logs.exists())

    def test_unsafe_directory(self):
        with self.assertRaises(ValueError):
            self.invoke("inspect","--log-dir",self.source/"logs")
        self.assertFalse(self.source.exists())


if __name__=="__main__":
    unittest.main()
