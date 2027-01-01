"""Regression tests for F01 cache integrity/leases and F02 offline engine checks.

Run with python tests/test_m0_cache.py. Uses only disposable fixtures.
"""
import hashlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import bootstrap, cache_guard, install_raw

try:
    import numpy as np
    from scripts import tl_media
except Exception:  # pragma: no cover - reported by the full test environment
    np = tl_media = None


def make_cache(home,count=2):
    raw = home/"raw"
    raw.mkdir(parents=True,exist_ok=True)
    cache = home/"cache"
    linear = cache/"linear"
    linear.mkdir(parents=True,exist_ok=True)
    rows = ["index,file"]
    for i in range(count):
        (raw/f"{i:05d}.nef").write_bytes(b"raw-frame")
        (linear/f"{i:06d}.npy").write_bytes(b"linear-"+bytes([i])*12)
        rows.append(f"{i},{i:05d}.nef")
    (cache/"registration.csv").write_text("\n".join(rows),encoding="utf8")
    snapshot = cache_guard.inventory(raw,{"nef"})[1]
    meta = dict(source=str(raw),size=[4,2],count=count,margin=0.,align=None,
                wb=[1]*4,linear="sRGB uint16",order="RGB",channels="RGB",
                transfer="linear",start=0,stride=1)
    meta["fingerprint"] = cache_guard.seal(
        meta,snapshot,None,0,manifest=cache_guard.manifest(linear))
    (cache/"cache.json").write_text(json.dumps(meta),encoding="utf8")
    return raw,cache,meta,snapshot


def write_stamp(cache,meta,stamp):
    meta["fingerprint"] = stamp
    (cache/"cache.json").write_text(json.dumps(meta),encoding="utf8")


def spawn_lease(scope,mode="shared"):
    repo = str(ROOT)
    code = ("import sys\nfrom scripts import cache_guard\n"
            f"with cache_guard.lease({str(Path(scope))!r},{mode!r}):\n"
            "    print('locked',flush=True)\n    sys.stdin.readline()\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = repo + os.pathsep + env.get("PYTHONPATH","")
    proc = subprocess.Popen([sys.executable,"-B","-c",code],stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
    line = proc.stdout.readline().strip()
    if line != "locked":
        detail = proc.stderr.read()
        proc.kill()
        proc.wait()
        raise AssertionError(f"lease helper failed: {line!r} {detail}")
    return proc


def stop_lease(proc):
    try:
        proc.stdin.write("\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for stream in (proc.stdin,proc.stdout,proc.stderr):
            try:
                stream.close()
            except OSError:
                pass


class Fingerprint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw,self.cache,self.meta,_ = make_cache(Path(self.tmp.name))

    def verify(self,**kw):
        a = SimpleNamespace(allow_cache_mismatch=kw.pop("allow",False))
        return cache_guard.verify(self.meta,[f"{i:05d}.nef" for i in range(2)],
                                  {"nef"},a,root=self.cache,**kw)

    def test_schema3_accepts_complete_manifest_and_optional_content(self):
        self.assertEqual(self.verify(),"verified")
        # Same size/content replacement is invisible without optional content hashing.
        path = self.cache/"linear"/"000001.npy"
        original = path.read_bytes()
        changed = bytes([original[0]^1])+original[1:]
        path.write_bytes(changed)
        self.assertEqual(self.verify(verify_content=False),"verified")
        with self.assertRaisesRegex(ValueError,"内容校验失败"):
            self.verify(verify_content=True)

    def test_truncated_or_missing_frame_rejected(self):
        path = self.cache/"linear"/"000000.npy"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,"大小不符|缺失"):
            self.verify()
        path.unlink()
        with self.assertRaisesRegex(ValueError,"缺失"):
            self.verify()

    def test_missing_manifest_or_tampered_digest_rejected(self):
        stamp = dict(self.meta["fingerprint"])
        stamp.pop("manifest")
        write_stamp(self.cache,self.meta,stamp)
        with self.assertRaisesRegex(ValueError,"指纹校验失败"):
            self.verify()
        # A schema 3 frame list must cover every frame in order.
        _,_,meta,_ = make_cache(Path(self.tmp.name)/"second")
        blocks = meta["fingerprint"]["manifest"]
        blocks.reverse()
        meta["fingerprint"]["digest"] = cache_guard.digest(meta["fingerprint"])
        write_stamp(Path(self.tmp.name)/"second"/"cache",meta,meta["fingerprint"])
        a = SimpleNamespace(allow_cache_mismatch=False)
        with self.assertRaisesRegex(ValueError,"完成清单"):
            cache_guard.verify(meta,[f"{i:05d}.nef" for i in range(2)],{"nef"},a,
                               root=Path(self.tmp.name)/"second"/"cache")

    def test_engine_color_change_requires_explicit_override(self):
        original = dict(self.meta["fingerprint"])
        for key,value in (("engine","linear-rgb-v1+rawpy-0"),("color",{"linear":"other"})):
            stamp = dict(original)
            stamp[key] = value
            stamp["digest"] = cache_guard.digest(stamp)
            write_stamp(self.cache,self.meta,stamp)
            with self.assertRaisesRegex(ValueError,"不匹配"):
                self.verify()
            self.assertEqual(self.verify(allow=True),"override")

    def test_legacy_schema2_remains_readable(self):
        raw,cache,meta,snapshot = make_cache(Path(self.tmp.name)/"legacy")
        meta["fingerprint"] = cache_guard.seal(meta,snapshot,None,0)
        (cache/"cache.json").write_text(json.dumps(meta),encoding="utf8")
        a = SimpleNamespace(allow_cache_mismatch=False)
        self.assertEqual(cache_guard.verify(meta,["00000.nef","00001.nef"],{"nef"},a,
                                            root=cache),"verified")


class Lease(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name)/"cache"
        (self.cache/"linear").mkdir(parents=True)

    def test_active_reader_blocks_exclusive_clean_and_exit_releases(self):
        proc = spawn_lease(self.cache,"shared")
        try:
            with self.assertRaisesRegex(ValueError,"正被其他任务使用"):
                with cache_guard.lease(self.cache,"exclusive"):
                    pass
        finally:
            stop_lease(proc)
        with cache_guard.lease(self.cache,"exclusive"):
            pass

    def test_shared_during_exclusive_and_upgrade_rejected(self):
        with cache_guard.lease(self.cache,"exclusive"):
            with cache_guard.lease(self.cache,"shared"):
                pass
        with cache_guard.lease(self.cache,"shared"):
            with self.assertRaisesRegex(ValueError,"不能升级"):
                with cache_guard.lease(self.cache,"exclusive"):
                    pass

    def test_scope_matches_output_develop_and_linear(self):
        out = Path(self.tmp.name)/"out"
        develop = out/"develop"
        linear = develop/"linear"
        linear.mkdir(parents=True)
        expected = develop.resolve()
        self.assertEqual(cache_guard.cache_scope(out),expected)
        self.assertEqual(cache_guard.cache_scope(develop),expected)
        self.assertEqual(cache_guard.cache_scope(linear),expected)
        alias = Path(self.tmp.name)/"alias"
        alias.symlink_to(out,target_is_directory=True)
        self.assertEqual(cache_guard.cache_scope(alias),expected)
        paths = {cache_guard._lock_path(cache_guard.cache_scope(path))
                 for path in (out,develop,linear,alias)}
        self.assertEqual(len(paths),1)

    def test_lock_symlink_target_is_not_followed_or_written(self):
        home = Path(self.tmp.name).resolve()
        cache = self.cache
        victim = home/"victim.txt"
        victim.write_text("safe",encoding="utf8")
        temp = home/"tmp"
        temp.mkdir()
        with patch.object(tempfile,"gettempdir",return_value=str(temp)):
            lock = cache_guard._lock_path(cache_guard.cache_scope(cache))
            lock.symlink_to(victim)
            with self.assertRaisesRegex(ValueError,"锁文件"):
                with cache_guard.lease(cache,"exclusive"):
                    pass
            self.assertEqual(victim.read_text(encoding="utf8"),"safe")
            self.assertTrue(lock.is_symlink())

    def test_lock_directory_symlink_and_hardlink_are_rejected(self):
        home = Path(self.tmp.name).resolve()
        cache = self.cache
        temp = home/"tmp"
        temp.mkdir()
        victim_dir = home/"victim-dir"
        victim_dir.mkdir()
        lock_dir = temp/"timelapse-stabilizer-locks"
        lock_dir.symlink_to(victim_dir,target_is_directory=True)
        with patch.object(tempfile,"gettempdir",return_value=str(temp)):
            with self.assertRaisesRegex(ValueError,"锁目录"):
                with cache_guard.lease(cache,"shared"):
                    pass
            self.assertEqual(list(victim_dir.iterdir()),[])
        lock_dir.unlink()
        victim = home/"victim.txt"
        victim.write_text("safe",encoding="utf8")
        with patch.object(tempfile,"gettempdir",return_value=str(temp)):
            lock = cache_guard._lock_path(cache_guard.cache_scope(cache))
            os.link(victim,lock)
            with self.assertRaisesRegex(ValueError,"锁文件"):
                with cache_guard.lease(cache,"exclusive"):
                    pass
            self.assertEqual(victim.read_text(encoding="utf8"),"safe")

    def test_lock_file_contents_are_not_rewritten(self):
        home = Path(self.tmp.name).resolve()
        cache = self.cache
        temp = home/"tmp"
        temp.mkdir()
        with patch.object(tempfile,"gettempdir",return_value=str(temp)):
            lock = cache_guard._lock_path(cache_guard.cache_scope(cache))
            lock.write_bytes(b"sentinel")
            with cache_guard.lease(cache,"exclusive"):
                pass
            self.assertEqual(lock.read_bytes(),b"sentinel")


@unittest.skipUnless(np is not None,"needs numpy/cv2 environment")
class CacheIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name).resolve()
        self.raw,self.cache,self.meta,_ = make_cache(self.home,count=2)
        g = np.zeros((2,4),np.float32)
        for i in range(2):
            np.save(self.cache/"linear"/f"{i:06d}.npy",np.full((2,4,3),i+1,np.uint16))
        self.meta["fingerprint"] = cache_guard.seal(
            self.meta,cache_guard.inventory(self.raw,{"nef"})[1],None,0,
            manifest=cache_guard.manifest(self.cache/"linear"))
        (self.cache/"cache.json").write_text(json.dumps(self.meta),encoding="utf8")

    def test_cache_frames_verifies_manifest_and_content_option(self):
        a = SimpleNamespace(allow_cache_mismatch=False)
        files = tl_media.cache_frames(self.cache/"cache.json",0,a)
        self.assertEqual([p.name for p in files],["000000.npy","000001.npy"])
        path = self.cache/"linear"/"000000.npy"
        data = bytearray(path.read_bytes())
        data[-1] ^= 1
        path.write_bytes(bytes(data))
        self.assertEqual(len(tl_media.cache_frames(self.cache/"cache.json",0)),
                         len(files))
        a.cache_check_content = True
        with self.assertRaisesRegex(ValueError,"内容校验失败"):
            tl_media.cache_frames(self.cache/"cache.json",0,a)

    def test_clean_refuses_active_reader_then_removes_after_exit(self):
        from scripts import cache_clean
        out = self.home/"results"/"one"
        dev = out/"develop"
        (dev/"linear").mkdir(parents=True)
        rows = ["index,file"]
        for i in range(2):
            (self.raw/f"{i:05d}.nef").write_bytes(b"raw-frame")
            np.save(dev/"linear"/f"{i:06d}.npy",np.full((2,4,3),i,np.uint16))
            rows.append(f"{i},{i:05d}.nef")
        (dev/"registration.csv").write_text("\n".join(rows),encoding="utf8")
        meta = dict(source=str(self.raw),size=[4,2],count=2,margin=0.,align=None,
                    wb=[1]*4,linear="sRGB uint16",order="RGB",channels="RGB",
                    transfer="linear",start=0,stride=1)
        meta["fingerprint"] = cache_guard.seal(
            meta,cache_guard.inventory(self.raw,{"nef"})[1],None,0,
            manifest=cache_guard.manifest(dev/"linear"))
        (dev/"cache.json").write_text(json.dumps(meta),encoding="utf8")
        (out/"analysis.json").write_text(json.dumps(dict(
            frames=2,input=dict(count=2,size=[4,2],type="raw",cache="develop"))),encoding="utf8")
        (out/"report.txt").write_bytes(b"report")
        proc = spawn_lease(dev,"shared")
        try:
            with self.assertRaisesRegex(ValueError,"正被其他任务使用"):
                cache_clean.clean(SimpleNamespace(out=None,root=out.parent,yes=True))
            self.assertEqual(len(list((dev/"linear").glob("*.npy"))),2)
        finally:
            stop_lease(proc)
        cache_clean.clean(SimpleNamespace(out=None,root=out.parent,yes=True))
        self.assertFalse(list((dev/"linear").glob("*.npy")))

    def test_run_outer_lease_blocks_cleaner_during_export(self):
        from scripts import timelapse as tl
        a = SimpleNamespace(source=self.cache,input="linear")
        seen = []
        def render(*args):
            with self.assertRaisesRegex(ValueError,"不能升级"):
                with cache_guard.lease(self.cache,"exclusive"):
                    pass
            seen.append(True)
        with patch.object(tl,"_render_run",side_effect=render):
            tl._run(a)
        self.assertEqual(seen,[True])
        with cache_guard.lease(self.cache,"exclusive"):
            pass


class InstallRaw(unittest.TestCase):
    sequence = b"def cache(): pass\ndef develop(): pass\ndef wb_values(): pass\n"
    plan = b"from sequence import cache\ndef measure(): pass\ndef grade(): pass\ndef response(): pass\n"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.target = Path(self.tmp.name)/"_raw_engine"
        self.hashes = {"sequence.py":hashlib.sha256(self.sequence).hexdigest(),
                       "plan.py":hashlib.sha256(self.plan).hexdigest()}
        self.payload = {"sequence.py":self.sequence,"plan.py":self.plan}

    def run_install(self,calls):
        def download(url,timeout=30):
            name = str(url).rsplit("/",1)[-1]
            calls.append(name)
            return io.BytesIO(self.payload[name])
        with patch.object(install_raw,"TARGET",self.target), \
             patch.object(install_raw,"HASHES",self.hashes), \
             patch.object(install_raw,"urlopen",side_effect=download):
            install_raw.ensure_installed()

    def test_valid_install_reused_and_tamper_forces_reinstall(self):
        calls = []
        self.run_install(calls)
        self.assertEqual(sorted(calls),["plan.py","sequence.py"])
        calls.clear()
        self.run_install(calls)
        self.assertEqual(calls,[])
        # Same-size tampering must not be reused without verification.
        seq = self.target/"sequence.py"
        data = bytearray(seq.read_bytes())
        data[0] ^= 1
        seq.write_bytes(bytes(data))
        self.run_install(calls)
        self.assertEqual(sorted(calls),["plan.py","sequence.py"])
        self.assertTrue(seq.read_bytes().startswith(b"def cache(): pass"))

    def test_missing_manifest_is_not_trusted(self):
        calls = []
        self.run_install(calls)
        (self.target/install_raw.MANIFEST).unlink()
        calls.clear()
        self.run_install(calls)
        self.assertEqual(sorted(calls),["plan.py","sequence.py"])
        self.assertTrue((self.target/install_raw.MANIFEST).is_file())

    def test_read_only_valid_install_needs_no_write_or_network(self):
        calls = []
        self.run_install(calls)
        calls.clear()
        for path in [self.target,*self.target.iterdir()]:
            path.chmod(0o555 if path.is_dir() else 0o444)
        self.addCleanup(lambda: [p.chmod(0o755 if p.is_dir() else 0o644)
                                 for p in [self.target,*self.target.iterdir()]])
        with patch.object(install_raw,"TARGET",self.target), \
             patch.object(install_raw,"HASHES",self.hashes), \
             patch.object(install_raw,"download",side_effect=AssertionError("network used")):
            install_raw.ensure_installed()
        self.assertEqual(calls,[])

    def test_install_accepts_already_converted_local_checkout(self):
        source = Path(self.tmp.name)/"checkout"/"scripts"
        source.mkdir(parents=True)
        converted = self.plan.replace(b"from sequence import",b"from .sequence import")
        (source/"sequence.py").write_bytes(self.sequence)
        (source/"plan.py").write_bytes(converted)
        with patch.object(install_raw,"TARGET",self.target):
            install_raw.install(source.parent)
        installed = (self.target/"plan.py").read_bytes()
        self.assertEqual(installed,converted)
        self.assertNotIn(b"from ..sequence import",installed)
        self.assertTrue((self.target/install_raw.MANIFEST).is_file())


class LegacyInstall(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.home = Path(self.tmp.name)
        self.source = ROOT/"scripts"/"_raw_engine"

    def copy_legacy(self,target):
        target.mkdir(parents=True)
        for name in install_raw.TRANSFORMED_HASHES:
            (target/name).write_bytes((self.source/name).read_bytes())
        return target

    def test_converted_hashes_match_known_checkout_files(self):
        for name,digest in install_raw.TRANSFORMED_HASHES.items():
            self.assertEqual(hashlib.sha256((self.source/name).read_bytes()).hexdigest(),digest)

    def test_legacy_install_without_manifest_is_reused_offline(self):
        target = self.copy_legacy(self.home/"_raw_engine")
        with patch.object(install_raw,"TARGET",target), \
             patch.dict(os.environ,{"TIMELAPSE_OFFLINE":"TRUE"}), \
             patch.object(install_raw,"urlopen",side_effect=AssertionError("network")), \
             patch.object(install_raw,"download",side_effect=AssertionError("network")):
            install_raw.ensure_installed()
        self.assertFalse((target/install_raw.MANIFEST).exists())
        for name in install_raw.TRANSFORMED_HASHES:
            self.assertEqual((target/name).read_bytes(),(self.source/name).read_bytes())

    def test_untrusted_legacy_files_are_not_used_or_overwritten_offline(self):
        for case in ("tampered","unknown","bad_init"):
            with self.subTest(case=case):
                target = self.copy_legacy(self.home/case/"_raw_engine")
                if case == "tampered":
                    data = bytearray((target/"sequence.py").read_bytes())
                    data[-1] ^= 1
                    (target/"sequence.py").write_bytes(bytes(data))
                elif case == "unknown":
                    (target/"unknown.py").write_bytes(b"raise SystemExit(1)\n")
                else:
                    (target/"__init__.py").write_text("raise SystemExit(1)\n",encoding="utf8")
                before = {p.name:p.read_bytes() for p in target.iterdir()}
                with patch.object(install_raw,"TARGET",target), \
                     patch.dict(os.environ,{"TIMELAPSE_OFFLINE":"1"}), \
                     patch.object(install_raw,"urlopen",side_effect=AssertionError("network")), \
                     patch.object(install_raw,"download",side_effect=AssertionError("network")):
                    with self.assertRaisesRegex(SystemExit,"离线"):
                        install_raw.ensure_installed()
                self.assertEqual({p.name:p.read_bytes() for p in target.iterdir()},before)
                self.assertFalse((target/install_raw.MANIFEST).exists())


class Offline(unittest.TestCase):
    def test_doctor_bootstrap_never_requires_av_or_network(self):
        import inspect
        self.assertNotIn("import av",inspect.getsource(bootstrap.prepare))
        with patch.object(sys,"argv",["timelapse.py","doctor"]), \
             patch.object(bootstrap,"find_spec",return_value=object()) as find, \
             patch.object(bootstrap.subprocess,"run",side_effect=AssertionError("ran")):
            bootstrap.prepare()
        self.assertNotIn("av",[call.args[0] for call in find.call_args_list])

    def test_diagnostic_missing_dependency_is_offline(self):
        def spec(name):
            return None if name == "rawpy" else object()
        with patch.object(sys,"argv",["timelapse.py","doctor"]), \
             patch.object(bootstrap,"find_spec",side_effect=spec), \
             patch.object(bootstrap.subprocess,"call",side_effect=AssertionError("network")):
            with self.assertRaisesRegex(SystemExit,"不会联网"):
                bootstrap.prepare()

    def test_bootstrap_offline_flag_blocks_install(self):
        def spec(name):
            return None if name == "cv2" else object()
        with patch.dict(os.environ,{"TIMELAPSE_OFFLINE":"1"}), \
             patch.object(sys,"argv",["timelapse.py","run"]), \
             patch.object(bootstrap,"find_spec",side_effect=spec), \
             patch.object(bootstrap.subprocess,"call",side_effect=AssertionError("network")):
            with self.assertRaisesRegex(SystemExit,"离线"):
                bootstrap.prepare()


if __name__ == "__main__":
    unittest.main(verbosity=2)
