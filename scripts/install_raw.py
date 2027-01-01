"""Install pinned RAW modules on demand or import a trusted local checkout."""
import argparse
import hashlib
import json
import os
import stat
import sys
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

REVISION = "49f5f5507f1317c10e6c6632f6affb419622809b"
BASE = f"https://raw.githubusercontent.com/RobertYang145635/raw-timelapse/{REVISION}/skills/raw-timelapse/scripts"
HASHES = {
    "sequence.py": "fa6f9533e1cd4c160db234b63c1121aa88473dafe3902958564130d691204a0e",
    "plan.py": "37661456a528cce8b4294b9e0210d7ca29cfff4375f2dd35fd73b4ee1309cf56",
}
# Hashes of the already converted checkout files. Legacy installs made before
# manifests existed may be reused offline only when both converted files are
# byte-for-byte identical to this pinned version.
TRANSFORMED_HASHES = {
    "sequence.py": "4aba5011071cc9c38659d3f5579887d46cee970b169411278dba5a6d333c3c17",
    "plan.py": "cc597e22b46c4a3fac932cefa21aa34ce055f49c5b4723fd2164f0c279899226",
}
INIT_SOURCE = '"""Local dependency from RobertYang145635/raw-timelapse."""\n'
INIT_HASH = "1465d49467ba55e14d7543a307e69d5d66179368c8253a3a981be0ca49a68ebb"
TARGET = Path(__file__).resolve().parent / "_raw_engine"
MANIFEST = ".installed.json"


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _offline():
    return os.environ.get("TIMELAPSE_OFFLINE","").strip().lower() in ("1","true","yes","on")


def _trusted_file(path,digest):
    try:
        st = path.lstat()
        if (stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode)
                or st.st_nlink != 1):
            return False
        return _sha256(path.read_bytes()) == digest
    except OSError:
        return False


def _legacy_valid():
    """Accept a pre-manifest install only when it is exactly the known build."""
    try:
        if TARGET.is_symlink() or not TARGET.is_dir():
            return False
        entries = list(TARGET.iterdir())
        allowed = {*TRANSFORMED_HASHES,"__init__.py","__pycache__"}
        if any(entry.name not in allowed for entry in entries):
            return False
        for entry in entries:
            if entry.name == "__pycache__":
                st = entry.lstat()
                if (stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode)
                        or getattr(st,"st_file_attributes",0)&getattr(
                            stat,"FILE_ATTRIBUTE_REPARSE_POINT",0)):
                    return False
        if not all((TARGET/name).is_file() for name in TRANSFORMED_HASHES):
            return False
        if not all(_trusted_file(TARGET/name,TRANSFORMED_HASHES[name])
                   for name in TRANSFORMED_HASHES):
            return False
        init = TARGET/"__init__.py"
        if init.exists() or init.is_symlink():
            return _trusted_file(init,INIT_HASH)
        return True
    except OSError:
        return False


def _installed_valid():
    if TARGET.is_symlink() or not TARGET.is_dir():
        return False
    manifest = TARGET/MANIFEST
    if manifest.is_symlink():
        return False
    if not manifest.exists():
        return _legacy_valid()
    names = (*HASHES,"__init__.py")
    if not manifest.is_file() or not all(
            not (TARGET/name).is_symlink() and (TARGET/name).is_file() for name in names):
        return False
    try:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if not isinstance(record,dict) or record.get("schema") != 1:
            return False
        revision = record.get("revision")
        if revision == REVISION:
            if record.get("source_hashes") != HASHES:
                return False
        elif revision != "local":
            return False
        files = record.get("files")
        if not isinstance(files,dict) or set(files) != set(names):
            return False
        return all(isinstance(files[name],str) and
                   _sha256((TARGET/name).read_bytes()) == files[name] for name in names)
    except (OSError,ValueError,TypeError):
        return False


def _transformed(scripts):
    seq = (scripts / "sequence.py").read_text(encoding="utf-8-sig")
    plan = (scripts / "plan.py").read_text(encoding="utf-8-sig")
    if not (all(key in seq for key in ("def cache(", "def develop(", "def wb_values("))
            and all(key in plan for key in ("def measure(", "def grade(", "def response("))
            and any(key in plan for key in ("from sequence import", "from .sequence import"))):
        raise SystemExit("该版本的显影或调色接口不兼容，请检查上游版本")
    # Keep imports private and leave OpenCV threading to the host application.
    seq = seq.replace("cv2.setNumThreads(2)", "").replace('os.environ.setdefault("OMP_NUM_THREADS", "2")', '')
    plan = plan.replace("from sequence import", "from .sequence import")
    return seq,plan


def _install_scripts(scripts,source_hashes=None,revision=None):
    seq,plan = _transformed(scripts)
    files = {"sequence.py":seq.encode("utf-8"),"plan.py":plan.encode("utf-8"),
             "__init__.py":INIT_SOURCE.encode("utf-8")}
    for name,code in ((k,v.decode("utf-8")) for k,v in files.items()):
        compile(code, name, "exec")
    record = dict(schema=1,revision=revision or "local",
                  source_hashes=source_hashes or {},files={k:_sha256(v) for k,v in files.items()})
    with TemporaryDirectory(dir=TARGET.parent) as folder:
        staged = Path(folder) / "_raw_engine"
        staged.mkdir()
        for name,data in files.items():
            (staged/name).write_bytes(data)
        (staged/MANIFEST).write_text(json.dumps(record,sort_keys=True,indent=2),encoding="utf-8")
        try:
            staged.rename(TARGET)
        except OSError:
            if not TARGET.is_dir():
                raise
            # Repair partial installs and support explicit local updates.
            for name in (*HASHES, "__init__.py", MANIFEST):
                (staged / name).replace(TARGET / name)
    print(f"已安装显影和调色模块 {TARGET}", file=sys.stderr)


def download(name):
    if _offline():
        raise ValueError("TIMELAPSE_OFFLINE 已启用，禁止联网下载")
    for attempt in range(2):
        try:
            with urlopen(f"{BASE}/{name}", timeout=30) as response:
                return response.read(2**20)
        except (OSError, HTTPException):
            if attempt:
                raise
            print(f"{name} 下载中断，正在重试…", file=sys.stderr)


def ensure_installed():
    if _installed_valid():
        return
    if _offline():
        raise SystemExit("缺少可信的 RAW 显影模块；TIMELAPSE_OFFLINE 已启用，离线模式不会联网下载或覆盖。"
                         "请运行 python scripts/install_raw.py 本地仓库路径")
    print("正在校验并安装 raw-timelapse 显影模块…", file=sys.stderr)
    try:
        with TemporaryDirectory(dir=TARGET.parent) as folder:
            source = Path(folder)
            for name, digest in HASHES.items():
                data = download(name)
                if _sha256(data) != digest:
                    raise ValueError(f"{name} SHA-256 校验失败")
                (source / name).write_bytes(data)
            _install_scripts(source,dict(HASHES),REVISION)
    except (OSError, ValueError, HTTPException) as exc:
        raise SystemExit(f"RAW 模块安装失败：{exc}。检查网络和目录写权限后重试，"
                         "或运行 python scripts/install_raw.py 本地仓库路径") from exc


def install(root):
    scripts = next((p for p in (root / "skills/raw-timelapse/scripts", root / "scripts", root)
                    if (p / "sequence.py").is_file() and (p / "plan.py").is_file()), None)
    if scripts is None:
        raise SystemExit("请指定 raw-timelapse 仓库或技能目录")
    _install_scripts(scripts,revision="local")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, nargs="?")
    checkout = parser.parse_args().checkout
    if checkout:
        install(checkout)
    else:
        ensure_installed()
