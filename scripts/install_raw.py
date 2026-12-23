"""Install pinned RAW modules on demand or import a trusted local checkout."""
import argparse
import hashlib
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
TARGET = Path(__file__).resolve().parent / "_raw_engine"


def download(name):
    for attempt in range(2):
        try:
            with urlopen(f"{BASE}/{name}", timeout=30) as response:
                return response.read(2**20)
        except (OSError, HTTPException):
            if attempt:
                raise
            print(f"{name} 下载中断，正在重试…", file=sys.stderr)


def ensure_installed():
    if all((TARGET / name).is_file() for name in (*HASHES, "__init__.py")):
        return
    print("正在下载并校验 raw-timelapse 显影模块…", file=sys.stderr)
    try:
        with TemporaryDirectory(dir=TARGET.parent) as folder:
            source = Path(folder)
            for name, digest in HASHES.items():
                data = download(name)
                if hashlib.sha256(data).hexdigest() != digest:
                    raise ValueError(f"{name} SHA-256 校验失败")
                (source / name).write_bytes(data)
            install(source)
    except (OSError, ValueError, HTTPException) as exc:
        raise SystemExit(f"RAW 模块安装失败：{exc}。检查网络和目录写权限后重试，"
                         "或运行 python scripts/install_raw.py 本地仓库路径") from exc


def install(root):
    scripts = next((p for p in (root / "skills/raw-timelapse/scripts", root / "scripts", root)
                    if (p / "sequence.py").is_file() and (p / "plan.py").is_file()), None)
    if scripts is None:
        raise SystemExit("请指定 raw-timelapse 仓库或技能目录")
    seq = (scripts / "sequence.py").read_text(encoding="utf-8-sig")
    plan = (scripts / "plan.py").read_text(encoding="utf-8-sig")
    if not (all(key in seq for key in ("def cache(", "def develop(", "def wb_values("))
            and all(key in plan for key in ("from sequence import", "def measure(", "def grade(", "def response("))):
        raise SystemExit("该版本的显影或调色接口不兼容，请检查上游版本")
    # Keep imports private and leave OpenCV threading to the host application.
    seq = seq.replace("cv2.setNumThreads(2)", "").replace('os.environ.setdefault("OMP_NUM_THREADS", "2")', '')
    plan = plan.replace("from sequence import", "from .sequence import")
    with TemporaryDirectory(dir=TARGET.parent) as folder:
        staged = Path(folder) / "_raw_engine"
        staged.mkdir()
        for name, code in (("sequence.py", seq), ("plan.py", plan),
                           ("__init__.py", '"""Local dependency from RobertYang145635/raw-timelapse."""\n')):
            compile(code, name, "exec")
            (staged / name).write_bytes(code.encode("utf-8"))
        try:
            staged.rename(TARGET)
        except OSError:
            if not TARGET.is_dir():
                raise
            # Repair partial installs and support explicit local updates.
            for name in (*HASHES, "__init__.py"):
                (staged / name).replace(TARGET / name)
    print(f"已安装显影和调色模块 {TARGET}", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, nargs="?")
    checkout = parser.parse_args().checkout
    if checkout:
        install(checkout)
    else:
        ensure_installed()
