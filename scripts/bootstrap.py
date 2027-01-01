"""Prepare a private environment before importing image libraries."""
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".runtime"
PYTHON = RUNTIME / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def prepare():
    diagnostic = sys.argv[1:2] == ["doctor"]
    video = sys.argv[1:2] == ["deblow"]
    required = ["cv2", "numpy", "scipy", "PIL", "imageio_ffmpeg", "rawpy"]
    if video:
        required.append("av")
    if all(find_spec(name) for name in required):
        return
    missing = [name for name in required if not find_spec(name)]
    if diagnostic:
        raise SystemExit("doctor 缺少运行依赖 " + ", ".join(missing) +
                         "；诊断模式不会联网安装或创建环境。")
    offline = os.environ.get("TIMELAPSE_OFFLINE","").strip().lower() in ("1","true","yes","on")
    if offline or not os.access(ROOT,os.W_OK):
        raise SystemExit("缺少运行依赖 " + ", ".join(missing) +
                         "；离线或只读安装目录不会联网创建环境或安装依赖。")

    managed = Path(sys.prefix).resolve() == RUNTIME.resolve()
    if not managed:
        if not PYTHON.is_file():
            print("正在建立独立 Python 环境…", file=sys.stderr)
            try:
                import venv
                venv.create(RUNTIME, with_pip=True)
            except (ImportError, OSError, subprocess.SubprocessError) as exc:
                raise SystemExit(f"请改用 start.cmd 或 start.sh 创建环境：{exc}") from exc
        raise SystemExit(subprocess.call([str(PYTHON), str(ROOT / "scripts/timelapse.py"), *sys.argv[1:]]))

    command = [sys.executable, "-m", "pip"]
    if not find_spec("pip"):
        subprocess.run([sys.executable, "-m", "ensurepip"], check=True, stdout=sys.stderr)
    command.extend(["install", "--disable-pip-version-check", "--only-binary=:all:",
                    "-r", str(ROOT / "requirements-raw.txt")])
    if video:
        command.extend(["-r", str(ROOT / "requirements-video.txt")])
    if sys.version_info[:2] == (3, 12) and sys.platform == "win32" and sys.maxsize > 2**32:
        import platform
        if platform.machine().lower() == "amd64":
            command.extend(["-c", str(ROOT / "constraints-win64.txt")])
    if subprocess.call(command, stdout=sys.stderr):
        raise SystemExit("依赖安装失败，请检查 PyPI 连接和目录写权限，使用 Python 3.12 重试。")
    from importlib import invalidate_caches
    invalidate_caches()
    if not all(find_spec(name) for name in required):
        raise SystemExit("依赖安装后仍不可用，请检查环境。")
