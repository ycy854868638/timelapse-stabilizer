"""Install the two RAW modules from a trusted local raw-timelapse checkout."""
import argparse
from pathlib import Path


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
    target = Path(__file__).resolve().parent / "_raw_engine"
    target.mkdir(exist_ok=True)
    for name, code in (("sequence.py", seq), ("plan.py", plan),
                       ("__init__.py", '"""Local dependency from RobertYang145635/raw-timelapse."""\n')):
        (target / name).write_text(code, encoding="utf-8", newline="\n")
    print(f"已安装本地显影和调色模块 {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    install(parser.parse_args().checkout)
