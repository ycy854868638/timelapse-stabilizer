"""Read-only offline audit of a previously generated moving track."""
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from .timelapse import check_track_against_truth
else:
    from timelapse import check_track_against_truth


def audit(root):
    plan = json.loads((root/"analysis.json").read_text(encoding="utf8"))
    shifts = np.loadtxt(root/"shifts.csv",delimiter=",",skiprows=1,ndmin=2)
    if (shifts.shape != (plan["frames"],5) or not np.isfinite(shifts).all()
            or not np.array_equal(shifts[:,0],np.arange(len(shifts)))):
        raise SystemExit("轨迹行数、帧号或数值异常")
    error = check_track_against_truth(shifts[:,1:],plan.get("endpoint",{}))
    if error is None:
        raise SystemExit("无可信地景基准，无法验收")
    if error>.25:
        raise SystemExit("末帧偏差超限，禁止交付")


if __name__=="__main__":
    audit(Path(sys.argv[1]))
