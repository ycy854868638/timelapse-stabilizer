"""固定镜头的分行残差补偿。所有测量都在首帧对齐后的代理坐标系进行。"""
import cv2
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree


def _feature(gray):
    image = gray.astype(np.float32)
    detail = cv2.GaussianBlur(image, (3, 3), .6) - cv2.GaussianBlur(image, (13, 13), 2.2)
    scale = cv2.sqrt(cv2.blur(detail * detail, (17, 17)) + 2.25)
    return np.uint8(np.clip(128 + 36 * detail / scale, 0, 255))


def _tracks(seq, mid):
    # 每格最多一个角点，避免单个高反差物体主导估计。
    sample = seq[max(mid-8, 0):mid+9:2]
    ref = np.mean(sample, axis=0, dtype=np.float32).astype(np.uint8)
    h, w = ref.shape
    cell = 20
    ny, nx = h // cell, w // cell
    if min(ny, nx) < 4:
        return None
    response = cv2.cornerMinEigenVal(ref, 5)[:ny*cell, :nx*cell]
    blocks = response.reshape(ny, cell, nx, cell).transpose(0, 2, 1, 3).reshape(-1, cell**2)
    peak = blocks.argmax(1)
    y, x = np.divmod(np.arange(len(peak)), nx)
    points = np.column_stack((x*cell + peak % cell, y*cell + peak // cell)).astype(np.float32)
    inside = ((points > 14) & (points < [w-14, h-14])).all(axis=1)
    points = points[inside & (blocks.max(1) > .00065)]
    if len(points) < 60:
        return None
    offsets = []
    for img in seq:
        q, ok, err = cv2.calcOpticalFlowPyrLK(
            ref, img, points, None, winSize=(19, 19), maxLevel=1,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, .004))
        v = q - points
        valid = (ok.ravel() > 0) & (err.ravel() < 20) & (np.linalg.norm(v, axis=1) < 6)
        v[~valid] = np.nan
        offsets.append(v)
    offsets = np.stack(offsets)
    keep = np.isfinite(offsets[:, :, 0]).mean(axis=0) > .72
    return points[keep], offsets[:, keep]


def _consistent(points, offsets):
    # 与附近多条轨迹长期一致才作为静物候选。优先选择同一高度的邻居。
    _, indices = cKDTree(points / [110., 21.]).query(points / [110., 21.], k=12)
    votes = np.zeros(len(points), dtype=int)
    for neighbors in indices[:, 1:].T:
        difference = offsets - offsets[:, neighbors]
        votes += (np.sum(difference**2, axis=2) < .24**2).mean(axis=0) > .56
    return votes >= 3


def _solve(p, motion, h, w):
    # 每行的残差 = 中心位移 + 横向坐标 × 斜率。两个系数沿高度平滑变化。
    knots = np.linspace(0, h, max(4, round(h/40) + 1))
    m = len(knots)
    basis = CubicSpline(knots, np.eye(m), bc_type="natural")
    z = basis(p[:, 1])
    z[abs(z) < .001] = 0
    design = csr_matrix(np.column_stack([z, z * (p[:, 0:1] * (2/w) - 1)]))
    diff = np.diff(np.eye(m), 2, axis=0)
    penalty = np.zeros((2*m, 2*m))
    penalty[:m, :m] = .25 * (diff.T @ diff) + .002 * np.eye(m)
    penalty[m:, m:] = 2 * (diff.T @ diff) + .4 * np.eye(m)
    lo, hi = np.sort(p[:, 1])[[1, -2]]
    rows = np.arange(h+1)
    evaluate = basis(np.clip(rows, lo-16, hi+16))
    # 没有观测的远端区域逐渐退回全局变换，避免外推到大面积天空。
    taper = np.clip(1 - np.maximum(lo-rows-20, rows-hi-20)/120, 0, 1)
    result = []
    for frame in motion:
        valid = np.isfinite(frame[:, 0]).astype(float)
        b = np.nan_to_num(frame)
        weights = valid
        for threshold in (.32, .15, .12):
            transposed = design.T.multiply(weights).tocsr()
            model = np.linalg.solve((transposed @ design).toarray() + penalty, transposed @ b)
            error = np.sum((b - design @ model)**2, axis=1)
            weights = valid / (1 + error/threshold**2)
        result.append(np.stack([evaluate @ model[:m], evaluate @ model[m:]], axis=1))
    arr = np.stack(result)
    return (arr - gaussian_filter1d(arr, min(11, len(arr)/4), axis=0)) * taper[None, :, None, None]


def _holdout_mask(points, w, h):
    """按空间分块留出约五分之一角点，避免验证点集中在单一高度或一侧。"""
    cols = max(2, min(12, int(round(w/80))))
    rows = max(2, min(10, int(round(h/60))))
    bx = np.clip((points[:, 0]/w*cols).astype(int), 0, cols-1)
    by = np.clip((points[:, 1]/h*rows).astype(int), 0, rows-1)
    block = by*cols + bx
    order = np.lexsort((points[:, 1], points[:, 0], block))
    test = np.zeros(len(points), dtype=bool)
    for value in np.unique(block):
        indices = order[block[order] == value]
        test[indices[4::5]] = True
    if test.sum() < 4:
        test[order[4::5]] = True
    return test


def _point_loss(delta, eligible):
    loss = np.minimum(np.sum(delta**2, axis=2), 4.)
    out = np.full(loss.shape[1], np.nan, dtype=np.float64)
    selected = loss[:, eligible]
    if selected.size:
        for j in range(selected.shape[1]):
            column = selected[:, j]
            finite = np.isfinite(column)
            if finite.any():
                out[j] = np.mean(column[finite])
    return out[np.isfinite(out)]


def _window_metrics(delta, points, eligible, w, h):
    loss = np.minimum(np.sum(delta**2, axis=2), 4.)
    selected = loss[:, eligible]
    point = np.full(selected.shape[1], np.nan, dtype=np.float64)
    for j in range(selected.shape[1]):
        column = selected[:, j]
        finite = np.isfinite(column)
        if finite.any():
            point[j] = np.mean(column[finite])
    valid = np.isfinite(point)
    if not valid.any():
        return dict(median=np.inf, p95=np.inf, regions={}, worst_time=np.inf)
    values = np.sqrt(point[valid])
    pts = points[eligible][valid]
    regions = {}
    bx = (pts[:, 0] >= w/3).astype(int) + (pts[:, 0] >= 2*w/3).astype(int)
    by = (pts[:, 1] >= h*.5).astype(int)
    partition = by*3 + bx
    for key in range(6):
        mask = partition == key
        if mask.sum() >= 3:
            regions[key] = dict(count=int(mask.sum()),
                                median=float(np.median(values[mask])),
                                p95=float(np.percentile(values[mask], 95)))
    frame = np.full(selected.shape[0], np.nan, dtype=np.float64)
    for i in range(selected.shape[0]):
        finite = np.isfinite(selected[i])
        if finite.any():
            frame[i] = np.mean(selected[i, finite])
    usable = np.isfinite(frame)
    temporal = []
    if usable.any():
        indices = np.flatnonzero(usable)
        chunks = min(4, max(1, len(indices)//4))
        for group in np.array_split(indices, chunks):
            if len(group):
                temporal.append(float(np.sqrt(np.mean(frame[group]))))
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                regions=regions, worst_time=max(temporal) if temporal else np.inf)


def _quality_ok(after, before, baseline):
    """Typical residual, P95, every supported region and worst time all must not degrade."""
    values = (after["median"], after["p95"], after["worst_time"],
              before["median"], before["p95"], before["worst_time"],
              baseline["median"], baseline["p95"], baseline["worst_time"])
    if not all(np.isfinite(v) for v in values):
        return False
    typical = min(before["median"], baseline["median"])
    if typical < .08 or after["median"] > .85*typical:
        return False
    if after["p95"] > max(.95*before["p95"], .04):
        return False
    if after["p95"] > max(1.02*baseline["p95"], .06):
        return False
    for key, region in after["regions"].items():
        old = before["regions"].get(key)
        base = baseline["regions"].get(key)
        if old is None:
            continue
        if region["p95"] > max(.95*old["p95"], .035):
            return False
        if base is not None and region["p95"] > max(1.05*base["p95"], .05):
            return False
    if after["worst_time"] > max(.95*before["worst_time"], .04):
        return False
    if after["worst_time"] > max(1.02*baseline["worst_time"], .06):
        return False
    return True


def _edge_ok(field, limit=5., bend=.05):
    """Keep extrapolated frame edges within bounds and free of abrupt row bending."""
    if not np.isfinite(field).all():
        return False
    edge = np.stack([field[:, :, 0] - field[:, :, 1],
                     field[:, :, 0] + field[:, :, 1]])
    return abs(edge).max() <= limit and abs(np.diff(edge, axis=2)).max() <= bend


def _fit_window(seq, mid):
    h, w = seq[0].shape
    data = _tracks(seq, mid)
    if data is None or len(data[0]) < 60:
        return dict(accepted=False, reason="tracks")
    p, offsets = data
    # 验证点按空间分块留出，不参与选邻居或拟合。
    test = _holdout_mask(p, w, h)
    train, v = p[~test], offsets[:, ~test]
    keep = _consistent(train, v)
    train, v = train[keep], v[:, keep]
    if len(train) < 50 or np.ptp(train[:, 1]) < h*.16 or np.ptp(train[:, 0]) < w*.36:
        return dict(accepted=False, reason="geometry")
    model = _solve(train, v, h, w)
    # 排除几何突变和只剩全局平移的情况。
    if not _edge_ok(model):
        return dict(accepted=False, reason="edge")
    if np.max(np.std(np.diff(model[:, :, 0], axis=0), axis=0)) < .06:
        return dict(accepted=False, reason="flat")
    pts = p[test]
    ys = pts[:, 1].astype(int)
    prediction = model[:, ys, 0] + model[:, ys, 1] * (2*pts[None, :, :1]/w - 1)
    actual = np.diff(offsets[:, test], axis=0)
    eligible = np.isfinite(actual[:, :, 0]).mean(axis=0) >= .65
    if eligible.sum() < 12:
        return dict(accepted=False, reason="eligible")
    # 必须优于单一平移，避免把整幅一致的运动当作分行形变。
    shift = np.nanmedian(np.diff(v, axis=0), axis=1, keepdims=True)
    baseline_delta = actual - np.nan_to_num(shift)
    before_m = _window_metrics(actual, pts, eligible, w, h)
    baseline_m = _window_metrics(baseline_delta, pts, eligible, w, h)
    see = np.diff(prediction, axis=0)
    chosen = None
    last_after = None
    for gain in (1., .7, .4, .2):
        residual = actual - gain*see
        after_m = _window_metrics(residual, pts, eligible, w, h)
        last_after = after_m
        if _quality_ok(after_m, before_m, baseline_m):
            chosen = (gain, after_m)
            break
    if chosen is None:
        return dict(accepted=False, reason="validation",
                    before=before_m["median"], after=last_after["median"])
    gain, after_m = chosen
    return dict(accepted=True, field=model*gain,
                before=float(before_m["median"]), after=float(after_m["median"]),
                gain=gain, points=pts, actual=actual, eligible=eligible,
                baseline_delta=baseline_delta, before_metrics=before_m,
                after_metrics=after_m, baseline_metrics=baseline_m)


def _window(seq, mid):
    result = _fit_window(seq, mid)
    if not result["accepted"]:
        return None
    return result["field"], result["before"], result["after"]


class RowStabilizer:
    """滑动窗口内测量并验证，窗口重叠处线性混合。未通过的窗口贡献零修正。"""
    def __init__(self, count):
        self.count = count
        self.step = min(36, max(8, count//3))
        self.center = 0
        self.start = 0
        self.frames = []
        self.path = None
        self.checks = []
        self.blend_check = None
        self._contributions = []
        self.height = 0

    def add(self, gray, affine=None):
        if self.count < 12:
            return
        h, w = gray.shape
        if self.path is None:
            self.width = w
            self.height = h
            self.path = np.zeros((self.count, h+1, 2, 2), np.float32)
        if affine is not None:
            gray = cv2.warpAffine(gray, affine, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
        self.frames.append(_feature(gray))
        end = self.start + len(self.frames)
        while self.center - self.step < end and (end == self.count or end > self.center + self.step):
            # 尾端不足一个窗口的部分复用最后一个有效中心的权重。
            last = end == self.count and end - self.center < 8
            mid = min(self.center, end-1) - self.start
            result = _fit_window(self.frames, mid) if len(self.frames) >= 8 else dict(accepted=False, reason="short")
            record = dict(start=self.start, end=end, accepted=bool(result.get("accepted")))
            if result.get("accepted"):
                field = result["field"]
                weight = 1 - abs(np.arange(self.start, end)-self.center)/self.step
                if last:
                    weight[self.center-self.start:] = 1
                contribution = dict(start=self.start, end=end, field=field,
                                    weight=weight.astype(np.float32),
                                    points=result["points"], actual=result["actual"],
                                    eligible=result["eligible"],
                                    before=result["before_metrics"],
                                    baseline_delta=result["baseline_delta"],
                                    baseline=result["baseline_metrics"],
                                    check=len(self.checks))
                self._contributions.append(contribution)
                record.update(before_px=round(result["before"], 4),
                              after_px=round(result["after"], 4),
                              gain=round(result["gain"], 3),
                              p95_before_px=round(result["before_metrics"]["p95"], 4),
                              p95_after_px=round(result["after_metrics"]["p95"], 4),
                              regions={
                                  str(key): dict(
                                      count=region["count"],
                                      before_p95_px=round(result["before_metrics"]["regions"][key]["p95"], 4),
                                      after_p95_px=round(region["p95"], 4),
                                      baseline_p95_px=round(result["baseline_metrics"]["regions"][key]["p95"], 4))
                                  for key, region in result["after_metrics"]["regions"].items()
                                  if key in result["before_metrics"]["regions"]
                                  and key in result["baseline_metrics"]["regions"]})
            elif result.get("reason"):
                record["reason"] = result["reason"]
            self.checks.append(record)
            if last:
                self._finalize_blend()
                self.frames.clear()
                break
            self.center += self.step
            first = self.center - self.step
            self.frames = self.frames[first-self.start:]
            self.start = first

    def _build_path(self, gains):
        path = np.zeros_like(self.path)
        for contribution, gain in zip(self._contributions, gains):
            if gain <= 0:
                continue
            weight = contribution["weight"]*gain
            path[contribution["start"]:contribution["end"]] += (
                contribution["field"] * weight[:, None, None, None])
        return path

    def _validate_blend(self, path, gains):
        after = []
        passed = []
        pooled_after, pooled_before, pooled_base = [], [], []
        for contribution, gain in zip(self._contributions, gains):
            if gain <= 0:
                after.append(None)
                passed.append(False)
                continue
            pts = contribution["points"]
            ys = pts[:, 1].astype(int)
            xnorm = 2*pts[:, :1]/self.width - 1
            frames = path[contribution["start"]:contribution["end"]]
            prediction = frames[:, ys, 0] + frames[:, ys, 1]*xnorm[None, :, :]
            residual = contribution["actual"] - np.diff(prediction, axis=0)
            metrics = _window_metrics(residual, pts, contribution["eligible"],
                                      self.width, self.height)
            ok = _quality_ok(metrics, contribution["before"], contribution["baseline"])
            after.append(metrics)
            passed.append(ok)
            pooled_after.append(_point_loss(residual, contribution["eligible"]))
            pooled_before.append(_point_loss(contribution["actual"], contribution["eligible"]))
            pooled_base.append(_point_loss(contribution["baseline_delta"], contribution["eligible"]))
        edge_ok = _edge_ok(path, limit=5.2, bend=.06)
        if not pooled_after:
            return after, passed, False, edge_ok
        def summarize(parts):
            values = np.concatenate(parts) if parts else np.array([])
            values = values[np.isfinite(values)]
            if not len(values):
                return np.inf, np.inf
            return float(np.sqrt(np.median(values))), float(np.sqrt(np.percentile(values, 95)))
        a_med, a_p95 = summarize(pooled_after)
        b_med, b_p95 = summarize(pooled_before)
        k_med, k_p95 = summarize(pooled_base)
        pooled_ok = (min(b_med, k_med) >= .08 and a_med <= .85*min(b_med, k_med) and
                     a_p95 <= max(.95*b_p95, .04) and a_p95 <= max(1.02*k_p95, .06))
        self._last_blend = dict(median_before=round(b_med, 4), median_after=round(a_med, 4),
                                p95_before=round(b_p95, 4), p95_after=round(a_p95, 4),
                                edge_ok=bool(edge_ok), pooled_ok=bool(pooled_ok))
        return after, passed, pooled_ok, edge_ok

    def _finalize_blend(self):
        """Re-evaluate held-out points after overlap blending; attenuate or drop bad windows."""
        if not self._contributions:
            self.blend_check = dict(accepted=False, gain=0., reason="no_accepted_windows")
            self._last_blend = {}
            return
        gains = [1.]*len(self._contributions)
        accepted = False
        path = self._build_path(gains)
        edge_ok = pooled_ok = False
        after = passed = None
        for _ in range(len(self._contributions) + 1):
            path = self._build_path(gains)
            after, passed, pooled_ok, edge_ok = self._validate_blend(path, gains)
            failing = [i for i, ok in enumerate(passed) if not ok and gains[i] > 0]
            if failing:
                for i in failing:
                    gains[i] = 0.
                continue
            if pooled_ok and edge_ok and any(g > 0 for g in gains):
                accepted = True
                break
            base = list(gains)
            found = False
            for level in (.75, .5, .25):
                trial = [g*level for g in base]
                trial_path = self._build_path(trial)
                trail_after, trail_passed, trail_pool, trail_edge = self._validate_blend(trial_path, trial)
                if trail_edge and trail_pool and all(ok or g <= 0 for ok, g in zip(trail_passed, trial)):
                    gains, path, after, passed = trial, trial_path, trail_after, trail_passed
                    edge_ok, pooled_ok = trail_edge, trail_pool
                    found = accepted = True
                    break
            if found:
                break
            break
        if not accepted:
            gains = [0.]*len(self._contributions)
            path = self._build_path(gains)
            after, passed, pooled_ok, edge_ok = self._validate_blend(path, gains)
        self.path[:] = path
        for i, contribution in enumerate(self._contributions):
            record = self.checks[contribution["check"]]
            record["pre_accepted"] = bool(record.get("accepted"))
            record["blend_gain"] = round(float(gains[i]), 3)
            record["blend_accepted"] = bool(gains[i] > 0 and accepted and passed[i])
            record["accepted"] = record["blend_accepted"]
            if gains[i] > 0 and after[i] is not None:
                record["blend_after_px"] = round(float(after[i]["median"]), 4)
            if not record["accepted"]:
                record["reason"] = "blend" if record.get("pre_accepted") else record.get("reason", "validation")
        summary = dict(self._last_blend)
        summary.update(accepted=bool(accepted), gain=round(max(gains) if gains else 0., 3))
        self.blend_check = summary

    @property
    def active(self):
        return any(item["accepted"] for item in self.checks)

    def warp(self, full, matrix, crop, width, height, index):
        # 坐标先从输出反投影到首帧代理，再合并分行修正和全局变换。只重采样一次。
        field = self.path[index]
        ratio = self.width / full.shape[1]
        sy = crop[1, 1]
        sx = crop[0, 0]
        y = np.arange(height, dtype=np.float32)
        pos = np.clip((y*sy + crop[1, 2])*ratio, 0, len(field)-1.001)
        row = pos.astype(int)
        coeff = field[row] + (field[row+1]-field[row]) * (pos-row)[:, None, None]
        transform = matrix[:, :2] / [sx, sy] / ratio
        shift = (coeff[:, 0] + coeff[:, 1]*(2*crop[0, 2]/full.shape[1]-1)) @ transform.T
        slope = coeff[:, 1] @ transform.T * (2*sx/full.shape[1])
        origin = matrix[:, 2] + y[:, None]*matrix[:, 1] + shift
        slope += matrix[:, 0]
        right = origin + (width-1)*slope
        if (np.minimum(origin, right).min() < 2 or
                (np.maximum(origin, right) >= np.array(full.shape[1::-1])-2).any()):
            raise ValueError("分行修正超出安全画幅，请增加裁切或使用 --no-row-stabilize")
        x = np.arange(width, dtype=np.float32)
        maps = [slope[:, j:j+1].astype('f') * x + origin[:, j:j+1].astype('f') for j in (0, 1)]
        return cv2.remap(full, maps[0], maps[1], cv2.INTER_CUBIC)
