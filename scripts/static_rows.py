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


def _window(seq, mid):
    h, w = seq[0].shape
    data = _tracks(seq, mid)
    if data is None or len(data[0]) < 60:
        return None
    p, offsets = data
    # 验证点不参与选邻居或拟合。
    test = np.zeros(len(p), dtype=bool)
    test[np.argsort(p[:, 1], kind="stable")[4::5]] = True
    train, v = p[~test], offsets[:, ~test]
    keep = _consistent(train, v)
    train, v = train[keep], v[:, keep]
    if len(train) < 50 or np.ptp(train[:, 1]) < h*.16 or np.ptp(train[:, 0]) < w*.36:
        return None
    model = _solve(train, v, h, w)
    # 排除几何突变和只剩全局平移的情况。
    edge = np.stack([model[:, :, 0] - model[:, :, 1], model[:, :, 0] + model[:, :, 1]])
    if not np.isfinite(edge).all() or abs(edge).max() > 5 or abs(np.diff(edge, axis=2)).max() > .05:
        return None
    if np.max(np.std(np.diff(model[:, :, 0], axis=0), axis=0)) < .06:
        return None
    pts = p[test]
    ys = pts[:, 1].astype(int)
    prediction = model[:, ys, 0] + model[:, ys, 1] * (2*pts[None, :, :1]/w - 1)
    actual = np.diff(offsets[:, test], axis=0)
    residual = actual - np.diff(prediction, axis=0)
    # 验证跨区域收益，拒绝仅优化单个移动物体的方案。
    def score(delta):
        loss = np.minimum(np.sum(delta**2, axis=2), 4.)
        return np.sqrt(np.nanmedian(np.nanmean(loss[:, eligible], axis=0)))
    eligible = np.isfinite(actual[:, :, 0]).mean(axis=0) >= .65
    if eligible.sum() < 12:
        return None
    before, after = score(actual), score(residual)
    # 必须优于单一平移，避免把整幅一致的运动当作分行形变。
    shift = np.nanmedian(np.diff(v, axis=0), axis=1, keepdims=True)
    baseline = score(actual - np.nan_to_num(shift))
    if before < .08 or baseline < .08 or after > .85 * min(before, baseline):
        return None
    return model, float(before), float(after)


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

    def add(self, gray, affine=None):
        if self.count < 12:
            return
        h, w = gray.shape
        if self.path is None:
            self.width = w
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
            result = _window(self.frames, mid) if len(self.frames) >= 8 else None
            record = dict(start=self.start, end=end, accepted=result is not None)
            if result is not None:
                field, before, after = result
                weight = 1 - abs(np.arange(self.start, end)-self.center)/self.step
                if last:
                    weight[self.center-self.start:] = 1
                self.path[self.start:end] += field * weight[:, None, None, None]
                record.update(before_px=round(before, 4), after_px=round(after, 4))
            self.checks.append(record)
            if last:
                self.frames.clear()
                break
            self.center += self.step
            first = self.center - self.step
            self.frames = self.frames[first-self.start:]
            self.start = first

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
