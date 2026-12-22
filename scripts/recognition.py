"""多段采样判断画面运动。仅使用图像，不推断拍摄设备或真实飞行路径。"""
import math

import cv2
import numpy as np


def _gray(path):
    if hasattr(path, "proxy"):
        img = cv2.cvtColor(path.proxy(960), cv2.COLOR_BGR2GRAY)
        h, w = img.shape
        return cv2.resize(img, (960, round(h*960/w)), interpolation=cv2.INTER_LINEAR)
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_4)
    if img is None:
        raise ValueError(f"无法解码 {path}")
    h, w = img.shape
    return cv2.resize(img, (960, round(h*960/w)), interpolation=cv2.INTER_LINEAR)


def _region(frames):
    # 取多个时间点反复具有角点的水平带，减轻水纹和流云造成的误判。
    scores = []
    for frame in frames:
        response = cv2.cornerMinEigenVal(frame, 5)
        scores.append(cv2.resize((response > max(0.00006, response.max()*0.003)).astype(
            np.float32), (12, 16), interpolation=cv2.INTER_AREA))
    texture = np.percentile(scores, 25, axis=0)[:, 1:-1].mean(axis=1)
    active = np.where(texture > max(0.01, 0.18*texture.max()))[0]
    if not len(active):
        return [0.06, 0.35, 0.94, 0.88]
    start = float(np.clip(active[0]/16, 0.12, 0.64))
    end = float(np.clip((active[-1]+1)/16, start+0.25, 0.90))
    return [0.07, start, 0.93, end]


def _pair(a, b, roi):
    h, w = a.shape
    x, y, u, v = np.rint(np.array(roi)*[w,h,w,h]).astype(int)
    mask = np.zeros_like(a)
    mask[y:v,x:u] = 255
    pts = cv2.goodFeaturesToTrack(a, 1000, 0.004, 9, mask=mask, blockSize=5)
    if pts is None or len(pts) < 24:
        return None
    kw = dict(winSize=(25,25), maxLevel=4)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **kw)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **kw)
    valid = (ok & rev).ravel().astype(bool) & (np.linalg.norm(back.reshape(-1,2)-pts.reshape(-1,2), axis=1) < 1)
    p, q = pts.reshape(-1,2)[valid], q.reshape(-1,2)[valid]
    if len(p) < 24:
        return None
    A, good = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC,
                                          ransacReprojThreshold=2.0, confidence=0.995)
    if A is None or not np.isfinite(A).all():
        return None
    inliers = p[good.ravel() > 0]
    if len(inliers) < 18 or np.ptp(inliers[:,0]) < (u-x)*0.22:
        return None
    err = np.linalg.norm(p@A[:,:2].T+A[:,2]-q, axis=1)
    return np.vstack([A, [0.,0.,1.]]), len(inliers)/len(pts), float(np.median(err))


def _classify(path, center):
    from scipy.ndimage import median_filter
    scales = np.hypot(path[:,0,0], path[:,1,0])
    angles = np.unwrap(np.arctan2(path[:,1,0], path[:,0,0]))
    xy = path[:,:2] @ center - center[:2]
    # 平移、转角和缩放统一成 1920 宽画面上的等效位移，三点中值压孤立跳动。
    curve = np.column_stack((2*xy, 960*angles, 960*np.log(scales)))
    smooth = median_filter(curve, size=(3,1), mode="nearest")
    span = np.ptp(smooth, axis=0)
    drift = float(np.linalg.norm(span))
    jitter = float(np.median(np.linalg.norm(curve-smooth, axis=1)))
    travel = float(np.linalg.norm(np.diff(smooth,axis=0),axis=1).sum())
    # 允许中途换向，首末相同的往返镜头也要计入运动。
    if drift >= max(20, 6*jitter) and travel < drift*5:
        mode = "moving"
        if span[2] > 960*math.radians(6):
            kind = "大幅转向 / 环绕特征"
        elif span[3] > 960*math.log(1.045):
            kind = "推近 / 拉远特征"
        elif span[0] > 1.5*span[1]:
            kind = "横向移动"
        elif span[1] > 1.5*span[0]:
            kind = "纵向移动"
        else:
            kind = "复合移动"
    elif drift <= 6 and jitter <= 4 and np.linalg.norm(np.ptp(curve,axis=0)) <= 14:
        mode, kind = "static", "近似固定"
    else:
        mode, kind = "uncertain", "轻微漂移或不规则运动"
    return dict(mode=mode, kind=kind, span_px=round(drift,2), jitter_px=round(jitter,2),
                rotation_span_deg=round(math.degrees(span[2]/960),2),
                scale_ratio=round(math.exp(span[3]/960),4))


def inspect_motion(files, roi=None):
    n = len(files)
    idx = np.rint(np.linspace(0,n-1,min(33,n))).astype(int)
    if n > 2*len(idx):
        # 避免按固定周期采样与往复运动同步。
        idx[1:-1:3] += 1
    frames = [_gray(files[i]) for i in idx]
    if any(g.shape != frames[0].shape for g in frames):
        raise ValueError("抽样帧宽高比不一致，请先分段")
    roi = list(roi) if roi is not None else _region(frames)
    result = dict(mode="uncertain", kind="跟踪依据不足", frames=n, samples=len(idx), sample_indices=idx.tolist(), roi=roi)
    if n < 8:
        return dict(result, kind="少于 8 帧")
    pairs = [_pair(a,b,roi) for a,b in zip(frames,frames[1:])]
    # 对长间隔匹配失败的区段二分补测，不能用零位移填补断点。
    for k, pair in enumerate(pairs):
        if pair is not None or idx[k+1]-idx[k] < 2:
            continue
        mid = _gray(files[(idx[k]+idx[k+1])//2])
        left, right = _pair(frames[k],mid,roi), _pair(mid,frames[k+1],roi)
        if left and right:
            pairs[k] = (right[0]@left[0], min(left[1],right[1]), max(left[2],right[2]))
    result["tracked"] = sum(p is not None for p in pairs)
    if not all(pairs):
        return result
    ratio = float(np.median([p[1] for p in pairs]))
    residual = float(np.median([p[2] for p in pairs]))
    result.update(inlier_ratio=round(ratio,3), residual_px=round(2*residual,3))
    if ratio < 0.08 or min(p[1] for p in pairs) < 0.025:
        return result
    path = [np.eye(3)]
    for M, _, _ in pairs:
        if not 0.65 < np.linalg.det(M[:2,:2]) < 1.55:
            return dict(result, kind="相邻抽样帧缩放异常")
        path.append(M@path[-1])
    h,w = frames[0].shape
    result.update(_classify(np.asarray(path), np.array([(w-1)/2,(h-1)/2,1.])))
    if result["mode"] == "static" and (ratio < 0.45 or residual > 1.5):
        result.update(mode="uncertain", kind="背景一致性不足")
    return result

def check_comparison(path, roi, expected):
    """从编码后的上下栏独立重测。样本不足时不给虚假的零抖动。"""
    from scipy.ndimage import gaussian_filter1d

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"status": "无法解码对比片"}
    x, y, u, v = np.rint(np.array(roi) * [1920, 1080, 1920, 1080]).astype(int)
    # 排除标题和分隔线，避免把固定字幕当作地物。
    y, v = max(y, 100), min(v, 1078)
    if min(u-x, v-y) < 32:
        cap.release()
        return {"status": "评估区域过小"}
    levels = np.arange(256, dtype=np.float32)/255
    lut = np.where(levels <= 0.04045, levels/12.92, ((levels+0.055)/1.055)**2.4)
    prev = [None, None]
    steps = [[], []]
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[:2] != (2160, 1920):
                return {"status": "对比片尺寸异常"}
            for k, panel in enumerate(np.vsplit(frame, 2)):
                g = cv2.cvtColor(panel[y:v, x:u], cv2.COLOR_BGR2GRAY)
                light = cv2.blur(cv2.LUT(g, lut), (27, 27))
                if count:
                    old, old_light = prev[k]
                    p = cv2.goodFeaturesToTrack(old, 700, 0.007, 15, blockSize=5)
                    sample = [np.nan]*3
                    if p is not None:
                        q, ok, err = cv2.calcOpticalFlowPyrLK(
                            old, g, p, None, winSize=(25,25), maxLevel=3)
                        keep = (ok[:,0] > 0) & (err[:,0] < 28)
                        if keep.sum() >= 40:
                            p, q = p[keep], q[keep]
                            a = cv2.remap(old_light, p, None, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REFLECT)
                            b = cv2.remap(light, q, None, cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REFLECT)
                            sample = [*np.median(q[:,0]-p[:,0], axis=0),
                                      np.median(np.log2((b+0.0001)/(a+0.0001)))]
                    steps[k].append(sample)
                prev[k] = g, light
            count += 1
    finally:
        cap.release()
    result = dict(frames=count)
    if count != expected:
        return dict(result, status="帧数异常")
    if count < 12:
        return dict(result, status="片段过短，仅检查帧数")
    z = np.asarray(steps, dtype=float)
    valid = np.isfinite(z).all(axis=(0,2))
    result["coverage"] = round(float(valid.mean()), 3)
    if valid.mean() < 0.9:
        return dict(result, status="跟踪不足，需人工复核")
    indices = np.arange(count-1)
    for name, values in zip(("raw", "processed"), z):
        for col in values.T:
            col[~valid] = np.interp(indices[~valid], indices[valid], col[valid])
        motion = values[:,:2] - gaussian_filter1d(values[:,:2], 12, axis=0)
        light = values[:,2] - gaussian_filter1d(values[:,2], 5)
        result[name] = dict(jitter_px=round(float(np.linalg.norm(motion[valid].std(axis=0))), 4),
                            flicker_ev=round(float(light[valid].std()), 6))
    before, after = result["raw"], result["processed"]
    warnings = []
    if after["jitter_px"] > max(0.2, before["jitter_px"]*0.9):
        warnings.append("检查跟踪区域和运动类型")
    if after["flicker_ev"] > before["flicker_ev"]*1.1 + 0.0005:
        warnings.append("复核去闪强度和编码质量")
    result["delta"] = {key:round(after[key]-before[key],6) for key in before}
    status = "无改善" if after["jitter_px"]>=before["jitter_px"] else "已测量"
    return dict(result, status="，".join(warnings) or status)
