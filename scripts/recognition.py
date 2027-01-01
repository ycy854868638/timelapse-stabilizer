"""多段采样判断画面运动。仅使用图像，不推断拍摄设备或真实飞行路径。"""
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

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


def _pair(a, b, roi, diagnostics=None, exclude=None):
    h, w = a.shape
    x, y, u, v = np.rint(np.array(roi)*[w,h,w,h]).astype(int)
    x, y = max(0, x), max(0, y)
    u, v = min(w, u), min(h, v)
    mask = np.zeros_like(a)
    mask[y:v,x:u] = 255
    if exclude:
        for box in exclude:
            ex, ey, eu, ev = np.rint(np.array(box)*[w,h,w,h]).astype(int)
            mask[max(0,ey):min(h,ev), max(0,ex):min(w,eu)] = 0
    if diagnostics is not None:
        diagnostics.clear()
        diagnostics.update(status="failed", roi=list(roi),
                           exclude=[list(e) for e in exclude] if exclude else [])
    pts = cv2.goodFeaturesToTrack(a, 1000, 0.004, 9, mask=mask, blockSize=5)
    if pts is None or len(pts) < 24:
        if diagnostics is not None:
            diagnostics["reason"] = "insufficient_features"
        return None
    kw = dict(winSize=(25,25), maxLevel=4)
    q, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None, **kw)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **kw)
    valid = (ok & rev).ravel().astype(bool) & (np.linalg.norm(back.reshape(-1,2)-pts.reshape(-1,2), axis=1) < 1)
    p, q = pts.reshape(-1,2)[valid], q.reshape(-1,2)[valid]
    if len(p) < 24:
        if diagnostics is not None:
            diagnostics.update(reason="insufficient_flow", points=int(len(p)))
        return None
    A, good = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC,
                                          ransacReprojThreshold=2.0, confidence=0.995)
    if A is None or not np.isfinite(A).all():
        if diagnostics is not None:
            diagnostics["reason"] = "ransac_failed"
        return None
    good_mask = good.ravel() > 0
    inliers = p[good_mask]
    if len(inliers) < 18 or np.ptp(inliers[:,0]) < (u-x)*0.22:
        if diagnostics is not None:
            diagnostics.update(reason="spatial_distribution", inliers=int(len(inliers)))
        return None
    err = np.linalg.norm(p@A[:,:2].T+A[:,2]-q, axis=1)
    if diagnostics is not None:
        # 4x4 覆盖图：记录内点在跟踪区内的空间分布，便于发现只在单侧成立的匹配。
        bins = np.zeros((4, 4), np.float64)
        if len(inliers):
            bx = np.clip(((inliers[:, 0]-x)/max(1, u-x)*4).astype(int), 0, 3)
            by = np.clip(((inliers[:, 1]-y)/max(1, v-y)*4).astype(int), 0, 3)
            np.add.at(bins, (by, bx), 1)
            bins /= bins.sum()
        diagnostics.update(status="ok", points=int(len(p)),
                           inliers=int(len(inliers)),
                           ratio=float(len(inliers)/max(1, len(pts))),
                           error=float(np.median(err)),
                           coverage=bins.tolist())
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


def inspect_motion(files, roi=None, exclude=None):
    n = len(files)
    idx = np.rint(np.linspace(0,n-1,min(33,n))).astype(int)
    if n > 2*len(idx):
        # 避免按固定周期采样与往复运动同步。
        idx[1:-1:3] += 1
    frames = [_gray(files[i]) for i in idx]
    if any(g.shape != frames[0].shape for g in frames):
        raise ValueError("抽样帧宽高比不一致，请先分段")
    roi = list(roi) if roi is not None else _region(frames)
    exclude = [list(e) for e in (exclude or [])]
    result = dict(mode="uncertain", kind="跟踪依据不足",
                  frames=n, samples=len(idx), sample_indices=idx.tolist(), roi=roi,
                  exclude=exclude, failed_frames=[])
    if n < 8:
        return dict(result, kind="少于 8 帧")
    diagnostics = []
    pairs = []
    for k, (a, b) in enumerate(zip(frames, frames[1:])):
        diag = {}
        try:
            pair = _pair(a, b, roi, diagnostics=diag, exclude=exclude or None)
        except TypeError:
            pair = _pair(a, b, roi)
            diag = {}
        pairs.append(pair)
        diagnostics.append(diag)
    # 对长间隔匹配失败的区段二分补测，不能用零位移填补断点。
    for k, pair in enumerate(pairs):
        if pair is not None or idx[k+1]-idx[k] < 2:
            continue
        mid = _gray(files[(idx[k]+idx[k+1])//2])
        dleft, dright = {}, {}
        try:
            left = _pair(frames[k], mid, roi, diagnostics=dleft, exclude=exclude or None)
        except TypeError:
            left = _pair(frames[k], mid, roi)
        try:
            right = _pair(mid, frames[k+1], roi, diagnostics=dright, exclude=exclude or None)
        except TypeError:
            right = _pair(mid, frames[k+1], roi)
        if left and right:
            pairs[k] = (right[0]@left[0], min(left[1],right[1]), max(left[2],right[2]))
            cov = None
            if dleft.get("coverage") is not None and dright.get("coverage") is not None:
                cov = ((np.asarray(dleft["coverage"])+np.asarray(dright["coverage"]))/2).tolist()
            diagnostics[k] = dict(status="ok", reason="bisected", coverage=cov)
    failed = []
    for k, pair in enumerate(pairs):
        if pair is None:
            diag = diagnostics[k]
            failed.append(dict(start=int(idx[k]), end=int(idx[k+1]),
                               reason=diag.get("reason", "match_failed")))
    result["failed_frames"] = failed
    coverage = [d.get("coverage") for d in diagnostics if d.get("coverage") is not None]
    if coverage:
        result["point_coverage"] = np.round(np.mean(np.asarray(coverage), axis=0), 4).tolist()
    else:
        result["point_coverage"] = [[0.0]*4 for _ in range(4)]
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

def _clamp01(value):
    return float(min(1.0, max(0.0, value)))


def project_roi(roi, source_size, crop=None, transform=None, output_size=None):
    """Project one normalized source ROI to raw-crop and processed-output coordinates.

    ``transform`` is the 2x3 output->source affine matrix used by the renderer
    (OpenCV WARP_INVERSE_MAP convention).  ``crop`` is (x0, y0, width, height)
    in source pixels.  All returned boxes are normalized (x0, y0, x1, y1).
    """
    sw, sh = [float(v) for v in source_size]
    rx0, ry0, rx1, ry1 = [float(v) for v in roi]
    rx0, rx1 = sorted((rx0, rx1))
    ry0, ry1 = sorted((ry0, ry1))
    sx0, sy0, sx1, sy1 = rx0*sw, ry0*sh, rx1*sw, ry1*sh
    if crop is None:
        cx, cy, cw, ch = 0.0, 0.0, sw, sh
    else:
        cx, cy, cw, ch = [float(v) for v in crop]
    if cw <= 0 or ch <= 0:
        raise ValueError("裁切尺寸无效")
    raw = [min(1.0, max(0.0, (sx0-cx)/cw)), min(1.0, max(0.0, (sy0-cy)/ch)),
           min(1.0, max(0.0, (sx1-cx)/cw)), min(1.0, max(0.0, (sy1-cy)/ch))]
    out = list(raw)
    if transform is not None and output_size is not None:
        M = np.asarray(transform, dtype=np.float64)
        if M.shape == (2, 3):
            M = np.vstack([M, [0.0, 0.0, 1.0]])
        if M.shape == (3, 3) and np.isfinite(M).all():
            try:
                inv = np.linalg.inv(M)
                corners = np.array([[sx0, sy0, 1.0], [sx1, sy0, 1.0],
                                    [sx0, sy1, 1.0], [sx1, sy1, 1.0]], dtype=np.float64).T
                points = (inv @ corners)[:2].T / np.asarray(output_size, dtype=np.float64)
                if np.isfinite(points).all():
                    out = [_clamp01(points[:, 0].min()), _clamp01(points[:, 1].min()),
                           _clamp01(points[:, 0].max()), _clamp01(points[:, 1].max())]
            except np.linalg.LinAlgError:
                pass
    return dict(source=[float(rx0), float(ry0), float(rx1), float(ry1)],
                raw=raw, output=out)


def _pixel_rect(rect, width, height, min_size=32):
    x0, y0, x1, y1 = np.rint(np.asarray(rect, dtype=np.float64) * [width, height, width, height]).astype(int)
    x0, x1 = max(0, min(width, int(x0))), max(0, min(width, int(x1)))
    y0, y1 = max(0, min(height, int(y0))), max(0, min(height, int(y1)))
    if min(x1-x0, y1-y0) < min_size:
        return None
    return (x0, y0, x1, y1)


def _tile_rects(rect):
    x0, y0, x1, y1 = rect
    mx, my = (x0+x1)//2, (y0+y1)//2
    boxes = [(x0, y0, mx, my), (mx, y0, x1, my), (x0, my, mx, y1), (mx, my, x1, y1)]
    return [b for b in boxes if min(b[2]-b[0], b[3]-b[1]) >= 24]


def _fill_curve(curve, valid, indices):
    values = np.asarray(curve, dtype=float).copy()
    if valid.any():
        for col in values.T:
            if valid.sum() > 1:
                col[~valid] = np.interp(indices[~valid], indices[valid], col[valid])
            else:
                col[~valid] = col[valid][0]
    return values


def _track_step(old, old_light, new, light, rect, tiles):
    x0, y0, x1, y1 = rect
    mask = np.zeros_like(old)
    mask[y0:y1, x0:x1] = 255
    p = cv2.goodFeaturesToTrack(old, 700, 0.007, 15, blockSize=5, mask=mask)
    if p is None or len(p) < 40:
        return None
    q, ok, err = cv2.calcOpticalFlowPyrLK(old, new, p, None, winSize=(25, 25), maxLevel=3)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(new, old, q, None, winSize=(25, 25), maxLevel=3)
    pts = p.reshape(-1, 2)
    good = ((ok[:, 0] > 0) & (err[:, 0] < 28) & (rev[:, 0] > 0) &
            (np.linalg.norm(back.reshape(-1, 2)-pts, axis=1) < 2.5))
    if int(good.sum()) < 40:
        return None
    p, q = pts[good], q.reshape(-1, 2)[good]
    pp = p.astype(np.float32).reshape(-1, 1, 2)
    qq = q.astype(np.float32).reshape(-1, 1, 2)
    a = cv2.remap(old_light, pp[:, :, 0], pp[:, :, 1], cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT).ravel()
    b = cv2.remap(light, qq[:, :, 0], qq[:, :, 1], cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REFLECT).ravel()
    delta = q - p
    loglight = np.log2((b+0.0001)/(a+0.0001))
    med = np.array([*(np.median(delta, axis=0)), np.median(loglight)])
    spread = np.linalg.norm(delta - med[:2], axis=1)
    regions = []
    counts = []
    for tx0, ty0, tx1, ty1 in tiles:
        inside = ((p[:, 0] >= tx0) & (p[:, 0] < tx1) &
                  (p[:, 1] >= ty0) & (p[:, 1] < ty1))
        counts.append(int(inside.sum()))
        if int(inside.sum()) >= 12:
            regions.append([float(np.median(delta[inside, 0])),
                            float(np.median(delta[inside, 1])),
                            float(np.median(loglight[inside]))])
        else:
            regions.append([np.nan, np.nan, np.nan])
    independent = []
    order = np.arange(len(p))
    for subset in (order % 2 == 0, order % 2 == 1):
        if int(subset.sum()) >= 10:
            independent.append([float(np.median(delta[subset, 0])),
                                float(np.median(delta[subset, 1])),
                                float(np.median(loglight[subset]))])
        else:
            independent.append(list(med))
    return dict(global_=list(med), regions=regions, region_counts=counts,
                independent=independent, points=int(len(p)),
                spread_p90=float(np.percentile(spread, 90)))


def _measure_steps(pairs, raw_rect, proc_rect, expected, fps, meta):
    from scipy.ndimage import gaussian_filter1d

    raw_tiles, proc_tiles = _tile_rects(raw_rect), _tile_rects(proc_rect)
    prev = [None, None]
    steps = [np.full((0, 3), np.nan), np.full((0, 3), np.nan)]
    region_steps = [[], []]
    independent_steps = [[], []]
    spreads = [[], []]
    point_counts = [[], []]
    count = 0
    for raw_frame, proc_frame in pairs:
        if count:
            for k, (frame, rect, tiles) in enumerate(
                    ((raw_frame, raw_rect, raw_tiles), (proc_frame, proc_rect, proc_tiles))):
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                light_img = cv2.blur(cv2.LUT(g, _DISPLAY_TO_LINEAR), (27, 27))
                old, old_light, prev_rect, prev_tiles = prev[k]
                tracked = _track_step(old, old_light, g, light_img, prev_rect, prev_tiles)
                if tracked is None:
                    sample, reg, indep, spread, points = [np.nan]*3, [[np.nan]*3]*len(prev_tiles), [[np.nan]*3]*2, np.nan, 0
                else:
                    sample = tracked["global_"]
                    reg = tracked["regions"]
                    indep = tracked["independent"]
                    spread = tracked["spread_p90"]
                    points = tracked["points"]
                steps[k] = np.vstack([steps[k], sample])
                region_steps[k].append(reg)
                independent_steps[k].append(indep)
                spreads[k].append(spread)
                point_counts[k].append(points)
        prev = []
        for k, (frame, rect) in enumerate(((raw_frame, raw_rect), (proc_frame, proc_rect))):
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            light_img = cv2.blur(cv2.LUT(g, _DISPLAY_TO_LINEAR), (27, 27))
            prev.append((g, light_img, rect, _tile_rects(rect)))
        count += 1
    result = dict(meta, frames=count)
    if count != expected:
        return dict(result, status="帧数异常")
    if count < 12:
        return dict(result, status="片段过短，仅检查帧数")
    z = [steps[0], steps[1]]
    valid = np.isfinite(z[0]).all(axis=1) & np.isfinite(z[1]).all(axis=1)
    coverage = float(valid.mean()) if len(valid) else 0.0
    result.update(coverage=round(coverage, 3), effective_coverage=round(coverage, 3),
                  tracking_check={"method": "bidirectional_lk_median_plus_region_curves",
                                  "independent_partitions": 2, "regions": len(raw_tiles)})
    if not valid.any():
        return dict(result, status="跟踪不足，需人工复核")
    indices = np.arange(len(valid))
    curves = {}
    for k, name in enumerate(("raw", "processed")):
        values = _fill_curve(z[k], valid, indices)
        motion = values[:, :2] - gaussian_filter1d(values[:, :2], 12, axis=0)
        light_curve = values[:, 2] - gaussian_filter1d(values[:, 2], 5)
        spreads_arr = np.asarray(spreads[k], dtype=float)
        local_p90 = (round(float(np.percentile(spreads_arr[np.isfinite(spreads_arr)], 90)), 4)
                     if np.isfinite(spreads_arr).any() else None)
        curves[k] = (motion, light_curve, values, spreads_arr, local_p90)
        result[name] = dict(
            jitter_px=round(float(np.linalg.norm(motion[valid].std(axis=0))), 4),
            flicker_ev=round(float(light_curve[valid].std()), 6),
            local_p90_px=local_p90)
    # Regions and independent point partitions.
    region_items = []
    worst_region = None
    for index, box in enumerate(raw_tiles):
        reg_raw = np.asarray(region_steps[0], dtype=float)
        reg_proc = np.asarray(region_steps[1], dtype=float)
        if reg_raw.ndim != 3 or reg_raw.shape[1] <= index:
            continue
        rv = valid & np.isfinite(reg_raw[:, index]).all(axis=1) & np.isfinite(reg_proc[:, index]).all(axis=1)
        item = dict(index=index, rect_px=list(box), coverage=round(float(rv.mean()), 3))
        if rv.sum() >= max(2, int(0.5*len(valid))):
            try:
                rm = _fill_curve(reg_raw[:, index], rv, indices)
                pm = _fill_curve(reg_proc[:, index], rv, indices)
                rmotion = rm[:, :2] - gaussian_filter1d(rm[:, :2], 12, axis=0)
                pmotion = pm[:, :2] - gaussian_filter1d(pm[:, :2], 12, axis=0)
                rlight = rm[:, 2] - gaussian_filter1d(rm[:, 2], 5)
                plight = pm[:, 2] - gaussian_filter1d(pm[:, 2], 5)
                item["raw"] = dict(jitter_px=round(float(np.linalg.norm(rmotion[rv].std(axis=0))), 4),
                                   flicker_ev=round(float(rlight[rv].std()), 6))
                item["processed"] = dict(jitter_px=round(float(np.linalg.norm(pmotion[rv].std(axis=0))), 4),
                                         flicker_ev=round(float(plight[rv].std()), 6))
                item["delta"] = {key: round(item["processed"][key]-item["raw"][key], 6)
                                 for key in ("jitter_px", "flicker_ev")}
                item["status"] = "ok"
                if worst_region is None or item["processed"]["jitter_px"] > worst_region["processed"]["jitter_px"]:
                    worst_region = dict(item, region=index)
            except (ValueError, ZeroDivisionError):
                item["status"] = "insufficient"
        else:
            item["status"] = "insufficient"
        region_items.append(item)
    result["regions"] = region_items
    result["worst_region"] = worst_region
    independent = {}
    for k, name in enumerate(("raw", "processed")):
        arr = np.asarray(independent_steps[k], dtype=float)
        halves = []
        if arr.ndim == 3 and arr.shape[1] >= 2:
            for h in range(arr.shape[1]):
                hv = valid & np.isfinite(arr[:, h]).all(axis=1)
                if hv.sum() >= max(2, int(0.5*len(valid))):
                    filled = _fill_curve(arr[:, h], hv, indices)
                    motion = filled[:, :2] - gaussian_filter1d(filled[:, :2], 12, axis=0)
                    light_curve = filled[:, 2] - gaussian_filter1d(filled[:, 2], 5)
                    halves.append(dict(jitter_px=round(float(np.linalg.norm(motion[hv].std(axis=0))), 4),
                                       flicker_ev=round(float(light_curve[hv].std()), 6),
                                       coverage=round(float(hv.mean()), 3)))
        independent[name] = halves
    if independent.get("processed") and len(independent["processed"]) >= 2:
        jit = [x["jitter_px"] for x in independent["processed"]]
        independent["max_difference_px"] = round(float(abs(jit[0]-jit[1])), 4)
        independent["worst_jitter_px"] = round(float(max(jit)), 4)
    result["independent"] = independent
    # Worst one-second window and peak residual frame.
    fps_value = float(fps) if fps and math.isfinite(float(fps)) and float(fps) > 0 else 25.0
    wlen = min(max(2, int(round(fps_value))), len(valid))
    worst_second = None
    pmotion_all, pl = curves[1][0], curves[1][1]
    rmotion_all = curves[0][0]
    for start in range(0, max(1, len(valid)-wlen+1)):
        sl = slice(start, min(len(valid), start+wlen))
        window_valid = valid[sl]
        if int(window_valid.sum()) < max(2, int(0.5*wlen)):
            continue
        pj = float(np.linalg.norm(pmotion_all[sl][window_valid].std(axis=0)))
        rj = float(np.linalg.norm(rmotion_all[sl][window_valid].std(axis=0)))
        if worst_second is None or pj > worst_second["processed_jitter_px"]:
            worst_second = dict(start_frame=start, end_frame=min(count, start+wlen),
                                frames=int(window_valid.sum()), seconds=round(wlen/fps_value, 3),
                                raw_jitter_px=round(rj, 4), processed_jitter_px=round(pj, 4))
    if worst_second is None:
        pj = float(np.linalg.norm(pmotion_all[valid].std(axis=0)))
        rj = float(np.linalg.norm(rmotion_all[valid].std(axis=0)))
        worst_second = dict(start_frame=0, end_frame=count, frames=int(valid.sum()),
                            seconds=round(len(valid)/fps_value, 3),
                            raw_jitter_px=round(rj, 4), processed_jitter_px=round(pj, 4))
    result["worst_second"] = worst_second
    result["worst_1s"] = dict(worst_second)
    magnitudes = np.full(len(valid), -1.0)
    magnitudes[valid] = np.linalg.norm(pmotion_all[valid], axis=1)
    peak_step = int(np.argmax(magnitudes))
    result["peak_frame"] = peak_step + 1
    result["peak"] = dict(step=peak_step, frame=peak_step+1,
                          time_s=round((peak_step+1)/fps_value, 3),
                          residual_px=round(float(max(0.0, magnitudes[peak_step])), 4))
    # Low-frequency path retention (intentional camera motion should survive).
    raw_path = np.cumsum(curves[0][2][:, :2], axis=0)
    proc_path = np.cumsum(curves[1][2][:, :2], axis=0)
    low_raw = gaussian_filter1d(raw_path, 12, axis=0)
    low_proc = gaussian_filter1d(proc_path, 12, axis=0)
    raw_span = float(np.linalg.norm(np.ptp(low_raw, axis=0)))
    proc_span = float(np.linalg.norm(np.ptp(low_proc, axis=0)))
    retained = proc_span/raw_span if raw_span > 1e-6 else 1.0
    result["motion_retention"] = dict(raw_span_px=round(raw_span, 4),
                                      processed_span_px=round(proc_span, 4),
                                      motion_retained=round(float(retained), 4))
    result["motion_retained"] = round(float(retained), 4)
    result["delta"] = {key: round(result["processed"][key]-result["raw"][key], 6)
                       for key in ("jitter_px", "flicker_ev")}
    before, after = result["raw"], result["processed"]
    improved_jitter = after["jitter_px"] < before["jitter_px"] - 1e-9
    improved_flicker = after["flicker_ev"] < before["flicker_ev"] - 1e-12
    result["improved"] = dict(jitter_px=bool(improved_jitter), flicker_ev=bool(improved_flicker))
    warnings = []
    if after["jitter_px"] > max(0.2, before["jitter_px"]*0.9):
        warnings.append("检查跟踪区域和运动类型")
    if after["flicker_ev"] > before["flicker_ev"]*1.1 + 0.0005:
        warnings.append("复核去闪强度和编码质量")
    result["warnings"] = warnings
    worse = ((after["jitter_px"] > before["jitter_px"]*1.05 and
              after["jitter_px"] > max(0.2, before["jitter_px"]*0.9)) or
             after["flicker_ev"] > before["flicker_ev"]*1.1 + 0.0005)
    if coverage < 0.9:
        status = "跟踪不足，需人工复核"
    elif worse:
        status = "变差"
    elif not improved_jitter and not improved_flicker:
        status = "无改善"
    else:
        status = "已测量"
    return dict(result, status=status)


_DISPLAY_LEVELS = np.arange(256, dtype=np.float32)/255
_DISPLAY_TO_LINEAR = np.where(_DISPLAY_LEVELS <= 0.04045, _DISPLAY_LEVELS/12.92,
                              ((_DISPLAY_LEVELS+0.055)/1.055)**2.4)


def check_comparison(path, roi, expected, *, raw_roi=None, processed_roi=None,
                     crop=None, source_size=None, transform=None, output_size=None,
                     fps=None, coordinates=None):
    """从编码后的上下栏独立重测。样本不足时不给虚假的零抖动。

    兼容旧调用：未提供映射信息时，ROI 按上下栏归一化坐标解释。若提供
    ``crop``/``transform`` 等，则把原图 ROI 投影到同一背景地标后测量。
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"status": "无法解码对比片"}
    mapped = None
    if crop is not None and source_size is not None:
        mapped = project_roi(roi, source_size, crop, transform, output_size or (1920, 1080))
    raw_box = raw_roi if raw_roi is not None else (mapped["raw"] if mapped else roi)
    proc_box = processed_roi if processed_roi is not None else (mapped["output"] if mapped else roi)
    # 排除标题和分隔线，避免把固定字幕当作地物。
    def clipped(box):
        x, y, u, v = np.rint(np.asarray(box, dtype=float) * [1920, 1080, 1920, 1080]).astype(int)
        y, v = max(y, 100), min(v, 1078)
        if min(u-x, v-y) < 32:
            return None
        return (int(max(0, x)), int(y), int(min(1920, u)), int(v))
    raw_rect, proc_rect = clipped(raw_box), clipped(proc_box)
    if raw_rect is None or proc_rect is None:
        cap.release()
        return {"status": "评估区域过小"}

    def panels():
        nonlocal cap
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame.shape[:2] != (2160, 1920):
                    raise ValueError("对比片尺寸异常")
                top, bottom = np.vsplit(frame, 2)
                yield top, bottom
        finally:
            cap.release()

    meta = dict(coordinate_system=coordinates or {
        "source": "comparison_panel_normalized",
        "raw": "top_panel", "processed": "bottom_panel"},
        roi_source=list(roi), roi_raw=list(raw_box), roi_output=list(proc_box))
    try:
        result = _measure_steps(panels(), raw_rect, proc_rect,
                                expected, fps, meta)
    except ValueError as exc:
        return dict(meta, status=str(exc))
    if result.get("status") == "帧数异常" and "frames" in result:
        return result
    return result


def _find_probe(ffprobe=None):
    if ffprobe and Path(ffprobe).is_file():
        return str(ffprobe)
    found = shutil.which("ffprobe")
    return found


def _probe_metadata(path, probe, ffmpeg=None):
    meta = {"probe": str(probe) if probe else None, "timestamps": None, "stream": {}}
    if probe:
        cmds = [
            [probe, "-v", "error", "-select_streams", "v:0", "-show_streams",
             "-show_entries",
             "stream=width,height,pix_fmt,avg_frame_rate,r_frame_rate,color_primaries,color_transfer,color_space,color_range",
             "-of", "json", str(path)],
            [probe, "-v", "error", "-select_streams", "v:0", "-show_frames",
             "-show_entries", "frame=pts_time", "-of", "json", str(path)]
        ]
        try:
            first = subprocess.run(cmds[0], capture_output=True, text=True, timeout=120)
            if first.returncode != 0:
                return dict(meta, error=first.stderr.strip()[-500:] or "ffprobe 失败")
            data = json.loads(first.stdout or "{}")
            streams = data.get("streams") or []
            if not streams:
                return dict(meta, error="缺少视频流")
            meta["stream"] = streams[0]
            second = subprocess.run(cmds[1], capture_output=True, text=True, timeout=120)
            if second.returncode != 0:
                return dict(meta, error=second.stderr.strip()[-500:] or "ffprobe 时间戳失败")
            frames = json.loads(second.stdout or "{}").get("frames") or []
            meta["timestamps"] = [float(x["pts_time"]) for x in frames
                                  if x.get("pts_time") not in (None, "N/A")]
            return meta
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            return dict(meta, error=f"ffprobe 读取失败: {exc}")
    if ffmpeg:
        try:
            out = subprocess.run([str(ffmpeg), "-hide_banner", "-i", str(path)],
                                 capture_output=True, text=True, timeout=120).stderr
            line = next((x for x in out.splitlines() if "Video:" in x), "")
            pix = re.search(r"Video:.*?,\s*([a-z0-9_]+)(?:\(([^)]*)\))?", line)
            if not pix:
                return dict(meta, error="无法读取视频流信息")
            tokens = [x.strip().lower() for x in (pix.group(2) or "").split(",") if x.strip()]
            stream = {"pix_fmt": pix.group(1)}
            for token in tokens:
                if token in ("tv", "pc"):
                    stream["color_range"] = token
                if token in ("bt709", "bt2020", "smpte170m", "iec61966-2-1"):
                    stream.setdefault("color_primaries", token)
                    stream.setdefault("color_transfer", token)
                    stream.setdefault("color_space", token)
            meta["stream"] = stream
            meta["error"] = "缺少 ffprobe，时间戳仅按解码帧数核对"
            return meta
        except (OSError, subprocess.SubprocessError) as exc:
            return dict(meta, error=f"ffmpeg 读取失败: {exc}")
    return dict(meta, error="缺少 ffprobe/ffmpeg，无法核对容器标记")


def _ratio_value(text):
    if not text or text in ("N/A", "0/0"):
        return None
    if isinstance(text, (int, float)):
        return float(text)
    if isinstance(text, str) and "/" in text:
        a, b = text.split("/", 1)
        try:
            return float(a)/float(b) if float(b) else None
        except ValueError:
            return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def verify_video(path, expected_frames=None, width=None, height=None, fps=None, *,
                 pix_fmt=None, color=None, ffprobe=None, ffmpeg=None):
    """Full decode and container checks for a formal deliverable."""
    path = Path(path)
    checks = dict(decodable=False, frames=False, timestamps=False, size=False,
                  color=bool(color), fps=bool(fps))
    errors = []
    info = dict(path=str(path), checks=checks, errors=errors)
    if not path.is_file() or path.stat().st_size == 0:
        errors.append("文件不存在或为空")
        info.update(ok=False)
        return info
    cap = cv2.VideoCapture(str(path))
    decoded = 0
    native = None
    size_ok = True
    if cap.isOpened():
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                shape = (frame.shape[1], frame.shape[0])
                if native is None:
                    native = shape
                elif shape != native:
                    size_ok = False
                decoded += 1
        finally:
            cap.release()
        checks["decodable"] = decoded > 0
        if decoded == 0:
            errors.append("完整解码失败")
    else:
        errors.append("无法打开视频")
    info["decoded_frames"] = decoded
    info["native_size"] = list(native) if native else None
    if expected_frames is not None:
        checks["frames"] = decoded == int(expected_frames)
        if not checks["frames"]:
            errors.append(f"解码帧数 {decoded} 与预期 {expected_frames} 不符")
    else:
        checks["frames"] = decoded > 0
    if width is not None and height is not None:
        checks["size"] = bool(size_ok and native == (int(width), int(height)))
        if not checks["size"]:
            errors.append(f"实际尺寸 {native} 与预期 {(int(width), int(height))} 不符")
    else:
        checks["size"] = bool(size_ok and native is not None)
    probe = _find_probe(ffprobe)
    meta = _probe_metadata(path, probe, ffmpeg)
    info["probe_error"] = meta.get("error")
    stream = meta.get("stream") or {}
    info["pix_fmt"] = stream.get("pix_fmt")
    if pix_fmt is not None:
        if not stream.get("pix_fmt"):
            errors.append("未读取到像素格式")
            checks["color"] = False
        elif str(stream.get("pix_fmt")) != pix_fmt:
            errors.append(f"像素格式 {stream.get('pix_fmt')} 与预期 {pix_fmt} 不符")
            checks["color"] = False
    if fps is not None:
        avg = _ratio_value(stream.get("avg_frame_rate"))
        rrate = _ratio_value(stream.get("r_frame_rate"))
        rate = avg if avg and avg > 0 else rrate
        info["fps"] = rate
        if rate is None:
            errors.append("未读取到帧率")
            checks["fps"] = False
        elif abs(rate - float(fps)) > max(0.02, abs(float(fps))*0.002):
            errors.append(f"帧率 {rate:.6f} 与预期 {float(fps):.6f} 不符")
            checks["fps"] = False
    else:
        checks["fps"] = True
    if color:
        actual = {}
        for key, expected in color.items():
            value = stream.get(key)
            actual[key] = value
            if value is None or str(value).lower() != str(expected).lower():
                errors.append(f"色彩标记 {key} 为 {value!r}，预期 {expected!r}")
                checks["color"] = False
        info["color"] = actual
    else:
        checks["color"] = True
    # Timestamps: contiguous monotonic presentation timestamps matching fps.
    stamps = meta.get("timestamps")
    checks["timestamps"] = True
    if stamps is not None:
        info["timestamps_count"] = len(stamps)
        if len(stamps) != decoded:
            errors.append(f"时间戳数量 {len(stamps)} 与解码帧数 {decoded} 不符")
            checks["timestamps"] = False
        elif stamps:
            ordered = np.asarray(stamps, dtype=float)
            if not np.isfinite(ordered).all() or (len(ordered) > 1 and
                    np.any(np.diff(ordered) <= 1e-7)):
                errors.append("时间戳非递增或包含无效值")
                checks["timestamps"] = False
            elif fps is not None:
                expected_dt = 1.0/float(fps)
                tolerance = max(1e-3, expected_dt*0.05)
                diffs = np.diff(ordered)
                if len(diffs) and np.any(np.abs(diffs-expected_dt) > tolerance):
                    errors.append("时间戳间隔与帧率不一致")
                    checks["timestamps"] = False
        else:
            errors.append("时间戳为空")
            checks["timestamps"] = False
    elif meta.get("error") and "缺少 ffprobe" in str(meta.get("error")):
        # ffmpeg fallback has no presentation timestamps; decoded frame count is verified.
        info["timestamps_note"] = "ffprobe 不可用，按解码帧数核对时间线"
    else:
        errors.append("无法读取时间戳")
        checks["timestamps"] = False
    # Any metadata read failure is a technical failure.
    if meta.get("error") and "缺少 ffprobe" not in str(meta.get("error")):
        errors.append("容器信息读取失败: " + str(meta.get("error")))
        if color:
            checks["color"] = False
        if timestamps_check_needed(meta):
            checks["timestamps"] = False
    info["ok"] = bool(checks["decodable"] and checks["frames"] and checks["timestamps"]
                      and checks["size"] and checks["color"] and checks["fps"] and not errors)
    return info


def timestamps_check_needed(meta):
    return meta.get("timestamps") is None and not (
        meta.get("error") and "缺少 ffprobe" in str(meta.get("error")))


def check_master_quality(master, load_source, roi, expected, *, crop=None,
                         source_size=None, transform=None, output_size=None,
                         fps=None, ffprobe=None, ffmpeg=None):
    """Measure quality directly from the decoded master and same-crop source frames."""
    master = Path(master)
    cap = cv2.VideoCapture(str(master))
    if not cap.isOpened():
        return {"status": "无法解码母版"}
    mapped = project_roi(roi, source_size, crop, transform, output_size)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
    info = verify_video(master, expected, width, height, fps or cap.get(cv2.CAP_PROP_FPS),
                        pix_fmt="yuv420p10le",
                        color=dict(color_primaries="bt709", color_transfer="bt709",
                                   color_space="bt709", color_range="tv"),
                        ffprobe=ffprobe, ffmpeg=ffmpeg)
    cap.release()
    checks = info.get("checks", {})
    if not checks.get("decodable"):
        return {"status": "无法解码母版", "integrity": info}
    if not checks.get("size"):
        return {"status": "母版尺寸异常", "integrity": info}
    if not checks.get("frames"):
        return {"status": "帧数异常", "integrity": info}
    if not info.get("ok"):
        return {"status": "母版完整性检查失败", "integrity": info}
    cap = cv2.VideoCapture(str(master))
    if not cap.isOpened():
        return {"status": "无法解码母版", "integrity": info}
    native_w, native_h = info.get("native_size") or (width, height)
    meas_w, meas_h = 1920, max(1, int(round(native_h * 1920 / max(1, native_w))))
    raw_rect = _pixel_rect(mapped["raw"], meas_w, meas_h)
    proc_rect = _pixel_rect(mapped["output"], meas_w, meas_h)
    if raw_rect is None or proc_rect is None:
        cap.release()
        return {"status": "评估区域过小", "roi_source": mapped["source"],
                "roi_raw": mapped["raw"], "roi_output": mapped["output"]}

    def pairs():
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            proc = cv2.resize(frame, (meas_w, meas_h), interpolation=cv2.INTER_AREA)
            full = load_source(count)
            if full is None:
                raise ValueError("原片解码失败")
            if crop is not None:
                cx, cy, cw, ch = [int(round(v)) for v in crop]
                raw = full[cy:cy+ch, cx:cx+cw]
            else:
                raw = full
            if raw.size == 0:
                raise ValueError("原片裁切区域为空")
            raw = cv2.resize(raw, (meas_w, meas_h), interpolation=cv2.INTER_AREA)
            yield raw, proc
            count += 1

    meta = dict(
        coordinate_system={
            "source": "original_frame_normalized",
            "raw": "cropped_source_resized",
            "processed": "aligned_master_resized",
            "source_size": list(source_size) if source_size is not None else None,
            "crop": list(crop) if crop is not None else None,
            "output_size": list(output_size) if output_size is not None else [native_w, native_h],
            "measurement_canvas": [meas_w, meas_h],
        },
        roi_source=mapped["source"], roi_raw=mapped["raw"], roi_output=mapped["output"],
        measurement="decoded_master_plus_source_crop")
    try:
        result = _measure_steps(pairs(), raw_rect, proc_rect,
                                expected, fps, meta)
    except ValueError as exc:
        return dict(meta, status=str(exc) if str(exc) in ("原片解码失败", "原片裁切区域为空") else "原片解码失败")
    # The same generator produced raw and processed pairs; _measure_steps zips them.
    return result
