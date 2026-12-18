"""延时素材增稳 + 山体锁定 + 交付编码（H.264 High 10 / MP4 / SDR Rec.709）。

子命令：
  develop  只显影 RAW，生成可复用的线性 RGB 缓存
  run      完整流程：配准 -> 对齐 -> 山体锁帧 -> 4K 母版 + 1080p 对比片
  inspect  抽样识别运动并给出建议
  probe    全序列测量抖动与亮度，不渲染

设计要点
  1. 固定模式与 grid 在 ROI 内取样，ECC 使用全画幅
  2. 保留平移、旋转和缩放，以相似变换对齐画面
  3. 天际线掩膜内做时域平均锁死山体，天空逐帧保留，云的流动不丢
  4. 母版编码参数照 8KRAW H264 10bit SDR.epr：MP4 / avc1 / STD / High 10 / 120Mbps

原始素材只读，任何输出都写到 --out 指定目录。
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from . import tl_media, scene_grade
    from .recognition import inspect_motion, check_comparison
else:
    import tl_media, scene_grade
    from recognition import inspect_motion, check_comparison

try:
    import imageio_ffmpeg
except ImportError:  # 允许直接指定系统 ffmpeg
    imageio_ffmpeg = None

PROXY_W = 1920          # 配准用的代理宽度
MARGIN = 24             # 四边安全边距（原始像素）
SAMPLE_EVERY = 12       # 中值采样间隔（帧）
LOCK_WIN = 21           # 山体锁定的滑动平均窗口
SKY_THR = 5.0           # 天际线边缘阈值
JPEG_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


# ---------------------------------------------------------------- 基础工具
def natural_key(p: Path):
    digits = "".join(c if c.isdigit() else " " for c in p.stem).split()
    return [int(d) if d.isdigit() else 0 for d in digits] or [0]


def imread_any(path: Path):
    if isinstance(path, tl_media.Frame):
        return path.proxy()
    with open(path, "rb") as f:
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法解码: {path}")
    return img


def ffmpeg_exe(explicit: str | None) -> str:
    if explicit:
        return explicit
    if imageio_ffmpeg is not None:
        return imageio_ffmpeg.get_ffmpeg_exe()
    return "ffmpeg"


def bandpass(g, sigma=5.0):
    z = np.log2(np.maximum(g.astype(np.float32), 60.0))
    z -= cv2.GaussianBlur(z, (0, 0), sigma)
    return np.uint8(np.clip(128.0 + 60.0 * z, 0, 255))


def open_sequence(a):
    return tl_media.open_sequence(a, JPEG_EXT, natural_key)


# ---------------------------------------------------------------- 阶段1 配准
def measure(files, roi, collect_samples=True, rows=None, monitor=None):
    """返回 shifts(原始像素), orig_w/h, 以及对齐后的低分辨率样本（用于中值/掩膜）。"""
    ref = None
    pts = None
    mask = None
    k = 1.0
    orig_w = orig_h = 0
    shifts = []
    samples = []
    sample_idx = set(range(0, len(files), max(1, len(files) // SAMPLE_EVERY or 1)))

    for i, p in enumerate(files):
        full = imread_any(p)
        if monitor is not None:
            monitor.observe(i, full)
        if ref is not None and full.shape[:2] != (orig_h, orig_w):
            raise SystemExit(f"第 {i+1} 帧尺寸与首帧不一致")
        if ref is None:
            orig_h, orig_w = full.shape[:2]
            k = orig_w / PROXY_W
        g = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
        pw = PROXY_W
        ph = int(round(orig_h / k))
        g = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_AREA)
        proxy = g
        g = bandpass(g)

        if ref is None:
            ref = g
            x0, y0 = int(roi[0] * pw), int(roi[1] * ph)
            x1, y1 = int(roi[2] * pw), int(roi[3] * ph)
            mask = np.zeros_like(ref)
            mask[y0:y1, x0:x1] = 255
            pts = cv2.goodFeaturesToTrack(ref, 1400, 0.008, 10, mask=mask, blockSize=7)
            if pts is None or len(pts) < 12:
                raise SystemExit("ROI 内特征点不足，换个 --roi")
            shifts.append((0.0, 0.0, 0.0, 1.0, len(pts), 1.0))
            if rows is not None:
                rows.add(proxy)
            if collect_samples and i in sample_idx:
                samples.append(cv2.resize(full, (pw, ph), interpolation=cv2.INTER_AREA))
            continue

        q, st, err = cv2.calcOpticalFlowPyrLK(ref, g, pts, None, winSize=(31, 31), maxLevel=3)
        good = (st.ravel() == 1) & (err.ravel() < 18)
        aa = pts.reshape(-1, 2)[good]
        bb = q.reshape(-1, 2)[good]
        if len(aa) < 12:
            raise SystemExit(f"第 {i} 帧跟踪丢失，检查 --roi 是否落在真实地形上")
        A, inl = cv2.estimateAffinePartial2D(aa, bb, method=cv2.RANSAC,
                                             ransacReprojThreshold=0.8, confidence=0.999)
        if A is None:
            raise SystemExit(f"第 {i} 帧变换求解失败")
        cx, cy = (pw - 1) / 2.0, (ph - 1) / 2.0
        dx = (A[0, 2] + A[0, 0] * cx + A[0, 1] * cy - cx) * k
        dy = (A[1, 2] + A[1, 0] * cx + A[1, 1] * cy - cy) * k
        # 旋转与缩放单独记：只补平移时它们残留在画面里，表现为两端反向偏移（左右摆动）
        theta = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
        scale = float(np.hypot(A[0, 0], A[0, 1]))
        shifts.append((dx, dy, theta, scale,
                       int((inl.ravel() == 1).sum()), float((inl.ravel() == 1).mean())))

        if rows is not None:
            rows.add(proxy, A)
        if collect_samples and i in sample_idx:
            samples.append(cv2.warpAffine(cv2.resize(full, (pw, ph), interpolation=cv2.INTER_AREA),
                                          A.astype(np.float64), (pw, ph),
                                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                          borderMode=cv2.BORDER_REPLICATE))
        if (i + 1) % 60 == 0 or i + 1 == len(files):
            print(f"  配准 {i+1}/{len(files)}", flush=True)

    return np.array(shifts), orig_w, orig_h, samples


# ---------------------------------------------------------------- 掩膜
def build_mask(samples, band=None):
    """时间中值 -> 逐列天际线 -> 羽化 alpha（0..1，数值越低越靠天）。

    band=(y0, y1) 时只保留该纵向条带：用于山脊很窄、下方云海仍在流动的素材，
    否则整片云海会被时域平均糊掉。
    """
    small = np.stack(samples).astype(np.float32)
    med = np.clip(np.median(small, axis=0), 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.GaussianBlur(gray, (0, 0), 1.5)
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
    hs, ws = gray.shape
    y_start, y_end = int(0.10 * hs), int(0.78 * hs)

    skyline = np.full(ws, y_end, dtype=np.float64)
    for x in range(ws):
        col = gy[y_start:y_end, x]
        idx = np.where(col > SKY_THR)[0]
        if idx.size:
            skyline[x] = y_start + idx[0]

    try:
        from scipy.ndimage import median_filter
        skyline = median_filter(skyline, size=41, mode="nearest")
    except ImportError:
        skyline = cv2.medianBlur(skyline.astype(np.float32).reshape(1, -1), 41).ravel().astype(np.float64)

    m = np.zeros((hs, ws), np.uint8)
    for x in range(ws):
        m[max(0, int(skyline[x]) - 10):, x] = 255

    if band is not None:
        y0 = max(0, int(band[0] * hs))
        y1 = min(hs, int(band[1] * hs))
        if y1 - y0 < 8:
            raise SystemExit("--band 太窄，至少给 8 行")
        keep = np.zeros_like(m)
        keep[y0:y1] = 255
        m = cv2.bitwise_and(m, keep)
        sigma = 3.0
    else:
        sigma = 7.0

    alpha = cv2.GaussianBlur(m.astype(np.float32) / 255.0, (0, 0), sigma)
    return med, skyline, alpha


# ---------------------------------------------------------------- 文字标注
def _font(size):
    from PIL import ImageFont
    for path in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf",
                 "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def tag_panel(img, title, sub, f_big, f_small):
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    d.text((18, 12), title, font=f_big, fill=(255, 255, 255), stroke_width=4, stroke_fill=(0, 0, 0))
    d.text((18, 52), sub, font=f_small, fill=(225, 225, 225), stroke_width=3, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- 移动延时：链式配准 + 轨迹平滑
# 航拍不能用首帧当基准：相机一直在动，首帧的特征点几十帧后就出画了。
# 这里改成相邻帧之间追、变换累乘，再把整条轨迹低通，只去掉高频抖动，保留飞行本身。
def _params_from_T(T, k, orig_w, orig_h):
    S = np.diag([k, k, 1.0])
    A = S @ T @ np.linalg.inv(S)
    th = math.atan2(A[1, 0], A[0, 0])
    s = float(np.hypot(A[0, 0], A[1, 0]))
    cx, cy = (orig_w - 1) / 2.0, (orig_h - 1) / 2.0
    dx = A[0, 0] * cx + A[0, 1] * cy + A[0, 2] - cx
    dy = A[1, 0] * cx + A[1, 1] * cy + A[1, 2] - cy
    return float(dx), float(dy), float(np.degrees(th)), s


def _A_of(params, orig_w, orig_h):
    th = math.radians(float(params[2]))
    sc = float(params[3])
    R = np.array([[math.cos(th), -math.sin(th)],
                  [math.sin(th), math.cos(th)]], np.float64) * sc
    c = np.array([(orig_w - 1) / 2.0, (orig_h - 1) / 2.0])
    A = np.eye(3)
    A[:2, :2] = R
    A[:2, 2] = c + np.array([params[0], params[1]]) - R @ c
    return A


_SIFT = None


def _sift_pair(ga, gb, min_match=25):
    """SIFT + RANSAC 估计 ga -> gb 的相似变换（代理坐标）。失败返回 None。"""
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=5000)
    ka, da = _SIFT.detectAndCompute(ga, None)
    kb, db = _SIFT.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < min_match or len(kb) < min_match:
        return None
    m = cv2.BFMatcher().knnMatch(db, da, k=2)
    good = [x for x, y in m if x.distance < 0.75 * y.distance]
    if len(good) < min_match:
        return None
    src = np.float32([kb[x.queryIdx].pt for x in good])   # 当前帧
    dst = np.float32([ka[x.trainIdx].pt for x in good])   # 锚帧
    A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                         ransacReprojThreshold=2.5, confidence=0.999)
    if A is None or inl is None or inl.mean() < 0.30:
        return None
    return np.vstack([A, [0, 0, 1]])


def _hampel(x, win=7, k=3.5, floor=0.0):
    """逐步参数序列的 Hampel 去野值：偏离局部中值太远的点换成局部中值。NaN 视为缺失。"""
    n = len(x)
    out = np.array(x, dtype=np.float64)
    half = max(1, win // 2)
    for i in range(n):
        sl = np.asarray(x[max(0, i - half):i + half + 1], dtype=np.float64)
        sl = sl[np.isfinite(sl)]
        if len(sl) < 3:
            continue
        med = float(np.median(sl))
        mad = float(np.median(np.abs(sl - med))) * 1.4826
        if not np.isfinite(out[i]) or abs(out[i] - med) > max(k * mad, floor):
            out[i] = med
    return out


def _fill_nan(x):
    """线性插值补缺失步。"""
    x = np.array(x, dtype=np.float64)
    idx = np.arange(len(x))
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return np.zeros_like(x)
    if ok.sum() == 1:
        return np.full_like(x, float(x[ok][0]))
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def measure_chain(files, roi, redetect=30, gate_deg=2.0, gate_scale=0.03, gate_px=40.0, monitor=None):
    """帧间链式配准，累积出「首帧坐标 -> 第 k 帧坐标」的相似变换参数。

    两段式。前飞那种大视差素材，坏步一定会有，关键是别让坏步变成画面上的跳变：

      阶段一 逐步估计：正反各追一次光流做前后向一致性检查；闸门判为坏步的，立刻用 SIFT
              对（上一帧, 当前帧）补估一次，补估也过不了闸门才记成缺失。
      阶段二 稳健化再积分：先对「逐步参数」这条序列做 Hampel 去野值和缺失插值，再逐步累乘。
              所以坏步不会被「冻住上一帧」——冻结才是台阶跳动的根源。
      锚定校正只用来消累积漂移：每次锚定算出的修正量在相邻锚点之间线性分摊，
              不再一次性覆盖累积变换（一次性覆盖会在那一帧砸出一个几像素的跳变）。
    """
    n = len(files)
    steps = []                 # 每帧的逐步参数 (tx, ty, θdeg, s)，代理像素；首帧为 None
    info = []                  # (跟踪点数, 内点率)
    anchors = []               # (帧号, 锚帧号, 锚帧->该帧 的 SIFT 变换)
    anchor_gray, anchor_idx = None, 0
    prev = None
    k, ph = 1.0, 0
    orig_w = orig_h = 0
    rejected = fallback = sift_miss = 0

    for i, p in enumerate(files):
        full = imread_any(p)
        if monitor is not None:
            monitor.observe(i, full)
        if prev is None:
            orig_h, orig_w = full.shape[:2]
            k = orig_w / PROXY_W
            ph = int(round(orig_h / k))
            g = bandpass(cv2.resize(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY),
                                    (PROXY_W, ph), interpolation=cv2.INTER_AREA))
            mask = np.zeros_like(g)
            mask[int(roi[1] * ph):int(roi[3] * ph), int(roi[0] * PROXY_W):int(roi[2] * PROXY_W)] = 255
            pts = cv2.goodFeaturesToTrack(g, 1400, 0.008, 10, mask=mask, blockSize=7)
            if pts is None or len(pts) < 12:
                raise SystemExit("ROI 内特征点不足，换个 --roi")
            steps.append(None)
            info.append((len(pts), 1.0))
            anchor_gray, anchor_idx = g.copy(), 0
            prev = g
            continue

        g = bandpass(cv2.resize(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY),
                                (PROXY_W, prev.shape[0]), interpolation=cv2.INTER_AREA))
        q, st, err = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(31, 31), maxLevel=3)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(g, prev, q, None, winSize=(31, 31), maxLevel=3)
        fb = np.linalg.norm(back.reshape(-1, 2) - pts.reshape(-1, 2), axis=1)
        good = ((st.ravel() == 1) & (st2.ravel() == 1) & (err.ravel() < 18) & (fb < 0.8))
        aa, bb = pts.reshape(-1, 2)[good], q.reshape(-1, 2)[good]

        ratio = 0.0
        step_par = None
        if len(aa) >= 12:
            Ap, inl = cv2.estimateAffinePartial2D(aa, bb, method=cv2.RANSAC,
                                                  ransacReprojThreshold=0.8, confidence=0.999)
            if Ap is not None:
                ratio = float((inl.ravel() == 1).mean())
                th_p = math.degrees(math.atan2(Ap[1, 0], Ap[0, 0]))
                sc_p = float(np.hypot(Ap[0, 0], Ap[1, 0]))
                tr_p = float(np.hypot(Ap[0, 2], Ap[1, 2]))
                if (ratio >= 0.30 and abs(th_p) <= gate_deg
                        and abs(sc_p - 1.0) <= gate_scale and tr_p <= gate_px):
                    # 注意：转成「画幅中心位移」参数，_A_of 才能原样还原；
                    # 直接用仿射矩阵的原始平移项再回填会带上 (R-I)·c 的偏置，逐帧累积成螺旋。
                    step_par = _params_from_T(np.vstack([Ap, [0, 0, 1]]), 1.0, PROXY_W, ph)
                else:
                    rejected += 1

        if step_par is None:
            # 兜底：SIFT 直接估这一对相邻帧，好过把这一帧冻成上一帧
            Af = _sift_pair(prev, g)
            if Af is not None:
                th_f = math.degrees(math.atan2(Af[1, 0], Af[0, 0]))
                sc_f = float(np.hypot(Af[0, 0], Af[1, 0]))
                tr_f = float(np.hypot(Af[0, 2], Af[1, 2]))
                if (abs(th_f) <= gate_deg * 1.5 and abs(sc_f - 1.0) <= gate_scale * 1.5
                        and tr_f <= gate_px):
                    step_par = _params_from_T(Af, 1.0, PROXY_W, ph)
                    fallback += 1

        steps.append(step_par)
        info.append((len(aa), ratio))

        if i % redetect == 0 or ratio < 0.30:
            Aa = _sift_pair(anchor_gray, g)
            if Aa is not None:
                anchors.append((i, anchor_idx, Aa))
            else:
                sift_miss += 1
            anchor_gray, anchor_idx = g.copy(), i
            fresh = cv2.goodFeaturesToTrack(g, 1400, 0.008, 10, mask=mask, blockSize=7)
            if fresh is not None and len(fresh) >= 12:
                pts = fresh

        prev = g
        if (i + 1) % 60 == 0 or i + 1 == n:
            print(f"  链式配准 {i+1}/{n}（闸门拦下 {rejected}，SIFT 兜底 {fallback}）", flush=True)

    # ---- 阶段二：逐步参数去野值 + 缺失插值，再累乘
    sp = np.full((n, 4), np.nan)
    for i, s in enumerate(steps):
        if s is not None:
            sp[i] = s
    sp[0] = (0.0, 0.0, 0.0, 1.0)
    floors = (0.35, 0.35, 0.06, 0.0015)     # 代理像素 / 度 / 比例
    for c in range(4):
        col = _fill_nan(sp[:, c])
        sp[:, c] = _hampel(col, 7, 3.5, floors[c])

    Ts = [np.eye(3)]
    for i in range(1, n):
        Ts.append(_A_of(sp[i], PROXY_W, ph) @ Ts[-1])
    Ts = np.array(Ts)

    # ---- 锚定修正量在相邻锚点之间线性分摊
    corr = np.full((n, 4), np.nan)
    corr[0] = (0.0, 0.0, 0.0, 1.0)
    fixed = 0
    for (i, a_idx, Aa) in anchors:
        C = (Aa @ Ts[a_idx]) @ np.linalg.inv(Ts[i])
        p = _params_from_T(C, 1.0, PROXY_W, ph)
        if abs(p[0]) + abs(p[1]) > 0.5 or abs(p[2]) > 0.05 or abs(p[3] - 1.0) > 0.002:
            fixed += 1
        corr[i] = p
    if np.isfinite(corr).any():
        xi = [j for j in range(n) if np.isfinite(corr[j, 0])]
        for c in range(4):
            corr[:, c] = np.interp(np.arange(n), xi, corr[xi, c])
    corr[~np.isfinite(corr)] = 0.0
    corr[:, 3][corr[:, 3] <= 0] = 1.0

    out = []
    for i in range(n):
        Tf = _A_of(corr[i], PROXY_W, ph) @ Ts[i]
        dx, dy, th, s = _params_from_T(Tf, k, orig_w, orig_h)
        out.append((dx, dy, th, s, info[i][0], info[i][1]))
    print(f"  稳健化：闸门拦下 {rejected}，SIFT 兜底 {fallback}，锚定命中 {len(anchors)}/缺失 {sift_miss}，"
          f"其中真需要修正 {fixed}", flush=True)
    return np.array(out), orig_w, orig_h


def measure_ecc(files, roi, motion="euclidean", min_cc=0.55, redetect=30, verbose=True, monitor=None):
    """用「逐对 ECC 全画幅配准」累积轨迹，替代链式 LK 配准。

    为什么要有这条：链式 LK + RANSAC 在「云在飘、远处楼群纹理重复」的航拍白天素材上
    会挑错层——一会儿锁在楼群、一会儿锁到云上，累积轨迹就多出一段几十像素的假摆动。
    实测 seg3（塔楼+摩天轮横移）链式给出的累计位移是 −75 px、中间还先 +43 再回落，
    而首末帧 ECC 全画幅互配的真值是 −153 px；全局高通相位相关也是 −153 px。
    也就是说链式那条轨迹本身就是「晃」的来源，平滑窗口开多大都救不回来。

    ECC 直接在全画幅梯度上迭代最大化相关系数，不吃特征点、不吃重复纹理，
    每对帧的初值用上一对的增量，收敛快。相关系数低于 min_cc 的那一对判为不可信，记缺失，
    再由阶段二插值补上（不会冻帧）。
    """
    n = len(files)
    steps = []
    info = []
    anchors = []
    anchor_gray, anchor_idx, anchor_miss = None, 0, 0
    prev = None
    prev_warp = None
    k = ph = orig_w = orig_h = 0
    bad = 0
    mode = cv2.MOTION_EUCLIDEAN if motion == "euclidean" else cv2.MOTION_AFFINE
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-6)
    crit_anchor = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 120, 1e-6)

    for i, p in enumerate(files):
        full = imread_any(p)
        if monitor is not None:
            monitor.observe(i, full)
        if prev is None:
            orig_h, orig_w = full.shape[:2]
            k = orig_w / PROXY_W
            ph = int(round(orig_h / k))
        g = cv2.resize(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY),
                       (PROXY_W, ph), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if prev is None:
            steps.append(None)
            info.append((np.count_nonzero(g), 1.0))
            prev = g
            anchor_gray, anchor_idx = g.copy(), 0
            continue

        warp = np.eye(2, 3, dtype=np.float32) if prev_warp is None else prev_warp.copy()
        cc, W_ = 0.0, None
        try:
            cc, W_ = cv2.findTransformECC(prev, g, warp.copy(), mode, crit, None, 3)
        except cv2.error:
            cc, W_ = 0.0, None

        par = None
        if W_ is not None and cc >= min_cc:
            T = np.vstack([W_, [0, 0, 1]]).astype(np.float64)
            par = _params_from_T(T, 1.0, PROXY_W, ph)
            prev_warp = W_.copy()
            # 用上一对增量当下一对的初值，但只保留平移与角度，别让累积误差滚大
            prev_warp[0, 2] = prev_warp[1, 2] = 0.0
        else:
            bad += 1
            prev_warp = None

        steps.append(par)
        info.append((np.count_nonzero(g), float(cc)))

        # 长基线锚定：修掉逐对累积的漂移（每 redetect 帧一次，末帧也补一次）
        if i % redetect == 0 or i + 1 == n:
            if anchor_gray is not None and i - anchor_idx >= 3:
                At = np.eye(2, 3, dtype=np.float32)
                try:
                    cc2, At = cv2.findTransformECC(anchor_gray, g, At, mode, crit_anchor, None, 5)
                except cv2.error:
                    cc2, At = 0.0, None
                if At is not None and cc2 >= min_cc * 0.8:
                    anchors.append((i, anchor_idx, np.vstack([At, [0, 0, 1]]).astype(np.float64)))
                else:
                    anchor_miss += 1
            anchor_gray, anchor_idx = g.copy(), i

        prev = g
        if verbose and ((i + 1) % 50 == 0 or i + 1 == n):
            print(f"  ECC 配准 {i+1}/{n}（相关系数不足 {bad}，锚定缺失 {anchor_miss}）", flush=True)

    sp = np.full((n, 4), np.nan)
    for i, s in enumerate(steps):
        if s is not None:
            sp[i] = s
    sp[0] = (0.0, 0.0, 0.0, 1.0)
    floors = (0.35, 0.35, 0.06, 0.0015)
    for c in range(4):
        col = _fill_nan(sp[:, c])
        sp[:, c] = _hampel(col, 7, 3.5, floors[c])

    Ts = [np.eye(3)]
    for i in range(1, n):
        Ts.append(_A_of(sp[i], PROXY_W, ph) @ Ts[-1])
    Ts = np.array(Ts)

    # ---- 锚定：每 redetect 帧用「锚帧→当前帧」的长基线 ECC 校一次累积漂移
    if anchors:
        corr = np.full((n, 4), np.nan)
        corr[0] = (0.0, 0.0, 0.0, 1.0)
        fixed = 0
        for (i, a_idx, Aa) in anchors:
            C = (Aa @ Ts[a_idx]) @ np.linalg.inv(Ts[i])
            p = _params_from_T(C, 1.0, PROXY_W, ph)
            if abs(p[0]) + abs(p[1]) > 0.5 or abs(p[2]) > 0.05 or abs(p[3] - 1.0) > 0.002:
                fixed += 1
            corr[i] = p
        xi = [j for j in range(n) if np.isfinite(corr[j, 0])]
        if len(xi) >= 2:
            for c in range(4):
                corr[:, c] = np.interp(np.arange(n), xi, corr[xi, c])
            corr[~np.isfinite(corr)] = 0.0
            corr[:, 3][corr[:, 3] <= 0] = 1.0
            Ts = np.array([_A_of(corr[i], PROXY_W, ph) @ Ts[i] for i in range(n)])
            if verbose:
                print(f"  锚定校正：命中 {len(anchors)} 次，其中真需要修正 {fixed}", flush=True)

    out = []
    for i in range(n):
        dx, dy, th, s = _params_from_T(Ts[i], k, orig_w, orig_h)
        out.append((dx, dy, th, s, info[i][0], info[i][1]))
    if verbose:
        print(f"  ECC 稳健化：相关系数不足 {bad} 对，已插值", flush=True)
    return np.array(out), orig_w, orig_h


def _proxy_gray(path, W=PROXY_W):
    full = imread_any(path)
    h, w = full.shape[:2]
    ph = int(round(h / (w / W)))
    g = cv2.resize(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY), (W, ph), interpolation=cv2.INTER_AREA)
    return g.astype(np.float32) / 255.0, w / W


def inspect_track(files):
    """为显式链式配准及 ECC 提供首末帧参考，单独用于漂移提示。"""
    g0, k = _proxy_gray(files[0])
    g1, _ = _proxy_gray(files[-1])
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-7)
    out = {"scale": 1.0, "cc": 0.0, "dx": 0.0, "dy": 0.0, "w": g0.shape[1]}
    try:
        cc, W = cv2.findTransformECC(g0, g1, np.eye(2, 3, dtype=np.float32),
                                     cv2.MOTION_AFFINE, crit, None, 5)
        out.update(scale=float(np.hypot(W[0, 0], W[1, 0])), cc=float(cc),
                   dx=float(W[0, 2] * k), dy=float(W[1, 2] * k))
    except cv2.error:
        pass
    return out


def check_track_against_truth(shifts, info, warn=0.25):
    """把累积轨迹的末帧位移和自检的真值对一下，差太多就提示配准可能挑错层。"""
    if info.get("cc", 0.0) < 0.35:
        print("  配准自检：首末帧互配不收敛，跳过对表（大转向/推近的素材属正常）", flush=True)
        return None
    dx, dy = float(shifts[-1, 0]), float(shifts[-1, 1])
    tdx, tdy = info["dx"], info["dy"]
    norm = max(1.0, math.hypot(tdx, tdy))
    err = math.hypot(dx - tdx, dy - tdy) / norm
    flag = "" if err <= warn else f"  ← 偏差 {err*100:.0f}%，建议换 --reg"
    print(f"  配准自检：轨迹末帧 ({dx:+.0f},{dy:+.0f}) vs 首末帧互配 ({tdx:+.0f},{tdy:+.0f})"
          f"{flag}", flush=True)
    return err


def _pava(y):
    """保序回归（PAVA）：在最小二乘意义下找一条单调不减的曲线去贴近 y。"""
    y = np.asarray(y, np.float64)
    val, wt, cnt = [], [], []
    for v in y:
        w = 1.0
        c = 1
        while val and val[-1] > v:
            pv, pw, pc = val.pop(), wt.pop(), cnt.pop()
            v = (pv * pw + v * w) / (pw + w)
            w = pw + w
            c += pc
        val.append(float(v)); wt.append(w); cnt.append(c)
    out = []
    for v, c in zip(val, cnt):
        out.extend([v] * c)
    return np.array(out)


def monotone_path(scale, min_run=25, smooth=6.0, keep=0.85):
    """把已平滑的缩放曲线按「段」拉成单调，去掉前飞里来回的「泵动」（涨—缩—涨）。

    为什么按段：一段航拍常常是「先推近、再转向离开」，缩放本来就是先涨后落。
    整条曲线强行单调会把真实的靠近/远离一起抹掉（实测强行单调要牺牲三成以上的缩放幅度）。
    所以先看趋势（长窗口低通）在哪里换向，把曲线切成若干单向段，每段各自保序拟合。
    往复起伏本身是视差把相似变换带偏出来的——近景楼群和远景天际线不是同一个缩放，
    而相似变换只能取一个缩放，于是它就在两者之间来回摆。

    keep 是阈值：只有拟合后仍能保住原曲线 keep 以上的变化幅度才采用这一段，
    防止把本来就该是平的段落压平过头。
    返回 (曲线, 应用段数)。
    """
    from scipy.ndimage import gaussian_filter1d
    n = len(scale)
    if n < 3 * min_run:
        return scale, 0
    y = np.asarray(scale, np.float64).copy()
    trend = gaussian_filter1d(y, max(min_run, n // 8.0), mode="reflect")
    step = np.diff(trend)

    segs, start = [], 0
    for i in range(1, n):
        cur = step[i - 1] if i - 1 < len(step) else 0.0
        prv = step[i - 2] if i - 2 >= 0 else cur
        if np.sign(cur) != np.sign(prv):
            segs.append((start, i))
            start = i
    segs.append((start, n))
    segs = [(s0, s1) for (s0, s1) in segs if s1 - s0 >= min_run]
    if not segs:
        return scale, 0

    used = 0
    for (s0, s1) in segs:
        part = y[s0:s1]
        span = float(part.max() - part.min())
        if span < 1e-4:
            continue
        inc = (part[-1] - part[0]) >= 0
        fit = _pava(part) if inc else -_pava(-part)
        if abs(float(fit[-1] - fit[0])) < keep * span:   # 拟合把真变化也压掉了，不要
            continue
        y[s0:s1] = fit
        used += 1
    if used == 0:
        return scale, 0
    y = gaussian_filter1d(y, smooth, mode="reflect")
    return y, used


def stabilized_path(shifts, a):
    """算「交付给渲染的那条轨迹」：中值去跳点 → 分轴低通 → 缩放单调化（→ 可选平移匀化）。"""
    sm = smooth_path(shifts, a.smooth, median=getattr(a, "median", 5), sigma_rs=getattr(a, "smooth_rs", 0) or None)
    if not getattr(a, "no_scale_monotone", False):
        sm[:, 3], applied = monotone_path(sm[:, 3])
        if applied:
            print("  缩放单调化：已应用（本段是单向推近/拉远）", flush=True)
    if getattr(a, "pan_ease", False):
        sm, dev = ease_pan(sm)
        print(f"  平移匀化：把不匀速的走位拉成等速（最大偏离 {dev:.1f} px，原生尺度）", flush=True)
    return sm


def ease_pan(sm):
    """把平移路径换成 smoothstep 匀化曲线：起收各留缓动，中段匀速。

    高斯低通只能削「快抖」，对「走着走着停一秒再走」这种速度顿挫无能为力——
    那是低频的，滤不掉。取景起点和终点不动，中间按 3t²−2t³ 重铺，
    速度曲线就变成一条光滑的单峰，眼睛读到的就是「稳」。
    返回 (新路径, 最大偏离 px)。
    """
    out = sm.copy()
    n = len(out)
    if n < 8:
        return out, 0.0
    t = np.linspace(0.0, 1.0, n)
    s = 3.0 * t * t - 2.0 * t * t * t
    dev = 0.0
    for ax in (0, 1):
        a0, a1 = float(out[0, ax]), float(out[-1, ax])
        model = a0 + (a1 - a0) * s
        dev = max(dev, float(np.abs(model - out[:, ax]).max()))
        out[:, ax] = model
    return out, dev


def smooth_path(shifts, sigma, median=0, sigma_rs=None):
    """轨迹低通：先中值去单帧跳点，再高斯平滑。

    单帧跳点（一两帧的累积位移突然多出几像素）用高斯平不掉——高斯会把这点误差
    摊成前后十几帧的「嗡嗡」晃动，看起来就是用户说的那种抖。中值窗先把它剔掉，
    再低通就干净了。边界做局部线性拟合：匀速平移在两端不会被抹成「软起软收」。

    旋转和缩放单独用更长的窗口 sigma_rs：
    广角前飞里 1% 的缩放误差在画幅边缘就是 10 px 的位移，而真实的推近速度是平滑的，
    所以这两根轴几乎没有「必须保留的高频」，可以放心压得更狠。实测 400 帧前飞素材：
    缩放残余（边缘位移）σ18 → 5.0 px，σ35 → 3.9 px。平移不一样，压太狠会把运镜抹软。
    """
    from scipy.ndimage import median_filter
    out = shifts.copy().astype(np.float64)
    if median and median >= 3:
        out = median_filter(out, size=(int(median) | 1, 1), mode="nearest")
    sr = max(1.0, sigma if sigma_rs is None else float(sigma_rs))
    for c in range(4):
        s = max(1.0, sigma) if c < 2 else sr
        out[:, c] = _trend(out[:, c], s)
    return out


def fit_crop(orig_w, orig_h, Clist, out_w, out_h, margin=8):
    """二分出最大的裁切窗口，使每一帧的采样窗都落在原画面内。"""
    aspect = out_w / out_h
    lo, hi, best = 0.20, 1.0, None
    for _ in range(24):
        mid = (lo + hi) / 2.0
        cw = int(orig_w * mid) // 2 * 2
        ch = int(cw / aspect) // 2 * 2
        if ch > orig_h:
            hi = mid
            continue
        x0, y0 = (orig_w - cw) // 2, (orig_h - ch) // 2
        corners = np.array([[x0, y0, 1], [x0 + cw, y0, 1],
                            [x0, y0 + ch, 1], [x0 + cw, y0 + ch, 1]], np.float64).T
        ok = True
        for C in Clist:
            p = (C @ corners)[:2]
            if (p[0].min() < margin or p[1].min() < margin
                    or p[0].max() > orig_w - margin or p[1].max() > orig_h - margin):
                ok = False
                break
        if ok:
            lo, best = mid, (cw, ch, x0, y0)
        else:
            hi = mid
    if best is None:
        raise SystemExit("轨迹偏移过大，画面无法容纳；减小 --smooth 或缩短序列")
    if best[0] < out_w or best[1] < out_h:
        raise SystemExit(f"平滑后可用画幅只有 {best[0]}x{best[1]}，不够 {out_w}x{out_h}；"
                         f"减小 --smooth 或降低输出分辨率")
    return best


# ---------------------------------------------------------------- 去闪


def _srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.clip(x, 0, 1), 1 / 2.4) - 0.055)


def _photo_proxy(path, pw):
    if isinstance(path, tl_media.Frame):
        return path.photo(pw)
    # JPEG 解码时先缩小，避免把每张全尺寸图读入浮点数组。
    small = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_REDUCED_COLOR_2)
    if small is None:
        raise RuntimeError(f"无法解码: {path}")
    h, w = small.shape[:2]
    bgr = cv2.resize(small, (pw, round(pw*h/w)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lin = cv2.LUT(bgr, _srgb_to_lin(np.arange(256, dtype=np.float32)/255))
    return gray, cv2.GaussianBlur(lin, (0, 0), 3.0)


def _matches(prev, curr, points, win=25):
    opts = dict(winSize=(win, win), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 24, 0.005))
    q, ok, _ = cv2.calcOpticalFlowPyrLK(prev, curr, points, None, **opts)
    r, back, _ = cv2.calcOpticalFlowPyrLK(curr, prev, q, None, **opts)
    valid = (ok.ravel() & back.ravel()).astype(bool)
    valid &= np.linalg.norm(points-r, axis=1) < 0.65
    valid &= ((q > 5) & (q < np.array(curr.shape[::-1])-6)).all(axis=1)
    return points[valid], q[valid]


def _grid(roi, w, h, nx, ny):
    x0, y0, x1, y1 = roi
    x = (x0 + (np.arange(nx)+0.5)*(x1-x0)/nx)*(w-1)
    y = (y0 + (np.arange(ny)+0.5)*(y1-y0)/ny)*(h-1)
    return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2).astype(np.float32)


def _exposure_step(prev, curr, points, sides=None):
    if sides is not None:
        sides.append((np.nan, np.nan))
    # 在同一地物上测相邻帧的光度比。局部光流只用于取样，不变形画面。
    p, q = _matches(prev[0], curr[0], points, 19)
    if len(p) < 16:
        return np.zeros(3)
    def sample(img, xy):
        return cv2.remap(img, xy[:, None, :], None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)[:, 0]
    a, b = sample(prev[1], p), sample(curr[1], q)
    weights = np.array([0.0722, 0.7152, 0.2126])
    ya, yb = a @ weights, b @ weights
    valid = (np.minimum(ya, yb) > 0.009) & (np.maximum(a,b).max(axis=1) < 0.94)
    if valid.sum() < 16:
        return np.zeros(3)
    dy = np.log2(yb[valid] / ya[valid])
    if sides is not None:
        left = p[valid, 0] < points[:, 0].mean()
        if min(left.sum(), (~left).sum()) >= 12:
            sides[-1] = (np.median(dy[left]), np.median(dy[~left]))
    median = np.median(dy)
    agree = np.abs(dy-median) < max(0.015, 2.5*np.median(np.abs(dy-median)))
    dc = np.log2((b[valid][agree]+0.001)/(a[valid][agree]+0.001))
    db, dg, dr = np.median(dc, axis=0)
    return np.array([np.median(dy[agree]), dr-dg, db-dg])


def _trend(x, sigma):
    """局部线性回归，首尾也能保留匀速变化。"""
    from scipy.ndimage import gaussian_filter1d
    x = np.asarray(x, dtype=np.float64)
    if sigma <= 0 or len(x) < 3:
        return x.copy()
    t = np.linspace(-1, 1, len(x))
    def blur(v):
        return gaussian_filter1d(v, sigma, axis=0, mode="constant")
    w = blur(np.ones_like(t))
    m = blur(t)/w
    var = np.maximum(blur(t*t)/w-m*m, 1e-12)
    z = np.asarray(x).reshape(len(x), -1)
    avg = blur(z)/w[:, None]
    cov = blur(t[:, None]*z)/w[:, None]-m[:, None]*avg
    return (avg + cov*((t-m)/var)[:, None]).reshape(x.shape)


def measure_flicker(files, shifts, roi, sigma=10.0, limit=0.5, pw=720, strength=1.0, sides=None):
    """积分邻帧曝光增量，去掉慢趋势，只校正全局一致的短期明暗及色偏。"""
    prev = _photo_proxy(files[0], pw)
    points = _grid(roi, pw, len(prev[0]), 36, 20)
    steps = [np.zeros(3)]
    for p in files[1:]:
        curr = _photo_proxy(p, pw)
        steps.append(_exposure_step(prev, curr, points, sides))
        prev = curr
    curve = np.cumsum(steps, axis=0)
    y = curve[:, 0]
    ev = np.clip(_trend(y, sigma)-y, -limit, limit)
    color = curve[:, 1:]
    rb = np.clip(0.7*(_trend(color, min(8, sigma))-color), -0.02, 0.02)
    # 色偏补偿对中性灰保持亮度，防止白平衡修正再次引入闪烁。
    rgb = np.column_stack([rb[:, 0], np.zeros_like(ev), rb[:, 1]])
    offset = np.log2(np.exp2(rgb) @ np.array([0.2126, 0.7152, 0.0722]))
    corr = rgb + (ev-offset)[:, None]
    return (corr*strength).astype(np.float32), y, ev*strength


def apply_ev(img, ev3):
    """对 8 位输入以线性光 LUT 应用 RGB 增益。"""
    lin = _srgb_to_lin(np.arange(256, dtype=np.float32)/255)
    g = np.exp2(np.asarray(ev3, np.float32)[::-1])
    # 不到一个码值的校正也应在局部均值中可见。三个通道共用固定的
    # 8×8 有序抖动阈值，避免每帧重新生成噪点或引入彩噪。
    lut = (_lin_to_srgb(lin[:, None]*g)*255).astype(np.float32)
    vals = cv2.LUT(img, lut[:, None, :])
    tile = np.array([[0, 2], [3, 1]], np.float32)
    mat = tile
    for _ in range(2):
        mat = np.kron(mat, np.ones((2, 2), np.float32)) + mat.size*np.tile(tile, mat.shape)
    threshold = (mat+0.5)/64-0.5
    h, w = img.shape[:2]
    noise = np.tile(threshold, ((h+7)//8, (w+7)//8))[:h, :w]
    vals += noise[:, :, None]
    return cv2.convertScaleAbs(vals)


# ---------------------------------------------------------------- 主流程
def _similarity_step(p, q, w, h):
    """均匀网格上的稳健相似变换。保留整幅图共同发生的瞬时跳动。"""
    if len(p) < 24:
        return None
    u = p.astype(np.float64)-[(w-1)/2, (h-1)/2]
    v = q.astype(np.float64)-p
    weight = np.ones(len(p))
    for _ in range(6):
        wt = weight[:, None]/weight.sum()
        a, b = np.sum(wt*u, axis=0), np.sum(wt*v, axis=0)
        x, y = u-a, v-b
        den = np.sum(wt*x*x)
        if den < 1:
            return None
        ds = np.sum(wt*x*y)/den
        dr = np.sum(weight*(x[:, 0]*y[:, 1]-x[:, 1]*y[:, 0]))/(weight.sum()*den)
        D = np.array([[ds, -dr], [dr, ds]])
        d = b-D@a
        err = np.linalg.norm(v-u@D.T-d, axis=1)
        weight = 1/(1+(err/max(0.2, 1.5*np.median(err)))**2)
    return (*d, math.degrees(math.atan2(dr, 1+ds)), math.hypot(1+ds, dr))


class GridTrackingError(SystemExit):
    """区域光流丢失，可用其他配准器重试。"""


def measure_grid(files, roi, monitor=None):
    """每帧重新均匀取点，避免长链集中在少数楼顶。每帧只用一张全局变换。"""
    prev = None
    steps, quality = [], []
    for i, path in enumerate(files):
        img = imread_any(path)
        if monitor is not None:
            monitor.observe(i, img)
        if prev is None:
            h, w = img.shape[:2]
            k = w/PROXY_W
            ph = round(h/k)
            pts = _grid(roi, PROXY_W, ph, 52, 26)
        if img.shape[:2] != (h, w):
            raise SystemExit(f"第 {i+1} 帧尺寸与首帧不一致")
        g = cv2.cvtColor(cv2.resize(img, (PROXY_W, ph), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        if prev is None:
            steps.append((0, 0, 0, 1))
            quality.append((len(pts), 1.0))
        else:
            p, q = _matches(prev, g, pts, 33)
            step = _similarity_step(p, q, PROXY_W, ph)
            if step is None:
                raise GridTrackingError(f"第 {i+1} 帧有效跟踪点不足，请调整 --roi 或改用 --reg lk")
            steps.append(step)
            quality.append((len(p), len(p)/len(pts)))
        prev = g
        if (i+1) % 50 == 0:
            print(f"  网格光流 {i+1}/{len(files)}", flush=True)
    shifts = _integrate(steps, k, w, h)
    return np.column_stack([shifts, quality]), w, h


def _integrate(steps, k, w, h):
    T = np.eye(3)
    out = []
    for step in steps:
        T = _A_of(step, PROXY_W, round(h/k)) @ T
        out.append(_params_from_T(T, k, w, h))
    out = np.array(out)
    out[:, 2] = np.degrees(np.unwrap(np.radians(out[:, 2])))
    return out


def inspect_plan(files, a):
    """仅抽样，不渲染。显式模式始终优先于识别结果。"""
    try:
        info = inspect_motion(files, a.roi)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    mode = info["mode"] if a.mode == "auto" else a.mode
    if a.mode == "static" or (a.mode == "moving" and a.reg != "auto"):
        info["roi"] = a.roi or [0.05, 0.40, 0.95, 0.78]
    info["selected_mode"] = mode
    if mode == "moving":
        # 稳定地物足够时优先区域光流。全画面近似刚性且没有指定区域时可选 ECC。
        reg = a.reg
        if reg == "auto":
            if info.get("inlier_ratio", 0) < 0.08:
                reg = "lk"
            elif (a.roi is None and info.get("scale_ratio", 2) < 1.008
                  and info.get("rotation_span_deg", 90) < 2
                  and info.get("residual_px", 10) < 0.35 and info["roi"][1] <= 0.2
                  and info.get("span_px", 999) < 120):
                reg = "ecc"
            else:
                reg = "grid"
        info["reg"] = reg
        turn = info.get("rotation_span_deg", 0) > 6
        zoom = info.get("scale_ratio", 1) > 1.045
        target = 22 if turn else 24 if zoom else 26
        default = 15 if a.mode == "moving" and a.reg != "auto" else min(target, max(2, len(files)//6))
        info["smooth"] = a.smooth if a.smooth is not None else default
    return info


def cmd_inspect(a):
    files = open_sequence(a)
    info = inspect_plan(files, a)
    info["input"] = a.input_info
    info["scene"] = scene_grade.analyze(files, a)
    print(json.dumps(info, ensure_ascii=False, indent=2))


def prepare(files, a):
    a.automatic = a.mode == "auto"
    a.auto_smooth = a.smooth is None
    a.auto_reg = a.reg == "auto"
    if a.automatic or (a.mode == "moving" and a.auto_reg):
        info = inspect_plan(files, a)
    else:
        info = dict(selected_mode=a.mode, kind="手动指定", frames=len(files),
                    roi=a.roi or [0.05, 0.40, 0.95, 0.78])
    print("模式选择", json.dumps(info, ensure_ascii=False), flush=True)
    if info["selected_mode"] == "uncertain":
        raise SystemExit(f"需要确认拍摄类型（{info['kind']}）。相机是否有意移动？"
                         "固定机位用 --mode static，移动运镜用 --mode moving。")
    info["input"] = a.input_info
    info["scene"] = scene_grade.analyze(files, a)
    print("调色场景", json.dumps(info["scene"], ensure_ascii=False), flush=True)
    a.plan = info
    a.mode = info["selected_mode"]
    a.roi = info["roi"]
    a.reg = info.get("reg", a.reg)
    a.smooth = info.get("smooth", a.smooth if a.smooth is not None else 15.0)
    if a.automatic and a.mode == "moving" and info.get("rotation_span_deg", 0) > 6:
        a.no_scale_monotone = True
    # 未知场景不要把车流、树叶或水面做时域平均。只有显式锁定时才启用。
    if a.automatic and a.mode == "static" and not getattr(a, "band", None):
        a.no_lock = True


def exposure_plan(files, shifts, a):
    if getattr(a,"city_monitor",None) is not None:
        a.city_monitor.finish(a)
    if getattr(a, "grade", None) and a.grade.use_regions:
        print("run 时按 look.static 在增稳后的画幅测量，跳过自动去闪。")
        return None
    if a.deflicker is False:
        a.plan.update(deflicker="手动关闭", strength=0.0)
        return None
    auto = a.deflicker is None and a.defl_strength is None
    strength = 1.0 if a.defl_strength is None else a.defl_strength
    sides = [] if auto else None
    corr, ys, ev = measure_flicker(files, shifts, a.roi, a.defl_sigma, a.defl_limit,
                                  strength=strength, sides=sides)
    if auto:
        strength, note = flicker_strength(sides)
        corr *= strength
        ev *= strength
        a.plan["deflicker"] = note
    else:
        a.plan["deflicker"] = "手动指定"
    if hasattr(a,"light_guard"):
        corr *= a.light_guard[:,None]
        ev *= a.light_guard
    a.defl_strength = strength
    a.plan["strength"] = strength
    print(f"去闪 {a.plan['deflicker']}，强度 {strength:.2f}，相对曝光逐帧变化 σ "
          f"{np.diff(ys).std():.4f} → {np.diff(ys+ev).std():.4f} EV，"
          f"最大校正 {np.abs(ev).max():.3f} EV", flush=True)
    return (corr, ys, ev) if strength > 0 else None


def flicker_strength(sides):
    """只响应跨区域同步的高频亮度变化，避免单边车灯或构图变化引起全局校正。"""
    if len(sides) < 6:
        return 0.0, "有效帧不足"
    z = np.asarray(sides)
    valid = np.isfinite(z).all(axis=1)
    if valid.mean() < 0.65:
        return 0.0, "跨区域测光不足"
    high = (np.nan_to_num(z) - _trend(np.nan_to_num(z), 4))[valid]
    x, y = high.T
    power = np.mean(x*y)
    overlap = 2*power / max(1.e-10, np.mean(x*x+y*y))
    rms = math.sqrt(max(0, power))
    note = f"左右区域同步波动 {rms:.4f} EV，一致性 {overlap:.2f}"
    if rms < 0.003 or overlap < 0.40:
        return 0.0, note
    return round(float(np.clip(rms/0.007, 0.40, 1.0)), 2), note


def trajectory(shifts, w, h, a, out_w, out_h):
    """自动窗口过度裁切时缩短窗口再试，显式窗口保持原值。"""
    measured = np.array([_A_of(row, w, h) for row in shifts])
    while True:
        sm = stabilized_path(shifts, a)
        target = np.array([_A_of(row, w, h) for row in sm])
        correction = measured @ np.linalg.inv(target)
        try:
            crop = fit_crop(w, h, correction, out_w, out_h)
        except SystemExit:
            if not a.auto_smooth or a.smooth <= 3 or w <= out_w or h <= out_h:
                raise
        else:
            if not a.auto_smooth or crop[0]/w >= 0.88 or a.smooth <= 3:
                return correction, crop
        a.smooth = max(3, int(a.smooth*0.7))
        print(f"缩短自动平滑窗口至 {a.smooth} 帧，重新计算安全画幅", flush=True)


def moving_track(files, a):
    if a.reg == "grid":
        try:
            return "grid", *measure_grid(files, a.roi, monitor=a.city_monitor)
        except GridTrackingError as exc:
            if not a.auto_reg:
                raise
            print(f"{exc}，自动回退到链式配准", flush=True)
            return "lk", *measure_chain(files, a.roi, a.redetect, monitor=a.city_monitor)
    info = inspect_track(files)
    reg = a.reg
    if reg == "ecc":
        print("  配准方式：逐对 ECC 全画幅（吃重复纹理/流云更稳）+ 长基线锚定", flush=True)
        shifts, orig_w, orig_h = measure_ecc(files, a.roi,
                                             motion=getattr(a, "ecc_motion", "euclidean"),
                                             redetect=a.redetect, monitor=a.city_monitor)
    else:
        shifts, orig_w, orig_h = measure_chain(files, a.roi, a.redetect, monitor=a.city_monitor)
    check_track_against_truth(shifts, info)
    return reg, shifts, orig_w, orig_h


def static_track(files, a, collect_samples):
    rows = None
    if a.row_stabilize:
        if __package__:
            from .static_rows import RowStabilizer
        else:
            from static_rows import RowStabilizer
        rows = RowStabilizer(len(files))
    shifts, w, h, samples = measure(files, a.roi, collect_samples, rows, monitor=a.city_monitor)
    if rows is not None:
        accepted = sum(check["accepted"] for check in rows.checks)
        print(f"固定镜头分行补偿：{accepted}/{len(rows.checks)} 个窗口通过验证", flush=True)
        a.plan["row_stabilization"] = dict(active=rows.active, windows=rows.checks)
        if not rows.active:
            rows = None
    else:
        a.plan["row_stabilization"] = dict(active=False, disabled=True)
    return shifts, w, h, samples, rows


def cmd_run(a):
    src = a.source.resolve()
    outdir = a.out.resolve()
    if src == outdir or src in outdir.parents:
        raise SystemExit("输出目录不能放在源素材里，原始素材必须保持原样")

    files = open_sequence(a)
    grade = a.grade

    prepare(files, a)
    outdir.mkdir(parents=True, exist_ok=True)
    out_w = a.width
    out_h = a.height or int(round(out_w * 9 / 16))
    if a.no_master and a.panel_mode == "source" and (a.mode == "moving" or a.no_lock):
        # 只生成对比片时，不需要为未生成的 4K 母版预留画幅。
        out_w, out_h = 1920, 1080
    out_h = out_h // 2 * 2

    print(f"源目录 {src}\n帧数 {len(files)}  目标 {out_w}x{out_h} @ {a.fps}fps")

    print("阶段1/4 配准 ...", flush=True)
    moving = a.mode == "moving"
    rows = None
    if moving:
        reg, shifts, orig_w, orig_h = moving_track(files, a)
        samples = []
        if not a.no_lock:
            print("  移动延时不做山体锁帧（构图在变，静态天际线掩膜无意义），已自动关闭")
        a.no_lock = True
    else:
        shifts, orig_w, orig_h, samples, rows = static_track(files, a, not a.no_lock)
    dxs, dys = shifts[:, 0], shifts[:, 1]
    print(f"  位移 dx [{dxs.min():+.2f},{dxs.max():+.2f}]  dy [{dys.min():+.2f},{dys.max():+.2f}] (原始像素)")

    # 保留实测轨迹用于补偿，只在目标运镜上平滑。
    corr = None
    exposure = exposure_plan(files, shifts, a)
    if a.city_monitor is not None:
        np.savetxt(outdir / "city_light.csv",
                   np.c_[np.arange(len(files)), a.light_guard, a.lock_guard],
                   delimiter=",", header="frame,deflicker_multiplier,lock_multiplier",
                   comments="", fmt=["%d","%.6f","%.6f"])
    if exposure is not None:
        corr, yser, evser = exposure
        np.savetxt(outdir / "exposure.csv", np.c_[np.arange(len(files)), yser, evser, corr],
                   delimiter=",", header="frame,relative_ev,delta_ev,red,green,blue", comments="")

    # 画幅
    thetas, scales = shifts[:, 2], shifts[:, 3]
    Clist = None
    if moving:
        # 对比片可缩放到面板尺寸，只有交付母版才要求原生分辨率。
        need_w, need_h = (16, 9) if a.no_master and a.panel_mode == "source" else (out_w, out_h)
        Clist, (crop_w, crop_h, x0, y0) = trajectory(shifts, orig_w, orig_h, a, need_w, need_h)
        cx_, cy_ = (orig_w - 1) / 2.0, (orig_h - 1) / 2.0
        cdx = np.array([C[0, 0] * cx_ + C[0, 1] * cy_ + C[0, 2] - cx_ for C in Clist])
        cdy = np.array([C[1, 0] * cx_ + C[1, 1] * cy_ + C[1, 2] - cy_ for C in Clist])
        max_sx, max_sy = float(np.abs(cdx).max()), float(np.abs(cdy).max())
        print(f"  轨迹平滑 窗口 {a.smooth} 帧   修正 dx [{cdx.min():+.1f},{cdx.max():+.1f}]"
              f" dy [{cdy.min():+.1f},{cdy.max():+.1f}] px")
    else:
        # 固定延时：抠掉最大位移 + 边距，保持 16:9
        # 旋转与缩放会让画幅四角额外外扩，边距必须跟着加，否则会采样到画面外
        rot_extra = 0.5 * math.hypot(orig_w, orig_h) * abs(np.radians(thetas)).max()
        scale_extra = 0.5 * max(orig_w, orig_h) * max(0.0, scales.max() - 1.0, 1.0 - scales.min())
        margin = MARGIN
        if rows is not None:
            # 预留分行补偿的采样边距，超高分辨率素材按原图比例换算。
            bound = np.abs(rows.path).sum(axis=2).max()
            margin = max(margin, math.ceil(3 + math.sqrt(2)*bound*orig_w/rows.width*scales.max()))
        max_sx = max(abs(dxs.min()), abs(dxs.max())) + margin + rot_extra + scale_extra
        max_sy = max(abs(dys.min()), abs(dys.max())) + margin + rot_extra + scale_extra
        avail_w = orig_w - 2 * max_sx
        avail_h = orig_h - 2 * max_sy
        if avail_w / avail_h > 16 / 9:
            crop_h = avail_h
            crop_w = crop_h * 16 / 9
        else:
            crop_w = avail_w
            crop_h = crop_w * 9 / 16
        crop_w, crop_h = int(crop_w) // 2 * 2, int(crop_h) // 2 * 2
        x0, y0 = (orig_w - crop_w) // 2, (orig_h - crop_h) // 2
    extra = float(getattr(a, "zoom_extra", 1.0) or 1.0)
    if extra > 1.0001:
        ax_, ay_ = getattr(a, "zoom_anchor", (0.5, 0.5))
        nw = int(crop_w / extra) // 2 * 2
        nh = int(crop_h / extra) // 2 * 2
        px, py = x0 + crop_w * ax_, y0 + crop_h * ay_
        nx = int(round(px - nw * ax_))
        ny = int(round(py - nh * ay_))
        nx = max(0, min(nx, orig_w - nw))
        ny = max(0, min(ny, orig_h - nh))
        print(f"  额外推近 {extra:.2f}x（锚点 {ax_:.2f},{ay_:.2f}）: "
              f"{crop_w}x{crop_h} -> {nw}x{nh}", flush=True)
        crop_w, crop_h, x0, y0 = nw, nh, nx, ny
    sx, sy = crop_w / out_w, crop_h / out_h
    print(f"阶段2/4 裁切 {crop_w}x{crop_h} at ({x0},{y0}) -> {out_w}x{out_h}")

    # 山体掩膜
    if a.no_lock:
        alpha = None
    else:
        med_all, skyline, alpha_all = build_mask(samples, band=a.band)
        # 掩膜在整帧坐标系里算的，必须按裁切窗口重投影，否则锁帧区域整体偏移
        k = alpha_all.shape[1] / orig_w
        cx0, cy0 = int(round(x0 * k)), int(round(y0 * k))
        cx1, cy1 = cx0 + int(round(crop_w * k)), cy0 + int(round(crop_h * k))
        med = med_all[cy0:cy1, cx0:cx1]
        alpha = cv2.resize(alpha_all[cy0:cy1, cx0:cx1], (out_w, out_h),
                           interpolation=cv2.INTER_LINEAR)[:, :, None]
        cv2.imwrite(str(outdir / "median-reference.jpg"), med, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        cv2.imwrite(str(outdir / "mountain-mask.png"), (alpha * 255).astype(np.uint8))
        prev = med_all.copy()
        for x in range(prev.shape[1]):
            cv2.circle(prev, (x, int(skyline[x])), 1, (0, 255, 0), -1)
        if a.band:
            for yy in (int(a.band[0] * prev.shape[0]), int(a.band[1] * prev.shape[0])):
                cv2.line(prev, (0, yy), (prev.shape[1] - 1, yy), (0, 200, 255), 2)
        cv2.imwrite(str(outdir / "skyline-preview.jpg"), prev, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        mode = f"条带 {a.band[0]:.2f}–{a.band[1]:.2f}" if a.band else "全山体"
        print(f"  掩膜覆盖 {100*alpha.mean():.1f}%（{mode} 锁帧区域）")

    ctr = np.array([(orig_w - 1) / 2.0, (orig_h - 1) / 2.0])
    Scrop = np.array([[sx, 0, x0], [0, sy, y0], [0, 0, 1]], np.float64)
    mats = None if Clist is None else [(C @ Scrop)[:2] for C in Clist]

    def frame_matrix(i):
        """输出像素 -> 第 i 帧源像素的完整相似变换（旋转 + 缩放 + 平移）。"""
        th = np.radians(float(shifts[i][2]))
        sc = float(shifts[i][3])
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) * sc
        A = np.eye(3)
        A[:2, :2] = R
        A[:2, 2] = ctr + np.array([shifts[i][0], shifts[i][1]]) - R @ ctr
        return (A @ Scrop)[:2]

    def align_frame(k, full=None):
        if full is None:
            full = files[k].linear()
        if full.shape[:2] != (orig_h, orig_w):
            raise SystemExit(f"第 {k} 帧尺寸与首帧不一致")
        M = mats[k] if mats is not None else frame_matrix(k)
        if rows is not None:
            return rows.warp(full, M, Scrop, out_w, out_h, k)
        return cv2.warpAffine(full, M, (out_w, out_h),
                              flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REFLECT_101)

    if grade:
        grade.prepare(a, outdir, align_frame, corr, out_w, out_h)
    reference = scene_grade.ReferenceGrade(a, files, outdir) if a.references else None

    # 编码器
    ff = ffmpeg_exe(a.ffmpeg)
    master = outdir / f"master-{out_w}x{out_h}-{int(a.fps)}p.mp4"
    common_out = ["-c:v", "libx264", "-preset", a.preset,
                  "-profile:v", "high10", "-level", str(a.level),
                  "-pix_fmt", "yuv420p10le",
                  "-b:v", a.bitrate, "-maxrate", a.bitrate, "-bufsize", "240M",
                  "-g", str(int(a.fps) * 2),
                  "-color_primaries", "bt709", "-color_trc", "bt709",
                  "-colorspace", "bt709", "-color_range", "tv",
                  "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                  "-movflags", "+faststart", str(master)]
    vf_in = "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p10le"
    p_master = None
    if not a.no_master:
        p_master = subprocess.Popen([ff, "-y", "-v", "error",
                                     "-f", "rawvideo", "-pix_fmt", "bgr48le" if grade else "bgr24",
                                     "-s", f"{out_w}x{out_h}", "-r", str(a.fps), "-i", "-",
                                     "-vf", vf_in] + common_out,
                                    stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    cw, ch = 1920, 1080
    cmp_enc = {}
    if not a.no_compare:
        f_big, f_small = _font(30), _font(22)
        modes = ["source", "resize"] if a.panel_mode == "both" else [a.panel_mode]
        if grade or (rows is not None and a.panel_mode == "both"):
            modes = ["resize"]
        for pm in modes:
            if pm == "source" and (alpha is not None or rows is not None):
                # 锁帧需要逐帧混合，原图面积滤波无法复现，退回从成片缩
                print("  锁帧或分行补偿时，对比片下栏取自处理画面")
                pm = "resize"
                if pm in cmp_enc:
                    continue
            fn = "compare-1080p.mp4" if len(cmp_enc) == 0 else "compare-1080p-from4k.mp4"
            cmp_path = outdir / fn
            # 细密纹理中的弱亮度变化易受帧间压缩影响。高质量评测时给编码器额外余量。
            rate = (["-crf", "14", "-maxrate", "65M", "-bufsize", "90M",
                     "-x264-params", "mbtree=0:aq-mode=2"] if a.compare_hq else
                    ["-crf", "17", "-maxrate", "30M", "-bufsize", "60M"])
            cmp_enc[pm] = (subprocess.Popen(
                [ff, "-y", "-v", "error",
                 "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{cw}x{ch*2}", "-r", str(a.fps), "-i", "-",
                 "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
                 "-c:v", "libx264", "-preset", a.preset, *rate,
                 "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                 "-color_trc", "bt709", "-colorspace", "bt709",
                 "-movflags", "+faststart", str(cmp_path)],
                stdin=subprocess.PIPE, stderr=subprocess.PIPE), cmp_path)
    p_cmp = bool(cmp_enc)

    print(f"阶段3/4 {'对齐' if a.no_lock else '对齐 + 锁帧'} + 编码 ...", flush=True)
    half = 0 if a.no_lock else a.win // 2
    q = deque()
    acc = None
    nxt = 0

    def render(k):
        full = files[k].linear() if grade else imread_any(files[k])
        preview_only = p_master is None and alpha is None and set(cmp_enc) == {"source"}
        aligned = None if preview_only else align_frame(k, full)
        if grade:
            aligned = grade.apply(aligned, k)
            if reference:
                aligned = reference.apply(aligned, k)
        elif corr is not None and aligned is not None:
            aligned = apply_ev(aligned, corr[k])
        panels = {}
        if p_cmp:
            # 上栏永远是「原始零处理」：只按同一裁切窗口切、不 warp、不校正
            raw = full[y0:y0 + crop_h, x0:x0 + crop_w]
            panels["raw"] = cv2.resize(raw, (1920, 1080), interpolation=cv2.INTER_AREA)
            if grade:
                # The source gets only the fixed base display transform.
                panels["raw"] = cv2.cvtColor(grade.source_table[panels["raw"]], cv2.COLOR_RGB2BGR)
            if "resize" in cmp_enc:
                panels["resize"] = panels["raw"]
            if "source" in cmp_enc:
                # 先按输出比例面积滤波，避免高楼窗格直接缩采时出现摩尔纹和明暗爬动。
                # 像素中心和 resize 的半像素约定对齐。
                pw, ph = round(orig_w*cw/crop_w), round(orig_h*ch/crop_h)
                src_small = cv2.resize(full, (pw, ph), interpolation=cv2.INTER_AREA)
                kx, ky = pw/orig_w, ph/orig_h
                S = np.array([[kx, 0, (kx-1)/2], [0, ky, (ky-1)/2], [0, 0, 1]])
                P = np.array([[crop_w/cw, 0, x0+(crop_w/cw-1)/2],
                              [0, crop_h/ch, y0+(crop_h/ch-1)/2], [0, 0, 1]])
                C = Clist[k] if moving else _A_of(shifts[k], orig_w, orig_h)
                panels["source"] = cv2.warpAffine(
                    src_small, (S @ C @ P)[:2], (cw, ch),
                    flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_REFLECT_101)

                if corr is not None:
                    panels["source"] = apply_ev(panels["source"], corr[k])
        return aligned, panels

    def pull(k):
        nonlocal nxt, acc
        k = min(k, len(files) - 1)
        while nxt <= k:
            f4k, pan = render(nxt)
            q.append((f4k, pan))
            if alpha is not None:
                acc = f4k.astype(np.uint32 if grade else np.uint16) if acc is None else acc + f4k
            nxt += 1

    for i in range(len(files)):
        pull(i + half)
        cnt = len(q)
        center = q[i - (nxt - cnt)][0]
        if alpha is None:
            out = center
        else:
            mean = acc.astype(np.float32) / cnt
            blend = alpha if a.city_monitor is None else alpha * a.lock_guard[i]
            out = np.clip(center.astype(np.float32) * (1 - blend) + mean * blend,
                          0, 65535 if grade else 255).astype(center.dtype)
        if p_master is not None:
            try:
                p_master.stdin.write(out.tobytes())
            except BrokenPipeError:
                break

        if p_cmp:
            raw_panels = q[i - (nxt - cnt)][1]
            top = tag_panel(np.ascontiguousarray(raw_panels["raw"]).copy(),
                            "原始素材", f"{i+1:03d} / {len(files)}", f_big, f_small)
            lock_tag = "增稳" if alpha is None else "增稳 + 山体锁定"
            if corr is not None or (grade and grade.use_regions and grade.strength > 0):
                lock_tag = "去闪 + " + lock_tag
            if grade:
                lock_tag += " + 调色" if a.look or reference else " + 显影"
            for pm, (proc, _p) in cmp_enc.items():
                if pm == "resize":
                    bot = cv2.resize(out, (1920, 1080), interpolation=cv2.INTER_AREA)
                else:
                    bot = raw_panels.get("source")
                    if bot is None:
                        bot = cv2.resize(out, (1920, 1080), interpolation=cv2.INTER_AREA)
                if grade:
                    bot = cv2.convertScaleAbs(bot, alpha=1 / 257)
                bot = tag_panel(np.ascontiguousarray(bot), lock_tag,
                                f"{i+1:03d} / {len(files)}", f_big, f_small)
                stack = np.vstack([top, bot])
                stack[ch-1:ch+1] = 16
                try:
                    proc.stdin.write(stack.tobytes())
                except BrokenPipeError:
                    pass

        while q and (nxt - len(q)) < (i + 1 - half):
            old = q.popleft()
            if alpha is not None:
                acc = acc - old[0]

        if (i + 1) % 30 == 0 or i + 1 == len(files):
            print(f"  渲染 {i+1}/{len(files)}", flush=True)

    print("阶段4/4 收尾 ...", flush=True)
    closers = [(p_master, "母版")] + [(pr, f"对比片 {p.name}") for pr, p in cmp_enc.values()]
    for proc, name in closers:
        if proc is None:
            continue
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        code = proc.wait()
        if code != 0:
            print(err[-2500:])
            raise SystemExit(f"{name}编码失败 exit={code}")

    # 预览副本：母版是 120 Mbps 10bit，很多机器/手机解不动，播放时掉帧会被当成「抖」。
    # 所以另出一份 4K 8bit、45 Mbps 封顶的 review 文件，专门用来在电脑和手机上看。
    if a.review and not a.no_master:
        rv = outdir / "master-review-4k-45M.mp4"
        print(f"  预览副本: {rv.name}（4K 8bit，码率封顶 45 Mbps）", flush=True)
        r = subprocess.run([ff, "-y", "-v", "error", "-i", str(master),
                            "-c:v", "libx264", "-preset", "medium", "-crf", "21",
                            "-maxrate", "45M", "-bufsize", "90M",
                            "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                            "-color_trc", "bt709", "-colorspace", "bt709",
                            "-movflags", "+faststart", str(rv)],
                           capture_output=True)
        if r.returncode != 0:
            print("  预览副本转码失败：" + r.stderr.decode("utf-8", "replace")[-800:])

    np.savetxt(outdir / "shifts.csv",
               np.c_[np.arange(len(files)), shifts[:, 0], shifts[:, 1], shifts[:, 2], shifts[:, 3]],
               delimiter=",", header="frame,dx,dy,theta_deg,scale", comments="",
               fmt=["%d", "%.4f", "%.4f", "%.5f", "%.7f"])
    if moving:
        a.plan.update(reg=reg, smooth=a.smooth)
    a.plan["crop"] = [crop_w, crop_h, x0, y0]
    a.plan["lock"] = alpha is not None
    if cmp_enc and (a.verify if a.verify is not None else a.automatic):
        print("正在复测对比片 ...", flush=True)
        _, cmp_path = next(iter(cmp_enc.values()))
        qc = check_comparison(cmp_path, a.roi, len(files))
        a.plan["comparison"] = qc
        print("对比片复测", json.dumps(qc, ensure_ascii=False), flush=True)
        if qc["status"] in ("帧数异常", "对比片尺寸异常", "无法解码对比片"):
            raise SystemExit(qc["status"])
    (outdir / "analysis.json").write_text(
        json.dumps(a.plan, ensure_ascii=False, indent=2), encoding="utf-8")
    report = [
        f"源目录: {src}",
        f"帧数: {len(files)}",
        f"母版: " + ("未出（--no-master）" if a.no_master else
                    f"{master.name}  {out_w}x{out_h} @ {a.fps}fps  H.264 High10 / {a.bitrate}"),
        f"裁切: {crop_w}x{crop_h} at ({x0},{y0})   最大补偿 {max_sx:.1f} / {max_sy:.1f} px",
        f"位移: dx [{dxs.min():+.2f},{dxs.max():+.2f}]  dy [{dys.min():+.2f},{dys.max():+.2f}]",
        "模式: " + (f"移动延时（{reg} 配准 + 轨迹平滑 {a.smooth} 帧）"
                    if moving else "固定延时（锚定首帧）"),
        f"旋转: [{thetas.min():+.4f},{thetas.max():+.4f}]°   缩放 [{scales.min():.6f},{scales.max():.6f}]"
        f"（已按相似变换全量补偿）",
        f"山体锁帧: {'关闭' if alpha is None else f'{a.win} 帧滑动平均，覆盖 {100*alpha.mean():.1f}%'}"
        + ("" if alpha is None or not a.band else f"（仅条带 y {a.band[0]:.2f}–{a.band[1]:.2f}）"),
        "去闪: " + (f"按 look.static 测光，强度 {grade.strength}" if grade and grade.use_regions else
                   "关闭" if corr is None else
                   f"开（强度 {a.defl_strength}，σ {a.defl_sigma} 帧，限幅 ±{a.defl_limit} EV，最大校正 {np.abs(evser).max():.3f} EV）"),
        f"对比片: " + ("无" if not p_cmp else "、".join(
            f"{p.name}（{'原图面积滤波' if pm == 'source' else '从成片缩小'}）"
            for pm, (_pr, p) in cmp_enc.items())),
    ]
    if grade:
        report.append(f"输入 {a.input_info['type']}，线性 RGB 调色，SDR 曲线 {a.plan['grade']['curve']}")
    if a.city_monitor is not None:
        city = a.plan["scene"]["city"]
        report.append(f"城市光线 {city['label']}，亮灯保护峰值帧 {[e['peak'] for e in city['events']]}")
    if not moving:
        report.append("分行补偿: " + ("开启" if rows is not None else "未启用"))
    (outdir / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\n完成，全部输出在 {outdir}")


# ---------------------------------------------------------------- probe
def cmd_probe(a):
    src = a.source.resolve()
    files = open_sequence(a)
    prepare(files, a)
    if a.mode == "moving":
        reg, shifts, orig_w, orig_h = moving_track(files, a)

    else:
        shifts, orig_w, orig_h, _, _ = static_track(files, a, False)
    dxs, dys = shifts[:, 0], shifts[:, 1]
    print(f"分辨率 {orig_w}x{orig_h}  帧数 {len(files)}")
    print(f"dx 范围 [{dxs.min():+.2f},{dxs.max():+.2f}]  dy 范围 [{dys.min():+.2f},{dys.max():+.2f}]")
    rt, rty = np.diff(shifts[:, :2], axis=0).T
    rt, rty = rt-_trend(rt, 12), rty-_trend(rty, 12)
    print(f"逐帧跳变 std（去趋势）: dx {rt.std():.2f}px  dy {rty.std():.2f}px（原始像素）")
    drift = np.polyfit(np.arange(len(dys)), dys, 1)[0]
    print(f"dy 趋势 {drift:+.3f} px/帧（累计 {drift*len(dys):+.1f}px，匀速漂移）")
    print(f"配准质量最低 {min(s[5] for s in shifts):.2f}")
    print(f"旋转 范围 [{shifts[:,2].min():+.4f},{shifts[:,2].max():+.4f}]°  "
          f"边缘反向错位 ±{0.5*orig_w*abs(np.radians(shifts[:,2])).max():.2f} px")
    print(f"缩放 变化 {100*(shifts[:,3].max()-shifts[:,3].min()):.3f}%")
    if a.mode == "moving":
        try:
            Clist, (cw, ch, x0, y0) = trajectory(shifts, orig_w, orig_h, a, 3840, 2160)
            print(f"4K 可用裁切 {cw}x{ch} at ({x0},{y0})  占原画幅 {100*cw/orig_w:.1f}%")
        except SystemExit as e:
            print(f"4K 不可行：{e}")
            sm = stabilized_path(shifts, a)
            Clist = [_A_of(r, orig_w, orig_h) @ np.linalg.inv(_A_of(t, orig_w, orig_h))
                     for r, t in zip(shifts, sm)]
        cx_, cy_ = (orig_w - 1) / 2.0, (orig_h - 1) / 2.0
        cdx = np.array([C[0, 0] * cx_ + C[0, 1] * cy_ + C[0, 2] - cx_ for C in Clist])
        cdy = np.array([C[1, 0] * cx_ + C[1, 1] * cy_ + C[1, 2] - cy_ for C in Clist])
        print(f"轨迹平滑 {a.smooth} 帧  需修正 dx [{cdx.min():+.1f},{cdx.max():+.1f}]"
              f"  dy [{cdy.min():+.1f},{cdy.max():+.1f}] px")
    exposure_plan(files, shifts, a)


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="延时增稳 / 山体锁定 / 交付编码")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("source", type=Path, help="图片序列目录（只读）")
        tl_media.add_input(p)
        p.add_argument("--scene", default="auto", choices=("auto","nature","city","stars","neutral"),
                       help="参考图过渡策略，自动识别、自然、城市、星空或按时间平滑")
        p.add_argument("--references", type=Path, help="与原片同名的调色 JPG 或其独立目录")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--roi", nargs=4, type=float, default=None,
                       help="配准用 ROI（归一化 x0 y0 x1 y1），必须落在真实地形上")
        p.add_argument("--mode", choices=("auto", "static", "moving"), default="auto",
                       help="auto=抽样识别，证据不足先确认。static=固定延时（锚定首帧，可锁山）；moving=移动/航拍延时（链式配准 + 轨迹平滑）")
        p.add_argument("--smooth", type=float, default=None,
                       help="moving 模式轨迹低通窗口（帧），越大越稳但越吃画幅")
        p.add_argument("--smooth-rs", type=float, default=0,
                       help="仅 moving：旋转/缩放的单独平滑窗口（帧），0 表示跟 --smooth 一致；"
                            "广角前飞建议给 --smooth 的 1.5～2 倍")
        p.add_argument("--redetect", type=int, default=30,
                       help="moving 模式每隔多少帧重提特征（抑制累积漂移）")
        p.add_argument("--no-scale-monotone", action="store_true",
                       help="仅 moving：关掉缩放单调化。默认在单向推近/拉远的素材上自动启用")
        p.add_argument("--pan-ease", action="store_true",
                       help="仅 moving：把不匀速的平移走位（走着停一下再走、起步先反飘一下）"
                            "重铺成 smoothstep 匀化曲线，起点终点不动、中段匀速。"
                            "高斯低通滤不掉这种低频顿挫，只能重铺轨迹；代价是多裁几像素")
        p.add_argument("--row-stabilize", action=argparse.BooleanOptionalAction, default=True,
                       help="仅固定模式：自动检测分行残差并验证，--no-row-stabilize 仅用全局配准")
        p.add_argument("--reg", default="auto", choices=["auto", "lk", "ecc", "grid"],
                       help="自动选择区域网格光流 grid、链式 lk 或全画幅 ecc，可手动指定")
        p.add_argument("--ecc-motion", default="euclidean", choices=["euclidean", "affine"],
                       help="--reg ecc 的变换模型：euclidean=平移+旋转；affine=再放缩放与切变"
                            "（单向推近/拉远的素材才需要）")
        p.add_argument("--zoom-extra", type=float, default=1.0,
                       help="在自动裁切之外再推近的倍数（如 1.15）。用来剔掉画面底部"
                            "「近处地面/树冠动得比远景快」的视差带；4K 下仍够用即可")
        p.add_argument("--zoom-anchor", type=float, nargs=2, default=[0.5, 0.5],
                       metavar=("AX", "AY"),
                       help="额外推近的锚点，0~1 画幅坐标；AY 调小=取景上移（多留天空、少留地面）")
        p.add_argument("--median", type=int, default=5,
                       help="移动模式目标路径中值滤波窗（帧，0 关闭）")

        p.add_argument("--defl-sigma", type=float, default=10.0, help="去闪的高斯核（帧），越大越平滑")
        p.add_argument("--defl-limit", type=float, default=0.5, help="单帧最大校正量（EV）")
        p.add_argument("--defl-strength", type=float, default=None, help="去闪校正强度（0 到 1）")

        p.add_argument("--deflicker", action=argparse.BooleanOptionalAction, default=None,
                       help="强制开启或关闭去闪，省略时根据跨区域同步亮度波动自动决定")

    d = sub.add_parser("develop", help="RAW 显影到可复用的线性缓存，不输出视频")
    d.add_argument("source", type=Path)
    d.add_argument("--out", type=Path, required=True)
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--width", dest="raw_width", type=int, default=0, help="缓存宽度，默认原始分辨率")
    d.add_argument("--align", nargs=4, type=float, help="可选上游预配准静止区域，常规增稳请省略")
    d.add_argument("--margin", type=float, help="预配准预留边距，每边小于 0.25")
    tl_media.add_input(d)
    d.set_defaults(input="raw", func=open_sequence)

    inspect = sub.add_parser("inspect", help="快速抽样识别，不生成视频")
    add_common(inspect)
    inspect.set_defaults(func=cmd_inspect)

    r = sub.add_parser("run", help="出母版 + 对比片")
    add_common(r)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--raw-width", type=int, default=0, help="RAW 中间缓存宽度，默认保留原始分辨率")
    r.add_argument("--width", type=int, default=3840)
    r.add_argument("--height", type=int, default=None)
    r.add_argument("--fps", type=float, help="默认取 look.fps，未配置时 30")
    r.add_argument("--bitrate", default="120M")
    r.add_argument("--level", default="6.2")
    r.add_argument("--preset", default="medium")
    r.add_argument("--win", type=int, default=LOCK_WIN)
    r.add_argument("--no-lock", action="store_true", help="只对齐，不做山体锁帧")
    r.add_argument("--band", nargs=2, type=float, default=None, metavar=("Y0", "Y1"),
                   help="只在该纵向条带内锁帧（0–1，如 0.42 0.50），用于山脊窄、下方云海在流动的素材")
    r.add_argument("--no-compare", action="store_true", help="不生成对比片")
    r.add_argument("--verify", action=argparse.BooleanOptionalAction, default=None,
                   help="复测编码后的首条对比片，自动模式默认开启")
    r.add_argument("--compare-hq", action="store_true",
                   help="高质量对比片（65 Mbps 封顶，适合检查细节和微弱闪烁）")
    r.add_argument("--panel-mode", default="source", choices=["source", "resize", "both"],
                   help="对比片下栏口径：source=从原图面积滤波后增稳到 1080；"
                        "resize=从 4K 成片缩小（软，但和母版严格一致）；both=两版都出")
    r.add_argument("--no-master", action="store_true",
                   help="只出对比片，不写母版（快速看效果用）")
    r.add_argument("--review", action="store_true",
                   help="母版之外再压一份 4K 8bit、码率封顶 45 Mbps 的 review 文件。"
                        "120 Mbps 10bit 的母版很多机器/手机解不动，播放掉帧会被误当成抖动")
    r.add_argument("--ffmpeg", default=None)
    r.set_defaults(func=cmd_run)

    p = sub.add_parser("probe", help="只测抖动，不渲染")
    add_common(p)
    p.set_defaults(func=cmd_probe)

    a = ap.parse_args()
    if a.limit < 0 or getattr(a, "raw_width", 0) < 0:
        ap.error("帧数和显影宽度应非负")
    if a.cmd == "develop":
        return a.func(a)
    if (a.defl_strength is not None and not 0 <= a.defl_strength <= 1) or a.defl_sigma <= 0 or a.defl_limit < 0:
        ap.error("去闪强度应在 0 到 1 之间，sigma 应大于 0，限幅应非负")
    if a.cmd == "run" and a.no_compare and a.no_master:
        ap.error("不能同时关闭母版和对比片")
    if a.limit < 0 or (a.smooth is not None and a.smooth <= 0):
        ap.error("抽样上限不能为负，平滑窗口必须大于 0")
    x0, y0, x1, y1 = a.roi or [0, 0, 1, 1]
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        ap.error("--roi 要求 0 <= x0 < x1 <= 1，0 <= y0 < y1 <= 1")
    a.func(a)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"处理失败，{exc}") from exc
