"""延时素材增稳 + 山体锁定 + 交付编码（H.264 High 10 / MP4 / SDR Rec.709）。

子命令：
  run      完整流程：配准 -> 对齐 -> 山体锁帧 -> 4K 母版 + 1080p 对比片
  probe    只看素材的抖动与亮度，不渲染

设计要点
  1. 配准只在山体 ROI 内提特征，云不参与运动估计，山脊不会被网格变形扭曲
  2. 只用平移分量（旋转/缩放已在实测中证明可忽略），单次重采样到输出分辨率
  3. 天际线掩膜内做时域平均锁死山体，天空逐帧保留，云的流动不丢
  4. 母版编码参数照 8KRAW H264 10bit SDR.epr：MP4 / avc1 / STD / High 10 / 120Mbps

原始素材只读，任何输出都写到 --out 指定目录。
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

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


def list_frames(src: Path):
    files = sorted([p for p in src.iterdir()
                    if p.is_file() and p.suffix.lower() in JPEG_EXT], key=natural_key)
    if not files:
        raise SystemExit(f"{src} 里没有找到图片序列")
    return files


# ---------------------------------------------------------------- 阶段1 配准
def measure(files, roi, collect_samples=True):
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
        if ref is None:
            orig_h, orig_w = full.shape[:2]
            k = orig_w / PROXY_W
        g = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
        pw = PROXY_W
        ph = int(round(orig_h / k))
        g = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_AREA)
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


def measure_chain(files, roi, redetect=30, gate_deg=2.0, gate_scale=0.03, gate_px=40.0):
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


def measure_ecc(files, roi, motion="euclidean", min_cc=0.55, redetect=30, verbose=True):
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


def inspect_track(files, roi=None, sample=12):
    """开工前的自检：这段素材该用哪种配准、位移有多大。

    三个量：首末帧 ECC 的**缩放**（决定 euclidean 够不够）、相关系数（决定全画幅估计可不可信）、
    总位移的量级。前飞那种 2 倍推近的素材，euclidean 会一直漏掉缩放，
    必须走链式（lk）或 affine；而横移、环绕、悬停这类前后景大小基本不变的，ECC 最稳。
    """
    n = len(files)
    idx = sorted(set(int(round(i * (n - 1) / max(1, sample - 1))) for i in range(sample)))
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


def pick_reg(info, ecc_motion="euclidean"):
    """按自检结果选配准器：有明显推近/拉远走链式，其余走 ECC。"""
    if abs(info["scale"] - 1.0) > 0.03:
        return "lk", f"首末缩放 {info['scale']:.3f}（有推近/拉远，euclidean 会漏缩放）"
    if info["cc"] < 0.35:
        return "lk", f"首末帧互配没收敛（cc {info['cc']:.2f}，大转向/推近/曝光差都会这样），走链式"
    return "ecc", f"首末缩放 {info['scale']:.3f}、相关系数 {info['cc']:.2f}（无缩放变化，全画幅最稳）"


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
    sm = smooth_path(shifts, a.smooth, sigma_rs=getattr(a, "smooth_rs", 0) or None)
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
    再低通就干净了。边界用 reflect：匀速平移在两端不会被抹成「软起软收」。

    旋转和缩放单独用更长的窗口 sigma_rs：
    广角前飞里 1% 的缩放误差在画幅边缘就是 10 px 的位移，而真实的推近速度是平滑的，
    所以这两根轴几乎没有「必须保留的高频」，可以放心压得更狠。实测 400 帧前飞素材：
    缩放残余（边缘位移）σ18 → 5.0 px，σ35 → 3.9 px。平移不一样，压太狠会把运镜抹软。
    """
    from scipy.ndimage import gaussian_filter1d, median_filter
    out = shifts.copy().astype(np.float64)
    if median and median >= 3:
        out = median_filter(out, size=(int(median) | 1, 1), mode="nearest")
    sr = max(1.0, sigma if sigma_rs is None else float(sigma_rs))
    for c in range(4):
        s = max(1.0, sigma) if c < 2 else sr
        out[:, c] = gaussian_filter1d(out[:, c], s, mode="reflect")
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
# 思路搬自 raw-timelapse 的 plan.py：静态地形区逐帧测 log2 亮度，
# 取高斯低通与原曲线的高频残差并限幅，另加 R/B 漂移分别限幅治白平衡闪。
def _srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(x):
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.clip(x, 0, 1), 1 / 2.4) - 0.055)


def _robust_means(pat, mask=None):
    """分块求通道均值再取中值。整块直接 mean 会被水面反光、车流这类运动内容污染，
    测出来的「亮度变化」就有一半不是曝光，去闪照着它改就会越改越闪。"""
    h, w = pat.shape[:2]
    ty, tx = max(1, h // 6), max(1, w // 6)
    vals = []
    for yy in range(0, h - ty + 1, ty):
        for xx in range(0, w - tx + 1, tx):
            blk = pat[yy:yy + ty, xx:xx + tx]
            if mask is not None:
                m = mask[yy:yy + ty, xx:xx + tx] > 0
                if m.mean() < 0.98:
                    continue        # 半真半假的块不要
            vals.append([float(blk[..., c_].mean()) for c_ in (0, 1, 2)])
    if not vals:
        if mask is not None and mask.any():
            return [float(pat[..., c_][mask > 0].mean()) for c_ in (0, 1, 2)]
        return [float(pat[..., c_].mean()) for c_ in (0, 1, 2)]
    return list(np.median(np.array(vals), axis=0))


def measure_flicker(files, shifts, roi, sigma=10.0, limit=0.5, pw=720):
    """返回 (每帧每通道 EV 校正量, log2 亮度序列, 全局 EV 校正)。

    所有帧先按相似变换对齐，保证测的是同一块地。
    对齐后边缘是复制出来的假像素（BORDER_REPLICATE），它会把「画面里还剩多少真内容」
    伪装成亮度变化，前飞越远越假——所以这里用一张全 1 图同步 warp 出有效区，
    只统计真实像素。转弯到后半段 ROI 已经飞出画面时，退化成「整帧有效区的中值块均值」，
    测的仍然是曝光本身。
    """
    ys, rgs, bgs = [], [], []
    for i, p in enumerate(files):
        img = imread_any(p)
        h, w = img.shape[:2]
        if i == 0:
            k = pw / float(w)
        ph = int(round(h * k))
        small = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        valid = np.ones((ph, pw), np.float32)
        if i > 0:
            th = math.radians(float(shifts[i][2]))
            sc = float(shifts[i][3])
            R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) * sc
            c = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
            A = np.eye(3)
            A[:2, :2] = R
            A[:2, 2] = c + np.array([shifts[i][0], shifts[i][1]]) - R @ c
            S, Si = np.diag([k, k, 1.0]), np.diag([1 / k, 1 / k, 1.0])
            M = (S @ A @ Si)[:2]
            small = cv2.warpAffine(small, M, (pw, ph),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
            valid = cv2.warpAffine(valid, M, (pw, ph),
                                   flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        lin = _srgb_to_lin(small)
        y0, y1 = int(roi[1] * ph), int(roi[3] * ph)
        x0, x1 = int(roi[0] * pw), int(roi[2] * pw)
        v = valid[y0:y1, x0:x1]
        if v.mean() < 0.5:                     # ROI 已经大半出画，改成整帧真像素
            pat, msk = lin, (valid > 0.5)
        else:
            pat, msk = lin[y0:y1, x0:x1], (v > 0.5)
        mn = _robust_means(pat, msk)           # B, G, R
        Y = mn[0] * 0.0722 + mn[1] * 0.7152 + mn[2] * 0.2126
        ys.append(math.log2(max(Y, 1e-5)))
        rgs.append(math.log2(max(mn[2], 1e-5) / max(mn[1], 1e-5)))
        bgs.append(math.log2(max(mn[0], 1e-5) / max(mn[1], 1e-5)))

    from scipy.ndimage import gaussian_filter1d
    y, rg, bg = np.array(ys), np.array(rgs), np.array(bgs)
    ev = np.clip(gaussian_filter1d(y, sigma, mode="nearest") - y, -limit, limit)
    rb_r = np.clip(0.7 * (gaussian_filter1d(rg, 8.0, mode="nearest") - rg), -0.02, 0.02)
    rb_b = np.clip(0.7 * (gaussian_filter1d(bg, 8.0, mode="nearest") - bg), -0.02, 0.02)
    corr = np.stack([ev + rb_r, ev, ev + rb_b], axis=1).astype(np.float32)
    return corr, y, ev


def apply_ev(img, ev3):
    """在线性空间乘增益再回 sRGB，避免 8bit 直接乘出现色带。ev3 顺序为 R,G,B。"""
    lin = _srgb_to_lin(img.astype(np.float32) / 255.0)
    g = (2.0 ** np.asarray(ev3, np.float32)).astype(np.float32)
    lin *= np.array([g[2], g[1], g[0]], np.float32)          # BGR 排列
    return np.clip(_lin_to_srgb(lin) * 255.0 + 0.5, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 主流程
def cmd_run(a):
    src = a.source.resolve()
    outdir = a.out.resolve()
    if src == outdir or src in outdir.parents:
        raise SystemExit("输出目录不能放在源素材里，原始 JPG 必须保持原样")
    outdir.mkdir(parents=True, exist_ok=True)

    files = list_frames(src)
    if a.limit:
        files = files[:a.limit]
    if len(files) < 3:
        raise SystemExit("帧数太少")

    out_w = a.width
    out_h = a.height or int(round(out_w * 9 / 16))
    out_h = out_h // 2 * 2

    print(f"源目录 {src}\n帧数 {len(files)}  目标 {out_w}x{out_h} @ {a.fps}fps")

    print("阶段1/4 配准 ...", flush=True)
    moving = a.mode == "moving"
    if moving:
        info = inspect_track(files)
        reg = getattr(a, "reg", "auto")
        if reg == "auto":
            reg, why = pick_reg(info, getattr(a, "ecc_motion", "euclidean"))
            print(f"  配准自检：{why} → 用 {'ECC 全画幅' if reg == 'ecc' else '链式 lk'}", flush=True)
        if reg == "ecc":
            print("  配准方式：逐对 ECC 全画幅（吃重复纹理/流云更稳）+ 长基线锚定", flush=True)
            shifts, orig_w, orig_h = measure_ecc(files, a.roi,
                                                 motion=getattr(a, "ecc_motion", "euclidean"),
                                                 redetect=a.redetect)
        else:
            shifts, orig_w, orig_h = measure_chain(files, a.roi, a.redetect)
        check_track_against_truth(shifts, info)
        samples = []
        if not a.no_lock:
            print("  移动延时不做山体锁帧（构图在变，静态天际线掩膜无意义），已自动关闭")
        a.no_lock = True
    else:
        shifts, orig_w, orig_h, samples = measure(files, a.roi, collect_samples=not a.no_lock)
    dxs, dys = shifts[:, 0], shifts[:, 1]
    print(f"  位移 dx [{dxs.min():+.2f},{dxs.max():+.2f}]  dy [{dys.min():+.2f},{dys.max():+.2f}] (原始像素)")

    # 轨迹本身先中值去单帧跳点：跳点留在轨迹里，高斯平滑只会把它摊成前后十几帧的晃，
    # 修正量也会跟着抖，所以要在算修正之前把它从「估计值」里剔掉。
    if getattr(a, "median", 5) and len(files) >= 5:
        from scipy.ndimage import median_filter
        n0 = len(shifts)
        shifts = shifts.astype(np.float64)
        shifts[:, :2] = median_filter(shifts[:, :2], size=(int(a.median) | 1, 1), mode="nearest")
        shifts[:, 2] = median_filter(shifts[:, 2], size=(int(a.median) | 1,), mode="nearest")
        shifts[:, 3] = median_filter(shifts[:, 3], size=(int(a.median) | 1,), mode="nearest")
        print(f"  轨迹中值过滤（窗 {int(a.median) | 1} 帧）已应用于 {n0} 帧")

    # 去闪：必须在对齐之后、锁帧之前算，否则时域平均会把亮度变化抹成残影
    corr = None
    if a.deflicker:
        print("  测亮度闪 ...", flush=True)
        corr, yser, evser = measure_flicker(files, shifts, a.roi, a.defl_sigma, a.defl_limit)
        print(f"  亮度闪 σ {yser.std():.4f} EV -> {(yser + evser).std():.4f} EV"
              f"   峰值 PEV {yser.max() - yser.min():.4f} -> {(yser + evser).max() - (yser + evser).min():.4f}"
              f"   最大校正 {np.abs(evser).max():.3f} EV")

    # 画幅
    thetas, scales = shifts[:, 2], shifts[:, 3]
    Clist = None
    if moving:
        # 移动延时：真正的「修正量」是原始轨迹与平滑轨迹之差，裁切要按这个差来留
        sm = stabilized_path(shifts, a)
        A_raw = [_A_of(shifts[i], orig_w, orig_h) for i in range(len(files))]
        A_sm = [_A_of(sm[i], orig_w, orig_h) for i in range(len(files))]
        Clist = [A_raw[i] @ np.linalg.inv(A_sm[i]) for i in range(len(files))]
        cx_, cy_ = (orig_w - 1) / 2.0, (orig_h - 1) / 2.0
        cdx = np.array([C[0, 0] * cx_ + C[0, 1] * cy_ + C[0, 2] - cx_ for C in Clist])
        cdy = np.array([C[1, 0] * cx_ + C[1, 1] * cy_ + C[1, 2] - cy_ for C in Clist])
        max_sx, max_sy = float(np.abs(cdx).max()), float(np.abs(cdy).max())
        print(f"  轨迹平滑 窗口 {a.smooth} 帧   修正 dx [{cdx.min():+.1f},{cdx.max():+.1f}]"
              f" dy [{cdy.min():+.1f},{cdy.max():+.1f}] px")
        crop_w, crop_h, x0, y0 = fit_crop(orig_w, orig_h, Clist, out_w, out_h)
    else:
        # 固定延时：抠掉最大位移 + 边距，保持 16:9
        # 旋转与缩放会让画幅四角额外外扩，边距必须跟着加，否则会采样到画面外
        rot_extra = 0.5 * math.hypot(orig_w, orig_h) * abs(np.radians(thetas)).max()
        scale_extra = 0.5 * max(orig_w, orig_h) * max(0.0, scales.max() - 1.0, 1.0 - scales.min())
        max_sx = max(abs(dxs.min()), abs(dxs.max())) + MARGIN + rot_extra + scale_extra
        max_sy = max(abs(dys.min()), abs(dys.max())) + MARGIN + rot_extra + scale_extra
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
                                     "-f", "rawvideo", "-pix_fmt", "bgr24",
                                     "-s", f"{out_w}x{out_h}", "-r", str(a.fps), "-i", "-",
                                     "-vf", vf_in] + common_out,
                                    stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    cw, ch = 1920, 1080
    cmp_enc = {}
    if not a.no_compare:
        f_big, f_small = _font(30), _font(22)
        modes = ["source", "resize"] if a.panel_mode == "both" else [a.panel_mode]
        for pm in modes:
            if pm == "source" and alpha is not None:
                # 锁帧需要逐帧混合，源分辨率直采无法复现，退回从成片缩
                print("  锁帧模式下对比片只能用 resize 口径")
                pm = "resize"
                if pm in cmp_enc:
                    continue
            fn = "compare-1080p.mp4" if len(cmp_enc) == 0 else "compare-1080p-from4k.mp4"
            cmp_path = outdir / fn
            cmp_enc[pm] = (subprocess.Popen(
                [ff, "-y", "-v", "error",
                 "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{cw}x{ch*2+6}", "-r", str(a.fps), "-i", "-",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                 # 对比片是拿来在电脑/手机上直接放的，码率必须封顶：
                 # 满屏高楼、几乎不动的画面 crf18 会冲到 80~115 Mbps，
                 # 很多播放器解不动就掉帧，看起来像「抖」——其实是播放卡。
                 "-maxrate", "30M", "-bufsize", "60M",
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

    def render(k):
        full = imread_any(files[k])
        if full.shape[0] != orig_h or full.shape[1] != orig_w:
            raise SystemExit(f"第 {k} 帧尺寸与首帧不一致")
        M = mats[k] if mats is not None else frame_matrix(k)
        aligned = cv2.warpAffine(full, M, (out_w, out_h),
                                 flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REFLECT_101)
        if corr is not None:
            aligned = apply_ev(aligned, corr[k])
        panels = {}
        if p_cmp:
            # 上栏永远是「原始零处理」：只按同一裁切窗口切、不 warp、不校正
            raw = full[y0:y0 + crop_h, x0:x0 + crop_w]
            panels["raw"] = cv2.resize(raw, (1920, 1080), interpolation=cv2.INTER_AREA)
            if "resize" in cmp_enc:
                panels["resize"] = panels["raw"]
            if "source" in cmp_enc:
                # 直接从原图在 1920 目标分辨率上重采样，避免 4K 中间帧带来的二次软化
                # M 把「成片像素」映到原图：面板像素 p -> 成片像素 p*out_w/1920
                kp = out_w / 1920.0
                M3 = np.vstack([M, [0.0, 0.0, 1.0]])
                Mp = (M3 @ np.array([[kp, 0, 0], [0, kp, 0], [0, 0, 1.0]], np.float64))[:2]
                panels["source"] = cv2.warpAffine(
                    full, Mp, (1920, 1080),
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
            acc = f4k.astype(np.uint16) if acc is None else acc + f4k
            nxt += 1

    for i in range(len(files)):
        pull(i + half)
        cnt = len(q)
        center = q[i - (nxt - cnt)][0]
        if alpha is None:
            out = center
        else:
            mean = acc.astype(np.float32) / cnt
            out = np.clip(center.astype(np.float32) * (1 - alpha) + mean * alpha, 0, 255).astype(np.uint8)
        if p_master is not None:
            try:
                p_master.stdin.write(out.tobytes())
            except BrokenPipeError:
                break

        if p_cmp:
            raw_panels = q[i - (nxt - cnt)][1]
            top = tag_panel(np.ascontiguousarray(raw_panels["raw"]).copy(),
                            "原始素材", f"frame {i+1} · 未做任何稳定", f_big, f_small)
            lock_tag = "对齐" if alpha is None else "对齐 + 山体锁定"
            for pm, (proc, _p) in cmp_enc.items():
                if pm == "resize":
                    bot = cv2.resize(out, (1920, 1080), interpolation=cv2.INTER_AREA)
                else:
                    bot = raw_panels.get("source")
                    if bot is None:
                        bot = cv2.resize(out, (1920, 1080), interpolation=cv2.INTER_AREA)
                bot = tag_panel(np.ascontiguousarray(bot), "处理版",
                                f"frame {i+1} · {lock_tag}", f_big, f_small)
                stack = np.vstack([top, np.full((6, 1920, 3), 16, np.uint8), bot])
                try:
                    proc.stdin.write(stack.tobytes())
                except BrokenPipeError:
                    pass

        while q and (nxt - len(q)) < (i + 1 - half):
            old = q.popleft()
            acc = acc - old[0].astype(np.uint16)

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
    report = [
        f"源目录: {src}",
        f"帧数: {len(files)}",
        f"母版: " + ("未出（--no-master）" if a.no_master else
                    f"{master.name}  {out_w}x{out_h} @ {a.fps}fps  H.264 High10 / {a.bitrate}"),
        f"裁切: {crop_w}x{crop_h} at ({x0},{y0})   最大补偿 {max_sx:.1f} / {max_sy:.1f} px",
        f"位移: dx [{dxs.min():+.2f},{dxs.max():+.2f}]  dy [{dys.min():+.2f},{dys.max():+.2f}]",
        "模式: " + (f"移动延时（{'ECC 全画幅' if reg == 'ecc' else '链式'}配准 + 轨迹平滑 {a.smooth} 帧）"
                    if moving else "固定延时（锚定首帧）"),
        f"旋转: [{thetas.min():+.4f},{thetas.max():+.4f}]°   缩放 [{scales.min():.6f},{scales.max():.6f}]"
        f"（已按相似变换全量补偿）",
        f"山体锁帧: {'关闭' if alpha is None else f'{a.win} 帧滑动平均，覆盖 {100*alpha.mean():.1f}%'}"
        + ("" if alpha is None or not a.band else f"（仅条带 y {a.band[0]:.2f}–{a.band[1]:.2f}）"),
        "去闪: " + ("关闭" if corr is None else
                   f"开（σ {a.defl_sigma} 帧，限幅 ±{a.defl_limit} EV，最大校正 {np.abs(evser).max():.3f} EV）"),
        f"对比片: " + ("无" if not p_cmp else "、".join(
            f"{p.name}（{'源分辨率直采' if pm == 'source' else '从成片缩小'}）"
            for pm, (_pr, p) in cmp_enc.items())),
    ]
    (outdir / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"\n完成，全部输出在 {outdir}")


# ---------------------------------------------------------------- probe
def cmd_probe(a):
    src = a.source.resolve()
    files = list_frames(src)
    if a.limit:
        files = files[:a.limit]
    if a.mode == "moving":
        print("移动延时模式：链式配准，不做首帧锚定", flush=True)
        shifts, orig_w, orig_h = measure_chain(files, a.roi, a.redetect)
    else:
        shifts, orig_w, orig_h, _ = measure(files, a.roi, collect_samples=False)
    dxs, dys = shifts[:, 0], shifts[:, 1]
    print(f"分辨率 {orig_w}x{orig_h}  帧数 {len(files)}")
    print(f"dx 范围 [{dxs.min():+.2f},{dxs.max():+.2f}]  dy 范围 [{dys.min():+.2f},{dys.max():+.2f}]")
    rt = np.diff(dxs)
    rty = np.diff(dys)
    print(f"逐帧跳变 std: dx {rt.std():.2f}px  dy {rty.std():.2f}px（原始像素）")
    drift = np.polyfit(np.arange(len(dys)), dys, 1)[0]
    print(f"dy 趋势 {drift:+.3f} px/帧（累计 {drift*len(dys):+.1f}px，匀速漂移）")
    print(f"内点率最低 {min(s[5] for s in shifts):.2f}")
    print(f"旋转 范围 [{shifts[:,2].min():+.4f},{shifts[:,2].max():+.4f}]°  "
          f"边缘反向错位 ±{0.5*orig_w*abs(np.radians(shifts[:,2])).max():.2f} px")
    print(f"缩放 变化 {100*(shifts[:,3].max()-shifts[:,3].min()):.3f}%")
    if a.mode == "moving":
        sm = stabilized_path(shifts, a)
        A_raw = [_A_of(shifts[i], orig_w, orig_h) for i in range(len(files))]
        A_sm = [_A_of(sm[i], orig_w, orig_h) for i in range(len(files))]
        Clist = [A_raw[i] @ np.linalg.inv(A_sm[i]) for i in range(len(files))]
        cx_, cy_ = (orig_w - 1) / 2.0, (orig_h - 1) / 2.0
        cdx = np.array([C[0, 0] * cx_ + C[0, 1] * cy_ + C[0, 2] - cx_ for C in Clist])
        cdy = np.array([C[1, 0] * cx_ + C[1, 1] * cy_ + C[1, 2] - cy_ for C in Clist])
        print(f"轨迹平滑 {a.smooth} 帧  需修正 dx [{cdx.min():+.1f},{cdx.max():+.1f}]"
              f"  dy [{cdy.min():+.1f},{cdy.max():+.1f}] px")
        try:
            cw, ch, x0, y0 = fit_crop(orig_w, orig_h, Clist, 3840, 2160)
            print(f"4K 可用裁切 {cw}x{ch} at ({x0},{y0})  占原画幅 {100*cw/orig_w:.1f}%")
        except SystemExit as e:
            print(f"4K 不可行：{e}")
    corr, ys, ev = measure_flicker(files, shifts, a.roi)
    print(f"亮度闪 σ {ys.std():.4f} EV  峰峰 {ys.max()-ys.min():.4f} EV"
          f"  校正后 σ {(ys+ev).std():.4f} EV  最大校正 {np.abs(ev).max():.3f} EV")


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="延时增稳 / 山体锁定 / 交付编码")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("source", type=Path, help="图片序列目录（只读）")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--roi", nargs=4, type=float, default=[0.05, 0.40, 0.95, 0.78],
                       help="配准用 ROI（归一化 x0 y0 x1 y1），必须落在真实地形上")
        p.add_argument("--mode", choices=("static", "moving"), default="static",
                       help="static=固定延时（锚定首帧，可锁山）；moving=移动/航拍延时（链式配准 + 轨迹平滑）")
        p.add_argument("--smooth", type=float, default=15.0,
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
        p.add_argument("--reg", default="auto", choices=["auto", "lk", "ecc"],
                       help="移动延时配准方式：auto=先自检再选（默认，有明显推近/拉远→链式，"
                            "否则全画幅 ECC）；lk=链式光流+SIFT 锚定；"
                            "ecc=逐对 ECC 全画幅。云在飘、楼群纹理重复的白天素材用 ecc 最稳，"
                            "但 ECC 是 euclidean 时不吃缩放，前飞素材会被拉歪")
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
                       help="轨迹单帧跳点的中值滤波窗（帧，0 关闭）。只管单帧毛刺，不改变运镜")

    r = sub.add_parser("run", help="出母版 + 对比片")
    add_common(r)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--width", type=int, default=3840)
    r.add_argument("--height", type=int, default=2160)
    r.add_argument("--fps", type=float, default=30)
    r.add_argument("--bitrate", default="120M")
    r.add_argument("--level", default="6.2")
    r.add_argument("--preset", default="medium")
    r.add_argument("--win", type=int, default=LOCK_WIN)
    r.add_argument("--no-lock", action="store_true", help="只对齐，不做山体锁帧")
    r.add_argument("--band", nargs=2, type=float, default=None, metavar=("Y0", "Y1"),
                   help="只在该纵向条带内锁帧（0–1，如 0.42 0.50），用于山脊窄、下方云海在流动的素材")
    r.add_argument("--no-compare", action="store_true", help="不生成对比片")
    r.add_argument("--panel-mode", default="source", choices=["source", "resize", "both"],
                   help="对比片下栏口径：source=直接从原图重采样到 1080（锐，等同一次导出）；"
                        "resize=从 4K 成片缩小（软，但和母版严格一致）；both=两版都出")
    r.add_argument("--no-master", action="store_true",
                   help="只出对比片，不写母版（快速看效果用）")
    r.add_argument("--review", action="store_true",
                   help="母版之外再压一份 4K 8bit、码率封顶 45 Mbps 的 review 文件。"
                        "120 Mbps 10bit 的母版很多机器/手机解不动，播放掉帧会被误当成抖动")
    r.add_argument("--deflicker", action="store_true",
                   help="去亮度闪（静态地形区逐帧测 log2 亮度，高斯高频残差限幅校正，另治 R/B 白平衡漂移）")
    r.add_argument("--defl-sigma", type=float, default=10.0, help="去闪的高斯核（帧），越大越平滑")
    r.add_argument("--defl-limit", type=float, default=0.5, help="单帧最大校正量（EV）")
    r.add_argument("--ffmpeg", default=None)
    r.set_defaults(func=cmd_run)

    p = sub.add_parser("probe", help="只测抖动，不渲染")
    add_common(p)
    p.set_defaults(func=cmd_probe)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
