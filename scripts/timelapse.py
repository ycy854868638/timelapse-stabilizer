"""延时素材增稳 + 山体锁定 + 交付编码（H.264 High 10 / MP4 / SDR Rec.709）。

子命令：
  finalize 确认定稿、继续调整或稍后处理
  clean    预览已完成 RAW 输出中的可回收缓存，显式确认后回收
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

VERSION = "timelapse-stabilizer review-v11-revised.1"

if __name__ == "__main__":
    if sys.argv[1:] == ["--version"]:
        print(VERSION)
        raise SystemExit(0)
    if __package__:
        from .bootstrap import prepare
    else:
        from bootstrap import prepare
    prepare()

import cv2
import numpy as np

if __package__:
    from . import tl_media, scene_grade, runlog, delivery
    from .recognition import inspect_motion, check_comparison, _pair, _gray
else:
    import tl_media, scene_grade, runlog, delivery
    from recognition import inspect_motion, check_comparison, _pair, _gray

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
    if hasattr(path, "proxy"):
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


@runlog.traced("input")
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
                if isinstance(p,scene_grade.GroundFrame):
                    raise ValueError(scene_grade.GROUND_ERROR)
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
                 "/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Light.ttc",
                 "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def tag_panel(img, title, sub, f_big, f_small):
    from PIL import Image, ImageDraw
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    if bytes(f_big.getmask("原")) == bytes(f_big.getmask("始")):
        for label, english in (("原始素材", "Original"), ("增稳", "Stabilized"),
                               ("山体锁定", "Locked"), ("去闪", "Deflicker"),
                               ("局部高光", "Highlights"), ("调色", "Grade"), ("显影", "RAW")):
            title = title.replace(label, english)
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


@runlog.traced("lk")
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


@runlog.traced("ecc")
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

    if n>1 and bad > .5*(n-1):
        raise ValueError("ECC 多数帧对不收敛，建议换 --reg 或检查地景")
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


def _roi_match(source,target,roi):
    """Independent long-baseline check with mutual SIFT matches on the chosen layer."""
    h,w = source.shape
    x,y,u,v = np.rint(np.asarray(roi)*[w,h,w,h]).astype(int)
    mask = np.zeros_like(source)
    mask[y:v,x:u] = 255
    sift = cv2.SIFT_create(nfeatures=6000)
    # Only constrain the source. A landmark may travel outside its initial ROI.
    enhance = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(12,8))
    ka,da = sift.detectAndCompute(enhance.apply(source),mask)
    kb,db = sift.detectAndCompute(enhance.apply(target),None)
    if da is None or db is None or min(len(da),len(db))<20:
        return None
    matcher = cv2.BFMatcher()
    def matches(a,b):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(a,b,k=2)
                if m.distance<.75*n.distance}
    reverse = matches(db,da)
    pairs = [(ka[i].pt,kb[j].pt) for i,j in matches(da,db).items() if reverse.get(j)==i]
    if len(pairs)<20:
        return None
    p,q = np.float32(pairs).transpose(1,0,2).copy()
    M,ok = cv2.estimateAffinePartial2D(p,q,method=cv2.RANSAC,ransacReprojThreshold=3.,
                                       maxIters=3000,confidence=.999)
    if M is None or ok is None or not np.isfinite(M).all():
        return None
    keep = ok.ravel().astype(bool)
    if keep.sum()<16 or keep.mean()<.32 or np.ptp(p[keep,0])<.22*(u-x):
        return None
    if not .35 < np.linalg.det(M[:,:2]) < 3:
        return None
    return np.vstack([M,[0.,0.,1.]]),int(keep.sum())


def _follow_region(roi,T,shape):
    h,w = shape
    x,y,u,v = roi
    corners = np.array([[x,y],[x,v],[u,y],[u,v]])*[w,h]
    warped = (corners@T[:2,:2].T+T[:2,2])/[w,h]
    lo,hi = np.clip([warped.min(0),warped.max(0)],0,1)
    if np.min(hi-lo)<.08:
        return None
    return [*lo,*hi]


def _chain_check(frames,indices,roi,trace):
    trace["status"] = "failed"
    # Independent of the selected registration and its measured endpoint.
    T = np.eye(3)
    support = []
    for left,right in zip(indices,indices[1:]):
        a,b = frames[left],frames[right]
        region = _follow_region(roi,T,a.shape)
        trace.update(pair=[int(left),int(right)])
        if region is None:
            trace["reason"] = "roi_outside"
            return None
        pair = _pair(a,b,region)
        if pair is None:
            trace["reason"] = "insufficient_landmarks"
            return None
        det = float(np.linalg.det(pair[0][:2,:2]))
        if pair[1]<.08 or pair[2]>2.5 or not .75<det<1.33:
            trace.update(reason="pair_quality",ratio=float(pair[1]),error=float(pair[2]),det=det)
            return None
        T = pair[0]@T
        support.append(pair[1])
    trace.pop("pair",None)
    trace["support"] = float(np.median(support))
    if trace["support"]<.25:
        trace["reason"] = "low_support"
        return None
    trace["status"] = "ok"
    return T,trace["support"]


def _bridge(gray,n,roi,w,h,steps,trace):
    """Compose shorter mutual feature matches independently of the tracked shifts."""
    ids = np.rint(np.linspace(0,n-1,steps+1)).astype(int).tolist()
    transform = np.eye(3)
    first = gray(0)
    counts = []
    for left,right in zip(ids,ids[1:]):
        region = _follow_region(roi,transform,first.shape)
        last = gray(right)
        match = _roi_match(first,last,region) if region is not None else None
        if match is None or match[1]<24:
            trace.update(status="failed",pair=[left,right],reason="insufficient_landmarks")
            return None
        transform = match[0]@transform
        counts.append(match[1])
        first = last
    params = _params_from_T(transform,w/PROXY_W,w,h)
    trace.update(status="ok",inliers=counts,endpoint=list(params))
    return np.array(params)


def _bridge_consensus(anchors,paths,w):
    # Both feature chains must agree tightly and have independent optical-flow support.
    if len(anchors)!=2:
        return None
    a,b = anchors
    scale = max(1.,min(np.linalg.norm(a[:2]),np.linalg.norm(b[:2])))
    if (np.linalg.norm(a[:2]-b[:2])>max(2*w/960,.10*scale)
            or abs(a[2]-b[2])>1 or abs(a[3]-b[3])>.02):
        return None
    center = (a+b)/2
    offsets = np.abs(paths-center)
    support = ((np.linalg.norm(offsets[:,:2],axis=1)<=max(2.5*w/960,.18*scale))
               &(offsets[:,2]<=2)&(offsets[:,3]<=.04))
    if support.sum()<max(1,len(paths)//2+1):
        return None
    return center.tolist(),int(support.sum())


@runlog.traced("verify")
def inspect_track(files,roi,w,h):
    """Use different time spacings and direct landmarks, never the submitted shifts."""
    def gray(i):
        return np.rint(_proxy_gray(files[i])[0]*255).astype("uint8")
    direct = _roi_match(gray(0),gray(-1),roi)
    result = dict(trusted=False,method="unavailable",cc=None)
    estimates = []
    if direct:
        estimates.append(("roi_sift",_params_from_T(direct[0],w/PROXY_W,w,h)))
        result["inliers"] = direct[1]
    count = min(33,len(files))
    ids = np.rint(np.linspace(0,len(files)-1,count)).astype(int)
    if len(files)>2*count:
        ids[1:-1:3] += 1
    # Cache only shared samples, independently of the registration being checked.
    # Longer gaps are less reliable during turns. Sample between the old keyframes
    # instead of discarding every other frame, without voting twice for one path.
    from functools import lru_cache
    @lru_cache(maxsize=48)
    def frame(i):
        return _gray(files[i])
    paths = [ids]
    if count>=5:
        paths += [np.r_[0,ids[2:-1:2],len(files)-1],np.r_[0,ids[1:-1:2],len(files)-1]]
    if len(files)>count:
        for steps,offset in ((40,.44),(56,-.38)):
            steps = min(steps,len(files)-1)
            middle = np.rint((np.arange(1,steps)+offset)*(len(files)-1)/steps).astype(int)
            paths.append(np.unique(np.r_[0,middle,len(files)-1]))
    ratios = []
    seen = set()
    result["checks"] = [dict(method="roi_sift",status="ok") if direct else
                        dict(method="roi_sift",status="failed",reason="no_match")]
    for schedule in paths:
        key = tuple(map(int,schedule))
        if key in seen or len(key)<3:
            continue
        seen.add(key)
        trace = dict(method="sampled_roi",samples=len(key),status="not_run")
        result["checks"].append(trace)
        check = _chain_check({i:frame(i) for i in key},key,roi,trace)
        if check:
            params = _params_from_T(check[0],w/960,w,h)
            trace.update(status="ok",endpoint=list(params))
            estimates.append(("sampled_roi",params))
            ratios.append(check[1])
    frame.cache_clear()
    result.update(support=ratios,estimates=len(estimates))
    if not estimates:
        result["reason"] = "insufficient_landmarks"
        return result
    values = np.asarray([p for _,p in estimates])
    # Require pairwise agreement, not just proximity to an average of outliers.
    from itertools import combinations
    delta = np.abs(values[:,None,:]-values[None,:,:])
    length = np.linalg.norm(values[:,:2],axis=1)
    tolerance = np.maximum(2.5*w/960,.18*np.minimum.outer(length,length))
    agree = ((np.linalg.norm(delta[:,:,:2],axis=2)<=tolerance)&
             (delta[:,:,2]<=2)&(delta[:,:,3]<=.04))
    keep = np.zeros(len(values),bool)
    for size in range(len(values),0,-1):
        groups = [g for g in combinations(range(len(values)),size) if agree[np.ix_(g,g)].all()]
        if groups:
            if len(groups)==1:
                keep[list(groups[0])] = True
            else:
                result["ambiguous"] = True
            break
    result["range_px"] = [values[:,:2].min(0).tolist(),values[:,:2].max(0).tolist()]
    result["agreeing"] = int(keep.sum())
    if keep.sum()<2 or keep.sum()<=len(values)/2:
        # A well-constrained direct match is sufficient for a short clip only.
        if not (len(values)==1 and direct and direct[1]>=32 and count<5):
            result["reason"] = "insufficient_consensus"
            if (not direct and len(files)>=17 and len(values)>=2 and
                    (np.max(np.abs(values[:,2]))>=15 or np.max(length)>=.07*w)):
                anchors = []
                for steps in (4,7):
                    trace = dict(method="segmented_sift",samples=steps+1)
                    result["checks"].append(trace)
                    anchor = _bridge(gray,len(files),roi,w,h,steps,trace)
                    if anchor is not None:
                        anchors.append(anchor)
                result["bridge_estimates"] = len(anchors)
                resolved = _bridge_consensus(anchors,values,w)
                if resolved:
                    result["sampled_ambiguous"] = result.pop("ambiguous",False)
                    (dx,dy,angle,scale),votes = resolved
                    result.pop("reason")
                    result.update(trusted=True,method="segmented_sift+samples",dx=dx,dy=dy,
                                  angle=angle,scale=scale,bridge_support=votes)
                else:
                    result["guidance"] = "转向或位移较大，请选取持续可见的地景，或拆成重叠较多的短段复核。"
            return result
    dx,dy,angle,scale = np.median(values[keep],axis=0).tolist()
    result.update(method="roi_sift+samples" if direct and keep[0] and len(values)>1
                  else "roi_sift" if len(values)==1 else "sampled_roi",
                  dx=dx,dy=dy,angle=angle,scale=scale,trusted=True)
    return result


def check_track_against_truth(shifts, info, warn=0.25):
    if not info.get("trusted"):
        print(f"  配准自检：轨迹末帧 ({shifts[-1,0]:+.1f},{shifts[-1,1]:+.1f}) vs 首末帧互配 "
              "(地景互配依据不足或冲突，跳过对表)",flush=True)
        return None
    dx, dy = float(shifts[-1, 0]), float(shifts[-1, 1])
    tdx, tdy = info["dx"], info["dy"]
    norm = max(1.0, math.hypot(tdx, tdy))
    err = math.hypot(dx - tdx, dy - tdy) / norm
    flag = f"  偏差 {err:.1%}" + ("，建议换 --reg" if err > warn else "")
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


@runlog.traced("grid")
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
            if isinstance(path, scene_grade.GroundFrame):
                if len(p) < 24 or np.ptp(p[:,0]) < .15*PROXY_W:
                    raise GridTrackingError(scene_grade.GROUND_ERROR)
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


@runlog.traced("choose")
def choose_registration(files, roi, a):
    """Cross-check sampled steps against independent ROI corner RANSAC."""
    scores = {"grid": [], "ecc": []}
    indices = np.unique(np.rint(np.linspace(0,len(files)-2,min(7,len(files)-1))).astype(int))
    mode = (cv2.MOTION_EUCLIDEAN if getattr(a,"ecc_motion","euclidean")=="euclidean"
            else cv2.MOTION_AFFINE)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,60,1e-6)
    valid = 0
    for i in indices:
        u,v = _gray(files[i]),_gray(files[i+1])
        check = _pair(u,v,roi)
        if check is None or check[1]<.12 or check[2]>1.5:
            continue
        valid += 1
        h,w = u.shape
        points = np.array([[.5,.5],[.25,.25],[.25,.75],[.75,.25],[.75,.75]])*[w-1,h-1]
        def flow(T):
            return points@T[:2,:2].T+T[:2,2]-points
        truth = flow(check[0])
        norm = max(1.,float(np.sqrt(np.mean(np.sum(truth**2,axis=1)))))
        def score(name,T):
            diff = flow(T)-truth
            err = float(np.sqrt(np.mean(np.sum(diff**2,axis=1))))/norm
            if np.isfinite(err):
                scores[name].append(err)
        p,q = _matches(u,v,_grid(roi,w,h,52,26),17)
        step = _similarity_step(p,q,w,h)
        if step is not None:
            score("grid",_A_of(step,w,h))
        try:
            cc,M = cv2.findTransformECC(u,v,np.eye(2,3,dtype="f"),mode,crit,None,3)
        except cv2.error:
            continue
        if cc>=.55 and np.isfinite(M).all() and np.linalg.det(M[:,:2])>0:
            score("ecc",_A_of(_params_from_T(np.vstack([M,[0,0,1]]),1,w,h),w,h))
    needed = max(math.ceil(.5*len(indices)),math.ceil(.7*valid))
    report = dict(sample_pairs=len(indices), references=valid, required=needed)
    eligible = {}
    for name,values in scores.items():
        err = float(np.median(values)) if values else None
        report[name] = dict(relative_error=err, pairs=len(values))
        if len(values)>=needed and err<=.25:
            eligible[name] = err
    selected = min(eligible,key=eligible.get) if eligible else None
    report["reason"] = "有效帧对充足且抽样相对偏差最小" if selected else "两路均缺少可靠依据"
    return selected,report


@runlog.traced("motion")
def inspect_plan(files, a):
    """仅抽样，不渲染。显式模式始终优先于识别结果。"""
    try:
        info = inspect_motion(files, a.roi)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if isinstance(files[0], scene_grade.GroundFrame) and info.get("kind") == "跟踪依据不足":
        raise ValueError(scene_grade.GROUND_ERROR)
    mode = info["mode"] if a.mode == "auto" else a.mode
    if a.mode == "static" or (a.mode == "moving" and a.reg != "auto"):
        info["roi"] = a.roi or [0.05, 0.40, 0.95, 0.78]
    info["selected_mode"] = mode
    if mode == "moving":
        info["reg"] = a.reg
        if a.reg == "auto":
            info["reg"], info["registration_scores"] = choose_registration(files,info["roi"],a)
            if not info["reg"]:
                info["reason"] = "没有足够一致的配准结果，请检查 --roi 或显式指定 --reg"
        turn = info.get("rotation_span_deg", 0) > 6
        zoom = info.get("scale_ratio", 1) > 1.045
        target = 22 if turn else 24 if zoom else 26
        default = 15 if a.mode == "moving" and a.reg != "auto" else min(target, max(2, len(files)//6))
        info["smooth"] = a.smooth if a.smooth is not None else default
    return info


@runlog.traced("scene")
def tracking_inputs(files, a):
    scene = scene_grade.analyze(files, a)
    a.tracking_files = files
    if scene["selected"] == "stars":
        a.tracking_files = [scene_grade.GroundFrame(f, imread_any) for f in files]
        a.no_lock, a.row_stabilize = True, False
        scene["tracking"] = "ground_contours"
    return scene


def cmd_inspect(a):
    files = open_sequence(a)
    scene = tracking_inputs(files, a)
    info = inspect_plan(a.tracking_files, a)
    info["version"] = VERSION
    if hasattr(a,"reference_info"):
        info["reference"] = a.reference_info
    info["input"] = a.input_info
    info["scene"] = scene
    runlog.decision(info,scene)
    runlog.event("result",frames=len(files),mode=info["selected_mode"],scene=scene["selected"])
    print(json.dumps(info, ensure_ascii=False, indent=2))


def prepare(files, a):
    scene = tracking_inputs(files, a)
    a.automatic = a.mode == "auto"
    a.auto_smooth = a.smooth is None
    a.auto_reg = a.reg == "auto"
    if a.automatic or (a.mode == "moving" and a.auto_reg):
        info = inspect_plan(a.tracking_files, a)
    else:
        info = dict(selected_mode=a.mode, kind="手动指定", frames=len(files),
                    roi=a.roi or [0.05, 0.40, 0.95, 0.78])
        if a.mode=="moving":
            info["reg"] = a.reg
    info["version"] = VERSION
    runlog.decision(info,scene)
    print("模式选择", json.dumps(info, ensure_ascii=False), flush=True)
    a.plan = info
    if hasattr(a,"reference_info"):
        info["reference"] = a.reference_info
    info["input"] = a.input_info
    info["scene"] = scene
    if info["selected_mode"]=="uncertain" or (info["selected_mode"]=="moving" and not info.get("reg")):
        runlog.event("blocked",reason="insufficient_support")
    if info["selected_mode"]=="moving" and not info.get("reg"):
        if a.cmd=="run" and not getattr(a,"failure_dir",None):
            a.out.mkdir(parents=True,exist_ok=True)
            (a.out/"analysis.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf-8")
        raise ValueError(info["reason"])
    if info["selected_mode"] == "uncertain":
        raise SystemExit(f"需要确认拍摄类型（{info['kind']}）。相机是否有意移动？"
                         "固定机位用 --mode static，移动运镜用 --mode moving。")
    print("调色场景", json.dumps(info["scene"], ensure_ascii=False), flush=True)
    a.mode = info["selected_mode"]
    a.roi = info["roi"]
    a.reg = info.get("reg", a.reg)
    a.smooth = info.get("smooth", a.smooth if a.smooth is not None else 15.0)
    if a.automatic and a.mode == "moving" and info.get("rotation_span_deg", 0) > 6:
        a.no_scale_monotone = True
    # 未知场景不要把车流、树叶或水面做时域平均。只有显式锁定时才启用。
    if a.automatic and a.mode == "static" and not getattr(a, "band", None):
        a.no_lock = True


@runlog.traced("exposure")
def exposure_plan(files, shifts, a):
    if getattr(a,"city_monitor",None) is not None:
        a.city_monitor.finish(a)
        runlog.event("city",events=len(a.plan["scene"]["city"]["events"]))
    if getattr(a, "grade", None) and a.grade.use_regions:
        runlog.event("deflicker",enabled=True,regions=True,strength=a.grade.strength)
        print("run 时按 look.static 在增稳后的画幅测量，跳过自动去闪。")
        return None
    if a.deflicker is False:
        runlog.event("deflicker",strength=0.,enabled=False)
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
    runlog.event("deflicker",strength=strength)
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
            crop = fit_crop(w, h, correction, out_w, out_h, margin=32)
        except SystemExit:
            if not a.auto_smooth or a.smooth <= 3 or w <= out_w or h <= out_h:
                raise
        else:
            if not a.auto_smooth or crop[0]/w >= 0.88 or a.smooth <= 3:
                return correction, crop
        a.smooth = max(3, int(a.smooth*0.7))
        print(f"缩短自动平滑窗口至 {a.smooth} 帧，重新计算安全画幅", flush=True)


@runlog.traced("registration")
def moving_track(files, a):
    reg, shifts, w, h = _register(files, a)
    info = inspect_track(files,a.roi,w,h)
    a.plan["reg"] = reg
    a.plan["endpoint"] = dict(**info, relative_error=check_track_against_truth(shifts, info))
    a.plan["endpoint"]["track_xy"] = shifts[-1,:2].tolist()
    err = a.plan["endpoint"]["relative_error"]
    runlog.event("trajectory",reg=reg,width=w,height=h,dx=shifts[-1,0],dy=shifts[-1,1],
                 relative_error=err,cc=info["cc"])
    if err is None or err>.25:
        runlog.event("warning",reason="no_convergence" if err is None else "drift")
    if err is not None and err>.25 and a.cmd=="run":
        folder = a.out.resolve()
        a.plan["delivery"] = "配准偏差超限"
        save_shifts(folder,shifts)
        if not getattr(a,"failure_dir",None):
            (folder/"analysis.json").write_text(json.dumps(a.plan,ensure_ascii=False,indent=2),encoding="utf8")
        runlog.event("blocked",reason="drift")
        raise ValueError("可信地景对表偏差超过 25%，已停止编码，请核对 ROI 与配准方式")
    return reg, shifts, w, h


def _register(files, a):
    if a.reg == "grid":
        try:
            return "grid", *measure_grid(files, a.roi, monitor=a.city_monitor)
        except GridTrackingError as exc:
            if not a.auto_reg:
                raise
            if a.plan["scene"]["selected"]=="stars":
                raise ValueError(scene_grade.GROUND_ERROR) from exc
            runlog.event("warning",reason="grid_fallback",reg="lk")
            print(f"{exc}，自动回退到链式配准", flush=True)
            return "lk", *measure_chain(files, a.roi, a.redetect, monitor=a.city_monitor)
    reg = a.reg
    if reg == "ecc":
        print("  配准方式：逐对 ECC 全画幅（吃重复纹理/流云更稳）+ 长基线锚定", flush=True)
        shifts, orig_w, orig_h = measure_ecc(files, a.roi,
                                             motion=getattr(a, "ecc_motion", "euclidean"),
                                             redetect=a.redetect, monitor=a.city_monitor)
    else:
        shifts, orig_w, orig_h = measure_chain(files, a.roi, a.redetect, monitor=a.city_monitor)
    return reg, shifts, orig_w, orig_h


def guard_static(shifts, width, height, plan):
    """Reject isolated bad first-frame matches before crop/row compensation."""
    # All four components in equivalent source pixels, including corner motion.
    radius = .5 * math.hypot(width, height)
    scale = np.array([1., 1., radius*math.pi/180, radius])
    values = (shifts[:, :4] - [0, 0, 0, 1]) * scale
    if not np.isfinite(values).all():
        raise ValueError("固定配准出现无效值，检查地景跟踪区")
    peak = float(np.linalg.norm(values,axis=1).max())
    span = plan.get("span_px")
    # span is in 1920-wide proxy units, never an endpoint translation.
    locked = (span is not None and span < 1 and peak > 5
              and plan.get("jitter_px",0) < .5 and plan.get("inlier_ratio",1) >= .7)
    bad = np.zeros(len(values), bool)
    if locked:
        shifts[:, :4] = [0,0,0,1]
        print("抽样确认机位近乎静止，全程跟踪与其矛盾，停用几何补偿", flush=True)
    else:
        # Preserve real isolated shake when supported by strong correspondences.
        for j in range(4):
            filtered = _hampel(values[:,j],win=11,k=5.,floor=3.)
            suspect = np.abs(values[:,j]-filtered) > 3.
            bad |= suspect & ((shifts[:,5] < .65) | (shifts[:,4] < 32)
                              | (np.abs(values[:,j]-filtered) > max(8.,width*.002)))
        bad[0] = False
        if bad.any():
            if bad.mean() > .25:
                raise ValueError("固定机位跟踪不可靠，检查 --roi 后重新配准")
            for j in range(4):
                shifts[:,j] = _fill_nan(np.where(bad,np.nan,shifts[:,j]))
            print(f"已插值修复 {int(bad.sum())} 帧异常配准",flush=True)
    plan["static_guard"] = dict(locked=bool(locked), raw_peak_px=round(peak,3),
                                rejected=np.flatnonzero(bad).tolist())
    return locked or bool(bad.any())


@runlog.traced("registration")
def static_track(files, a, collect_samples):
    rows = None
    if a.row_stabilize:
        if __package__:
            from .static_rows import RowStabilizer
        else:
            from static_rows import RowStabilizer
        rows = RowStabilizer(len(files))
    shifts, w, h, samples = measure(a.tracking_files, a.roi, collect_samples, rows, monitor=a.city_monitor)
    if guard_static(shifts, w, h, a.plan):
        # Row fields and lock masks have already seen the rejected coordinates.
        rows = None
        a.no_lock = True
        samples = []
    if rows is not None:
        accepted = sum(check["accepted"] for check in rows.checks)
        print(f"固定镜头分行补偿：{accepted}/{len(rows.checks)} 个窗口通过验证", flush=True)
        a.plan["row_stabilization"] = dict(active=rows.active, windows=rows.checks)
        if not rows.active:
            rows = None
    else:
        a.plan["row_stabilization"] = dict(active=False, disabled=True)
    guard = a.plan["static_guard"]
    runlog.event("trajectory",width=w,height=h,locked=guard["locked"],peak=guard["raw_peak_px"],
                 rejected=len(guard["rejected"]),rows=rows is not None)
    return shifts, w, h, samples, rows


def save_shifts(outdir,shifts):
    np.savetxt(outdir / "shifts.csv",
               np.c_[np.arange(len(shifts)), shifts[:, 0], shifts[:, 1], shifts[:, 2], shifts[:, 3]],
               delimiter=",", header="frame,dx,dy,theta_deg,scale", comments="",
               fmt=["%d", "%.4f", "%.4f", "%.5f", "%.7f"])


def cmd_run(a):
    if not getattr(a,"deblow",False) and getattr(a,"deblow_region",None) is None:
        a.run_stage = "输入检查"
        a.failure_dir = None
        try:
            dest = a.out.resolve()
            protected = [a.source.resolve()]
            if getattr(a,"references",None):
                protected.append(a.references.resolve())
            if any(p==dest or p in dest.parents for p in protected):
                raise ValueError("输出目录不能放在源素材或参考图目录里，请指定独立的 --out")
            if any(dest in p.parents for p in protected):
                raise ValueError("输出目录不能包含源素材或参考图，请指定独立的 --out")
            a.failure_dir = dest
            if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
                raise ValueError("输出目录已有文件或配置，请使用新的 --out 目录")
            return _run(a)
        except (Exception,SystemExit,KeyboardInterrupt) as error:
            try:
                delivery.failure(a,error,VERSION)
            except Exception:
                print("故障记录无法写入，请保留控制台提示，原有文件不覆盖。",file=sys.stderr)
            raise
    with _highlight_module().Session(a,ffmpeg_exe(a.ffmpeg)) as job:
        return _run(a,job)


class _EncodingFiles:
    """Own only this invocation's pending media. Leave completed QC evidence alone."""
    def __init__(self):
        self.files = {}
        self.active = []

    def stage(self,target):
        import uuid
        if target.exists() or target.is_symlink():
            raise ValueError(f"输出已存在，请使用新目录 {target.name}")
        path = target.with_name(".encoding-"+uuid.uuid4().hex+".mp4")
        self.files[target] = path
        return path

    def publish(self,target):
        import os
        temp = self.files[target]
        if not temp.exists():
            return  # In-memory encoder sinks have no output file.
        if os.name=="nt":
            temp.rename(target)
        else:
            os.link(temp,target)
            temp.unlink()
        del self.files[target]

    def cleanup(self):
        for proc in self.active:
            try:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            except OSError:
                runlog.event("warning",stage="encoding",reason="io_error")
        for path in self.files.values():
            try:
                path.unlink(missing_ok=True)
            except OSError:
                runlog.event("warning",stage="encoding",reason="io_error")


def _run(a,repair=None):
    if repair is not None:
        return _render_run(a,repair,None)
    staging = _EncodingFiles()
    try:
        return _render_run(a,None,staging)
    finally:
        staging.cleanup()


def _ground_span(measured,expected):
    if not np.isfinite([measured,expected]).all():
        raise ValueError(scene_grade.GROUND_ERROR)
    result = dict(method="ground_span",span_px=float(measured),expected_px=float(expected),
                  proxy_width=1920,relative_error=None)
    if max(measured,expected)<5:
        result.update(status="not_required",reason="displacement_below_threshold")
    else:
        error = abs(measured-expected)/max(expected,1.)
        result.update(status="failed" if error>=.25 else "ok",relative_error=float(error))
    return result


def _ground_message(result):
    detail = f"地景跨度（1920 像素宽）轨迹 {result['span_px']:.2f} / 抽样 {result['expected_px']:.2f} 像素"
    if result["status"]=="not_required":
        return detail+"，均小于 5 像素，无需计算相对偏差。"
    return detail+f"，偏差 {result['relative_error']:.1%}"


def _render_run(a,repair,staging):
    src = a.source.resolve()
    outdir = a.out.resolve()
    if src == outdir or src in outdir.parents:
        raise SystemExit("输出目录不能放在源素材里，原始素材必须保持原样")

    if staging and any((outdir/name).exists() for name in ("analysis.json","finalization.json")):
        raise ValueError("该输出目录已有处理记录，请使用新目录")
    a.run_stage = "输入、显影与参考图预检"
    files = open_sequence(a)
    grade = a.grade

    a.run_stage = "机位和场景识别"
    prepare(files, a)
    outdir.mkdir(parents=True, exist_ok=True)
    out_w = a.width
    out_h = a.height or int(round(out_w * 9 / 16))
    if a.no_master and a.panel_mode == "source" and (a.mode == "moving" or a.no_lock):
        # 只生成对比片时，不需要为未生成的 4K 母版预留画幅。
        out_w, out_h = 1920, 1080
    out_h = out_h // 2 * 2

    print(f"源目录 {src}\n帧数 {len(files)}  目标 {out_w}x{out_h} @ {a.fps}fps")

    a.run_stage = "配准"
    print("阶段1/4 配准 ...", flush=True)
    moving = a.mode == "moving"
    rows = None
    if moving:
        reg, shifts, orig_w, orig_h = moving_track(a.tracking_files, a)
        samples = []
        if not a.no_lock:
            print("  移动延时不做山体锁帧（构图在变，静态天际线掩膜无意义），已自动关闭")
        a.no_lock = True
    else:
        shifts, orig_w, orig_h, samples, rows = static_track(files, a, not a.no_lock)
    if a.plan["scene"]["selected"] == "stars" and "span_px" in a.plan:
        from scipy.ndimage import median_filter
        sample = shifts[a.plan["sample_indices"],:4]
        curve = np.column_stack((sample[:,:2]*(1920/orig_w),
                                 960*np.deg2rad(sample[:,2]),960*np.log(sample[:,3])))
        measured = float(np.linalg.norm(np.ptp(median_filter(curve,(3,1),mode="nearest"),axis=0)))
        expected = a.plan["span_px"]
        check = _ground_span(measured,expected)
        a.plan["ground_check"] = check
        if not moving:
            a.plan["endpoint"] = dict(check)
        runlog.event("ground_check",**check)
        if check["status"]=="failed":
            print(_ground_message(check))
            if not getattr(a,"failure_dir",None):
                (outdir/"analysis.json").write_text(json.dumps(a.plan,ensure_ascii=False,indent=2),encoding="utf-8")
            raise ValueError(scene_grade.GROUND_ERROR)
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
    a.plan["max_correction_px"] = [float(max_sx),float(max_sy)]
    if max_sx > .02*orig_w or max_sy > .02*orig_h:
        runlog.event("warning",stage="crop",max_x=max_sx,max_y=max_sy)
        print("警告：安全补偿量超过画幅 2%，请复核跟踪与裁切",flush=True)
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
    if moving:
        corners=np.array([[x0,y0,1],[x0+crop_w-1,y0,1],
                          [x0,y0+crop_h-1,1],[x0+crop_w-1,y0+crop_h-1,1]],np.float64).T
        for k,C in enumerate(Clist):
            points=(C@corners)[:2]
            if (points[0].min()<2 or points[1].min()<2 or
                    points[0].max()>orig_w-3 or points[1].max()>orig_h-3):
                raise ValueError(f"第 {k} 帧裁切超出有效采样范围，请减小平滑窗口")
    sx, sy = crop_w / out_w, crop_h / out_h
    runlog.event("crop",x0=x0,y0=y0,width=crop_w,height=crop_h,max_x=max_sx,max_y=max_sy)
    a.run_stage = "裁切和曝光规划"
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
        with runlog.stage("grade"):
            grade.prepare(a, outdir, align_frame, corr, out_w, out_h)
    reference = audit = None
    if a.references:
        if __package__:
            from .reference_qc import Audit
        else:
            from reference_qc import Audit
        audit = Audit(a)
        with runlog.stage("reference"):
            reference = scene_grade.ReferenceGrade(a, files, outdir)

    # 编码器
    ff = ffmpeg_exe(a.ffmpeg)
    master = outdir / f"master-{out_w}x{out_h}-{int(a.fps)}p.mp4"
    if repair is not None:
        master = master.with_name(master.stem+"_deblow.mp4")
        if a.deblow_region:
            _highlight_module().bounds(a.deblow_region,out_w,out_h)
    verify_output = not a.no_compare and (a.verify if a.verify is not None else a.automatic)
    pending = master.with_name("unchecked-" + master.name) if verify_output or repair is not None else master
    if repair is not None:
        _highlight_module().new_path(master)
        _highlight_module().new_path(pending)
    encode_to = pending
    if staging and not a.no_master:
        if master.exists() or master.is_symlink():
            raise ValueError("母版已存在，请使用新输出目录")
        encode_to = staging.stage(pending)
    common_out = ["-c:v", "libx264", "-preset", a.preset,
                  "-profile:v", "high10", "-level", str(a.level),
                  "-pix_fmt", "yuv420p10le",
                  "-b:v", a.bitrate, "-maxrate", a.bitrate, "-bufsize", "240M",
                  "-g", str(int(a.fps) * 2),
                  "-color_primaries", "bt709", "-color_trc", "bt709",
                  "-colorspace", "bt709", "-color_range", "tv",
                  "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                  "-movflags", "+faststart", str(encode_to)]
    vf_in = "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p10le"
    p_master = None
    if not a.no_master:
        runlog.event("encoder_start",artifact="master",width=out_w,height=out_h,fps=a.fps)
        p_master = subprocess.Popen([ff, "-n" if repair is not None else "-y", "-v", "error",
                                     "-f", "rawvideo", "-pix_fmt", "bgr48le" if grade else "bgr24",
                                     "-s", f"{out_w}x{out_h}", "-r", str(a.fps), "-i", "-",
                                     "-vf", vf_in] + common_out,
                                    stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    if staging and p_master is not None:
        staging.active.append(p_master)
    if repair is not None and p_master is not None:
        repair.active_encoders.append(p_master)
    cw, ch = 1920, 1080
    cmp_enc = {}
    if not a.no_compare:
        f_big, f_small = _font(30), _font(22)
        modes = ["source", "resize"] if a.panel_mode == "both" else [a.panel_mode]
        if repair is not None or grade or (rows is not None and a.panel_mode == "both"):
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
            runlog.event("encoder_start",artifact="comparison",panel=pm,width=cw,height=ch*2,fps=a.fps)
            cmp_enc[pm] = (subprocess.Popen(
                [ff, "-y", "-v", "error",
                 "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{cw}x{ch*2}", "-r", str(a.fps), "-i", "-",
                 "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
                 "-c:v", "libx264", "-preset", a.preset, *rate,
                 "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                 "-color_trc", "bt709", "-colorspace", "bt709",
                 "-movflags", "+faststart", str(staging.stage(cmp_path) if staging else cmp_path)],
                stdin=subprocess.PIPE, stderr=subprocess.PIPE), cmp_path)
            if staging:
                staging.active.append(cmp_enc[pm][0])
            if repair is not None:
                repair.active_encoders.append(cmp_enc[pm][0])
    p_cmp = bool(cmp_enc)

    a.run_stage = "对齐和编码"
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
                audit.before(k,aligned)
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
        if repair is not None:
            out = repair.apply(out,a.fps,len(files))
        if audit is not None:
            audit.after(i,out)
        if p_master is not None:
            try:
                if grade and out.dtype==np.uint16:
                    if __package__:
                        from .output_quality import dither_10bit
                    else:
                        from output_quality import dither_10bit
                    p_master.stdin.write(dither_10bit(out).tobytes())
                else:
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
            if repair is not None:
                lock_tag += " + 局部高光"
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
            runlog.event("progress",stage="rendering",frame=i+1,total=len(files),
                         percent=round(100*(i+1)/len(files),2))
            print(f"  渲染 {i+1}/{len(files)}", flush=True)

    a.run_stage = "编码收尾"
    print("阶段4/4 收尾 ...", flush=True)
    closers = [(p_master, "母版")] + [(pr, f"对比片 {p.name}") for pr, p in cmp_enc.values()]
    for proc, name in closers:
        if proc is None:
            continue
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        code = proc.wait()
        runlog.event("encoder_exit",artifact="master" if proc is p_master else "comparison",
                     code=code,status="failed" if code else "success")
        if code != 0:
            print(err[-2500:])
            raise SystemExit(f"{name}编码失败 exit={code}")

    if staging:
        staging.active.clear()
        for target in list(staging.files):
            staging.publish(target)
    save_shifts(outdir,shifts)
    if moving:
        a.plan.update(reg=reg, smooth=a.smooth)
    a.plan["crop"] = [crop_w, crop_h, x0, y0]
    a.plan["lock"] = alpha is not None
    if cmp_enc and verify_output:
        a.run_stage = "对比片复测"
        print("正在复测对比片 ...", flush=True)
        _, cmp_path = next(iter(cmp_enc.values()))
        with runlog.stage("validation"):
            qc = check_comparison(cmp_path, a.roi, len(files))
        runlog.event("quality",status={"已测量":"measured","无改善":"unchanged","片段过短，仅检查帧数":"short"}.get(qc["status"],"blocked"),
                     delta=qc.get("delta",{}).get("jitter_px"),
                     flicker_delta=qc.get("delta",{}).get("flicker_ev"),
                     frames=qc.get("frames"),coverage=qc.get("coverage"),
                     raw_jitter=qc.get("raw",{}).get("jitter_px"),jitter=qc.get("processed",{}).get("jitter_px"),
                     raw_flicker=qc.get("raw",{}).get("flicker_ev"),flicker=qc.get("processed",{}).get("flicker_ev"))
        a.plan["comparison"] = qc
        print("对比片复测", json.dumps(qc, ensure_ascii=False), flush=True)
        if qc["status"] not in ("已测量", "无改善", "片段过短，仅检查帧数"):
            runlog.event("blocked",reason="qc_failed")
            a.plan["delivery"] = "复测未通过"
            if not getattr(a,"failure_dir",None):
                (outdir / "analysis.json").write_text(
                    json.dumps(a.plan, ensure_ascii=False, indent=2), encoding="utf-8")
            raise SystemExit("复测未通过，未发布母版：" + qc["status"])
    if repair is not None:
        if len(repair.processor.rows)!=len(files):
            raise ValueError("高光修复帧数不完整")
        repair.finish(None if a.no_master else master,a.fps)
        a.plan["deblow"] = dict(enabled=True,frames=len(files),manual=bool(a.deblow_region))
    a.run_stage = "发布母版"
    if not a.no_master and pending != master:
        if repair is not None:
            _highlight_module().publish(pending,master)
            if pending.exists():
                pending.unlink()
        else:
            if sys.platform=="win32":
                pending.rename(master)
            else:
                import os
                os.link(pending,master)
                pending.unlink()
    # 预览副本：母版是 120 Mbps 10bit，很多机器/手机解不动，播放时掉帧会被当成「抖」。
    # 所以另出一份 4K 8bit、45 Mbps 封顶的 review 文件，专门用来在电脑和手机上看。
    if a.review and not a.no_master:
        rv = outdir / ("master-review-4k-45M_deblow.mp4" if repair is not None else "master-review-4k-45M.mp4")
        print(f"  预览副本: {rv.name}（4K 8bit，码率封顶 45 Mbps）", flush=True)
        runlog.event("encoder_start",artifact="preview")
        r = subprocess.run([ff, "-y", "-v", "error", "-i", str(master),
                            "-c:v", "libx264", "-preset", "medium", "-crf", "21",
                            "-maxrate", "45M", "-bufsize", "90M",
                            "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                            "-color_trc", "bt709", "-colorspace", "bt709",
                            "-movflags", "+faststart", str(staging.stage(rv) if staging else rv)],
                           capture_output=True)
        runlog.event("encoder_exit",artifact="preview",code=r.returncode,status="warning" if r.returncode else "success")
        if staging and not r.returncode:
            staging.publish(rv)
        if r.returncode != 0:
            print("  预览副本转码失败：" + r.stderr.decode("utf-8", "replace")[-800:])
    a.run_stage = "参考帧复核"
    if audit is not None:
        audit.finish(None if a.no_master else master)
        runlog.event("reference_qc",status=a.reference_info["judgement"],
                     delta_e00_median=a.reference_info["delta_e00_median"],
                     delta_e00_p90=a.reference_info["delta_e00_p90"])
        a.plan["grade"]["reference"].update({key:a.reference_info[key] for key in
                ("delta_e00_median","delta_e00_p90","judgement","criterion")})
    if repair is None and not a.no_master and master.is_file() and master.stat().st_size:
        a.plan["published"] = _cache_tools().published(master,[p for _,p in cmp_enc.values()],
                                                       a.input_info.get("cache")=="develop")
    a.run_stage = "写入交付报告"
    a.plan["no_master"] = bool(a.no_master)
    conclusions = delivery.summary(a.plan) if repair is None else []
    report = [
        f"版本 {VERSION}",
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
        f"山体时域锁帧（多帧混合，独立于地景配准）: {'关闭' if alpha is None else f'{a.win} 帧滑动平均，覆盖 {100*alpha.mean():.1f}%'}"
        + ("" if alpha is None or not a.band else f"（仅条带 y {a.band[0]:.2f}–{a.band[1]:.2f}）"),
        "去闪: " + (f"按 look.static 测光，强度 {grade.strength}" if grade and grade.use_regions else
                   "关闭" if corr is None else
                   f"开（强度 {a.defl_strength}，σ {a.defl_sigma} 帧，限幅 ±{a.defl_limit} EV，最大校正 {np.abs(evser).max():.3f} EV）"),
        f"对比片: " + ("无" if not p_cmp else "、".join(
            f"{p.name}（{'原图面积滤波' if pm == 'source' else '从成片缩小'}）"
            for pm, (_pr, p) in cmp_enc.items())),
    ]
    if "ground_check" in a.plan:
        report.append(_ground_message(a.plan["ground_check"]))
    if moving:
        endpoint = a.plan["endpoint"]
        report.append((f"端点核对 {endpoint['method']}，偏差 {endpoint['relative_error']:.2%}"
                       if endpoint["trusted"] else "本次未做端点核对，匹配证据不足或冲突，请人工复核"))
        if endpoint.get("guidance"):
            report.append(endpoint["guidance"])
    if grade:
        report.append(f"输入 {a.input_info['type']}，线性 RGB 调色，SDR 曲线 {a.plan['grade']['curve']}")
    scene = a.plan.get("scene",{})
    if scene.get("tracking")=="ground_contours":
        counts = [f.contour_count for f in a.tracking_files if hasattr(f,"contour_count")]
        evidence = f"统计 {len(counts)} 帧，地景轮廓数中位值 {np.median(counts):g}" if counts else "无可用轮廓统计"
        report.append(f"星空/地景分层判定：{scene.get('star_samples',0)}/{scene.get('samples',0)} 个抽样符合星空特征，{evidence}。")
        report.append("增稳以地景轮廓为依据，配准时抑制星点。几何校正作用于整幅画面，保留星体相对地景的运动。")
        report.append("星空去闪：" + ("按 look 分区设置执行。" if grade and grade.use_regions else
                       "关闭。" if corr is None else f"随画面校正，强度 {a.defl_strength:.2f}，未单独锁定天空。"))
    if a.city_monitor is not None:
        city = a.plan["scene"]["city"]
        report.append(f"城市光线 {city['label']}，亮灯保护峰值帧 {[e['peak'] for e in city['events']]}")
        if city["events"]:
            report.append("集中亮灯期间优先保留真实亮度变化，去闪减弱，闪烁指标可能不降。")
    if not moving:
        report.append("分行补偿: " + ("开启" if rows is not None else "关闭，未取得有效窗口或本次已禁用"))
    if getattr(a,"input_info",{}).get("cache")=="develop":
        _cache_tools().report(outdir,report)
    if getattr(a,"input_info",{}).get("type")=="linear":
        report.append(f"复用缓存，白平衡 {a.input_info.get('wb')}，核对状态 {a.input_info.get('cache_state')}")
    if "published" in a.plan:
        action = ("定稿将回收本次 RAW 显影缓存。" if a.plan["published"]["owned_cache"]
                  else "本次没有自建显影缓存，外部缓存保持原样。")
        report.append("交付选择：确认定稿 / 继续调整 / 稍后处理。"+action+"默认保留对比片，未确认前保留全部文件。")
    if repair is None:
        report.extend(delivery.detail(a.plan.get("reference",{})))
        report.extend(conclusions)
    analysis = json.dumps(a.plan,ensure_ascii=False,indent=2)
    (outdir / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    (outdir / "analysis.json").write_text(analysis, encoding="utf-8")
    runlog.event("result",master=not a.no_master,comparisons=len(cmp_enc),verified=bool(cmp_enc and verify_output),
                 frames=len(files),width=out_w,height=out_h)
    print(f"\n完成，全部输出在 {outdir}")
    print("\n".join(report))


# ---------------------------------------------------------------- probe
def cmd_probe(a):
    src = a.source.resolve()
    files = open_sequence(a)
    prepare(files, a)
    if a.mode == "moving":
        reg, shifts, orig_w, orig_h = moving_track(a.tracking_files, a)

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
    runlog.event("result",frames=len(files),width=orig_w,height=orig_h,mode=a.mode)


# ---------------------------------------------------------------- CLI
def _highlight_module():
    if __package__:
        from . import deblow
    else:
        import deblow
    return deblow


def _highlight_options(parser):
    parser.add_argument("--deblow-region",type=lambda text:_highlight_module().region(text),
                        help="显式指定输出画面 x,y,w,h，像素或全部归一化")
    parser.add_argument("--reference",type=Path,help="发光面参考静帧，与 --references 分开")
    parser.add_argument("--target-l",type=float,default=150.)
    parser.add_argument("--strength",default="auto",help="auto 或保留亮度系数，light/medium/strong 为 0.85/0.72/0.60，0 旁路")
    parser.add_argument("--ground",type=float,default=.15)
    parser.add_argument("--chroma",type=float,default=.8)
    parser.add_argument("--texture",type=float,default=.08)
    parser.add_argument("--report",type=Path)


def _cache_tools():
    if __package__:
        from . import cache_clean
    else:
        import cache_clean
    return cache_clean


def doctor():
    """Check the actual Python modules and encoder before processing a sequence."""
    import av
    import rawpy
    import scipy
    import PIL

    print(VERSION, sys.executable)
    for module in (cv2, np, scipy, PIL, rawpy, av):
        print(module.__name__, module.__version__)
    tl_media.engine()
    print("RAW engine OK")
    ff = ffmpeg_exe(None)
    for pixel_format in ("yuv420p", "yuv420p10le"):
        result = subprocess.run(
            [ff, "-v", "error", "-f", "lavfi", "-i", "color=size=64x64,format=" + pixel_format,
             "-frames:v", "1", "-c:v", "libx264", "-pix_fmt", "+" + pixel_format,
             "-vf", "format=" + pixel_format, "-f", "null", "-"],
            capture_output=True, timeout=30)
        if result.returncode:
            raise RuntimeError(f"FFmpeg 编码测试失败 {pixel_format}：{result.stderr.decode(errors='replace')}")
    print("FFmpeg libx264 8/10 bit OK", ff)
    font = _font(30)
    print("中文标注" if bytes(font.getmask("原")) != bytes(font.getmask("始")) else "使用英文标注")


def main():
    if sys.argv[1:] == ["doctor"]:
        return doctor()
    ap = argparse.ArgumentParser(description="延时增稳 / 山体锁定 / 交付编码")
    ap.add_argument("--version",action="version",version=VERSION)
    sub = ap.add_subparsers(dest="cmd", required=True)

    final = sub.add_parser("finalize",allow_abbrev=False,help="单组普通母版的交付决策，默认仅预览")
    final.add_argument("--out",type=Path,required=True)
    final.add_argument("--decision",choices=("final","adjust","later"),default=None,help="省略只预览。回收必须同时指定 --decision final --yes")
    final.add_argument("--yes",action="store_true",help="确认定稿并回收本次生成的显影缓存")
    final.add_argument("--remove-compare",action="store_true",help="额外移除本次对比片，须单独明确要求")
    log = final.add_mutually_exclusive_group()
    log.add_argument("--log-dir",type=Path)
    log.add_argument("--no-log",action="store_true")
    final.set_defaults(input="linear",look=None,limit=0,root=None)

    cleanup = sub.add_parser("clean",allow_abbrev=False,help="预览可回收的显影缓存，仅 --yes 执行")
    target = cleanup.add_mutually_exclusive_group(required=True)
    target.add_argument("--out",type=Path,help="一组已完成 RAW 输出")
    target.add_argument("--root",type=Path,help="只扫描一级输出子目录")
    cleanup.add_argument("--develop-only",action="store_true",help="仅回收已核实的显影 NPY（唯一模式）")
    cleanup.add_argument("--yes",action="store_true",help="确认回收")
    log = cleanup.add_mutually_exclusive_group()
    log.add_argument("--log-dir",type=Path)
    log.add_argument("--no-log",action="store_true")
    cleanup.set_defaults(input="linear",look=None,limit=0)

    def add_common(p):
        p.add_argument("source", type=Path, help="图片序列目录（只读）")
        tl_media.add_input(p)
        p.add_argument("--cache-source",type=Path,help="原片迁移后指定核对目录")
        p.add_argument("--allow-cache-mismatch",action="store_true",help="显式接受原片或参数不符，保留缓存实际参数")
        p.add_argument("--margin",type=float,help="仅核对已有缓存的预留边距")
        p.add_argument("--align",type=float,nargs=4,help="仅核对已有缓存的对齐区域")
        p.add_argument("--scene", default="auto", choices=("auto","nature","city","stars","neutral"),
                       help="参考图过渡策略，自动识别、自然、城市、星空或按时间平滑")
        p.add_argument("--references", type=Path, help="调色 JPG 或独立目录")
        p.add_argument("--ref-at",action="append",help="按参考图文件名顺序指定 first、last 或 0 基帧号，可重复或逗号分隔")
        p.add_argument("--ref-match",choices=("auto","name","single","index","exif"),default="auto")
        p.add_argument("--ref-time-tolerance",type=float,default=2.,help="匹配拍摄时间时容差秒数，默认 2")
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

    v = sub.add_parser("deblow",allow_abbrev=False,help="明确要求时处理成品视频的局部高光")
    v.add_argument("--in",dest="source",type=Path,required=True)
    v.add_argument("--out",type=Path,required=True)
    v.add_argument("--ffmpeg")
    log = v.add_mutually_exclusive_group()
    log.add_argument("--log-dir",type=Path)
    log.add_argument("--no-log",action="store_true")
    _highlight_options(v)
    v.set_defaults(look=None,limit=0,input="video")
    r = sub.add_parser("run", allow_abbrev=False, help="出母版 + 对比片")
    r.add_argument("--deblow",action="store_true",help="显式启用单个发光面高光压缩")
    _highlight_options(r)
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
    if a.cmd in ("clean","finalize"):
        a.source = a.out or a.root
        if not a.log_dir:
            a.no_log = True
    with runlog.session(a,VERSION):
        return _dispatch(ap,a)


def _dispatch(ap,a):
    if a.cmd=="finalize":
        return _cache_tools().finalize(a)
    if a.cmd=="clean":
        return _cache_tools().clean(a)
    if a.cmd=="deblow":
        return _highlight_module().video(a,ffmpeg_exe(a.ffmpeg))
    if a.cmd in ("inspect","probe","run"):
        if not a.references and (a.ref_at or a.ref_match!="auto" or a.ref_time_tolerance!=2.):
            ap.error("参考图定位参数需要 --references")
        if not math.isfinite(a.ref_time_tolerance) or a.ref_time_tolerance<0:
            ap.error("--ref-time-tolerance 需为非负秒数")
    if a.cmd=="run" and not a.deblow and a.deblow_region is None:
        if a.reference or a.report or a.strength!="auto" or (a.target_l,a.ground,a.chroma,a.texture)!=(150.,.15,.8,.08):
            ap.error("高光参数需明确指定 --deblow 或 --deblow-region；整段仿色使用 --references")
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
