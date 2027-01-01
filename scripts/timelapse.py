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
import shutil
import subprocess
import sys
import threading
from collections import deque
from dataclasses import dataclass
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
    from .recognition import (inspect_motion, check_comparison, check_master_quality,
                              verify_video, _pair, _gray)
else:
    import tl_media, scene_grade, runlog, delivery
    from recognition import (inspect_motion, check_comparison, check_master_quality,
                             verify_video, _pair, _gray)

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
MAX_INTERP_GAP = 5      # 连续缺测帧上限，超过则不静默插值
FPS_NTSC = {
    "23.976": (24000, 1001), "23.98": (24000, 1001),
    "29.97": (30000, 1001), "29.98": (30000, 1001),
    "47.952": (48000, 1001), "59.94": (60000, 1001),
    "59.98": (60000, 1001), "119.88": (120000, 1001),
}


def parse_fps(value):
    """把整数、十进制或 24000/1001 这样的有理数统一为 (num, den)。"""
    if isinstance(value, (tuple, list)) and len(value) == 2:
        num, den = int(value[0]), int(value[1])
    elif isinstance(value, str) and "/" in value:
        left, right = value.strip().split("/", 1)
        num, den = int(left), int(right)
    else:
        text = str(value).strip()
        if text in FPS_NTSC:
            num, den = FPS_NTSC[text]
        else:
            number = float(text)
            if not math.isfinite(number) or number <= 0:
                raise ValueError("帧率应为正数")
            for label, pair in FPS_NTSC.items():
                near = pair[0] / pair[1]
                if abs(number - near) <= 0.002:
                    num, den = pair
                    break
            else:
                if abs(number - round(number)) < 1e-9:
                    num, den = int(round(number)), 1
                else:
                    scale = 1000000
                    num = int(round(number * scale))
                    den = scale
                    from math import gcd
                    g = gcd(num, den)
                    num, den = num // g, den // g
    if num <= 0 or den <= 0:
        raise ValueError("帧率应为正数")
    from math import gcd
    g = gcd(num, den)
    num, den = num // g, den // g
    return int(num), int(den)


def fps_info(value):
    num, den = parse_fps(value)
    val = num / den
    if den == 1:
        label = f"{num}p"
    else:
        label = f"{val:.3f}".rstrip("0").rstrip(".") + "p"
    return dict(num=num, den=den, ratio=f"{num}/{den}", value=val, label=label)


def _ffmpeg_rate(fps):
    """ffmpeg 的 -r 参数：整数帧率用 25.0，非整数保留有理数。"""
    if fps["den"] == 1:
        return f"{fps['num']}.0"
    return fps["ratio"]


def normalize_trajectory(shifts):
    """共用轨迹规范化入口：在插值/平滑前展开角度，保留原始缩放列。"""
    out = np.array(shifts, dtype=np.float64, copy=True)
    if out.ndim == 2 and len(out):
        out[:, 2] = np.degrees(np.unwrap(np.radians(out[:, 2])))
    return out


def _angle_delta(a, b):
    return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)


# ---------------------------------------------------------------- 基础工具
def natural_key(p: Path):
    # Full natural order: compare text chunks case-insensitively and digit runs
    # numerically. Including the full filename makes ties deterministic instead
    # of depending on directory enumeration order.
    parts = []
    for name in (p.stem, p.suffix, p.name):
        chunk = ""
        digits = None
        for char in name.casefold():
            is_digit = char.isdigit()
            if digits is None:
                digits = is_digit
            if is_digit != digits:
                parts.append((0, int(chunk)) if digits else (1, chunk))
                chunk = ""
                digits = is_digit
            chunk += char
        if chunk:
            parts.append((0, int(chunk)) if digits else (1, chunk))
    return tuple(parts)


def imread_any(path: Path):
    if hasattr(path, "proxy"):
        return path.proxy()
    # Shared decoder: rejects alpha/unsupported depth instead of silently
    # dropping channels, applies orientation/ICC, and preserves 16-bit RGB
    # code values. Render paths use tl_media.Frame.linear() for linear RGB.
    return tl_media.read_image_bgr(Path(path))


def ffmpeg_exe(explicit: str | None) -> str:
    if explicit:
        return explicit
    if imageio_ffmpeg is not None:
        return imageio_ffmpeg.get_ffmpeg_exe()
    return "ffmpeg"


def bandpass(g, sigma=5.0, *, floor=60.0):
    z = np.log2(np.maximum(g.astype(np.float32), floor))
    z -= cv2.GaussianBlur(z, (0, 0), sigma)
    return np.uint8(np.clip(128.0 + 60.0 * z, 0, 255))


@runlog.traced("input")
def open_sequence(a):
    return tl_media.open_sequence(a, JPEG_EXT, natural_key)


# ---------------------------------------------------------------- 阶段1 配准
def measure(files, roi, collect_samples=True, rows=None, monitor=None, exclude=None):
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
            pw = min(orig_w, PROXY_W)
            k = orig_w / pw
            ph = max(1, int(round(orig_h / k)))
        g = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_AREA)
        proxy = g

        if ref is None:
            x0, y0 = int(roi[0] * pw), int(roi[1] * ph)
            x1, y1 = int(roi[2] * pw), int(roi[3] * ph)
            mask = np.zeros_like(proxy)
            mask[max(0, y0):min(ph, y1), max(0, x0):min(pw, x1)] = 255
            for box in (exclude or []):
                ex, ey, eu, ev = np.rint(
                    np.asarray(box, np.float64)*[pw, ph, pw, ph]).astype(int)
                mask[max(0, ey):min(ph, ev), max(0, ex):min(pw, eu)] = 0
            # The fixed log floor can flatten an entire twilight city. Choose
            # once on the unmasked reference ground, keeping the same transfer
            # for every frame. Leave bright, flat and star-contour inputs alone.
            floor = 60.0
            ground = proxy[mask != 0]
            if ground.size and not isinstance(p, scene_grade.GroundFrame):
                low, high = np.percentile(ground, [10, 90])
                if high < floor and high - low >= 8:
                    floor = max(8.0, float(low) * .75)
            ref = bandpass(proxy, floor=floor)
            pts = cv2.goodFeaturesToTrack(ref, 1400, 0.008, 10, mask=mask, blockSize=7)
            if pts is None or len(pts) < 12:
                if isinstance(p,scene_grade.GroundFrame):
                    raise ValueError(scene_grade.GROUND_ERROR)
                raise SystemExit("ROI 内特征点不足，换个 --roi")
            shifts.append((0.0, 0.0, 0.0, 1.0, len(pts), 1.0))
            if rows is not None:
                rows.add(_mask_for_rows(proxy, exclude))
            if collect_samples and i in sample_idx:
                samples.append(cv2.resize(full, (pw, ph), interpolation=cv2.INTER_AREA))
            continue

        g = bandpass(proxy, floor=floor)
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
            rows.add(_mask_for_rows(proxy, exclude), A)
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


def _sift_pair(ga, gb, min_match=25, mask=None):
    """SIFT + RANSAC 估计 ga -> gb 的相似变换（代理坐标）。失败返回 None。"""
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=5000)
    ka, da = _SIFT.detectAndCompute(ga, mask)
    kb, db = _SIFT.detectAndCompute(gb, mask)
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


def _fill_nan(x, max_gap=None):
    """线性插值补缺失步；给定 max_gap 时，超长连续缺口保持 NaN 不静默插值。"""
    x = np.array(x, dtype=np.float64)
    idx = np.arange(len(x))
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return np.zeros_like(x)
    if ok.sum() == 1:
        return np.full_like(x, float(x[ok][0]))
    filled = np.interp(idx[~ok], idx[ok], x[ok])
    if max_gap is not None:
        missing = np.flatnonzero(~ok)
        keep = np.ones(len(missing), bool)
        if len(missing):
            splits = np.split(missing, np.flatnonzero(np.diff(missing) != 1) + 1)
            for run in splits:
                if len(run) > max_gap:
                    keep[np.isin(missing, run)] = False
        temp = x.copy()
        temp[missing[keep]] = filled[keep]
        return temp
    x[~ok] = filled
    return x


def _roi_mask(shape, roi, exclude=None):
    h, w = shape
    mask = np.zeros((h, w), np.uint8)
    x, y, u, v = np.rint(np.asarray(roi)*[w, h, w, h]).astype(int)
    mask[max(0, y):min(h, v), max(0, x):min(w, u)] = 255
    for box in (exclude or []):
        ex, ey, eu, ev = np.rint(np.asarray(box)*[w, h, w, h]).astype(int)
        mask[max(0, ey):min(h, ev), max(0, ex):min(w, eu)] = 0
    return mask


def _mask_for_rows(gray, exclude):
    """把 --exclude 区域替换为平滑低通，避免分行补偿在排除区内取角点。"""
    if not exclude or gray is None or gray.ndim != 2:
        return gray
    h, w = gray.shape
    keep = np.ones((h, w), np.uint8)
    changed = False
    for box in exclude:
        ex, ey, eu, ev = np.rint(
            np.asarray(box, np.float64)*[w, h, w, h]).astype(int)
        ex, eu = max(0, ex), min(w, eu)
        ey, ev = max(0, ey), min(h, ev)
        if eu > ex and ev > ey:
            keep[ey:ev, ex:eu] = 0
            changed = True
    if not changed:
        return gray
    if not keep.any():
        return np.full_like(gray, 128)
    src = gray.astype(np.float32)
    sigma = max(3.0, min(h, w)/180.0)
    excluded = (keep == 0).astype(np.uint8)
    pad = int(math.ceil(3.0*sigma))
    if pad > 0:
        excluded = cv2.dilate(
            excluded, np.ones((2*pad+1, 2*pad+1), np.uint8))
    alpha = cv2.GaussianBlur(
        (1 - excluded).astype(np.float32), (0, 0), sigma)
    smooth = cv2.GaussianBlur(src, (0, 0), max(6.0, 2.0*sigma))
    blended = src*alpha + smooth*(1.0 - alpha)
    return np.uint8(np.clip(blended + 0.5, 0, 255))


def _spatial_bins(points, roi, w, h, bins=4):
    x0, y0, x1, y1 = np.asarray(roi)*[w, h, w, h]
    out = np.zeros((bins, bins), np.float64)
    if not len(points):
        return out.tolist()
    bx = np.clip(((points[:, 0]-x0)/max(1.0, x1-x0)*bins).astype(int), 0, bins-1)
    by = np.clip(((points[:, 1]-y0)/max(1.0, y1-y0)*bins).astype(int), 0, bins-1)
    np.add.at(out, (by, bx), 1)
    out /= out.sum()
    return out.tolist()


def _missing_intervals(x, max_gap):
    """返回超长连续缺测区间，不把长缺口插值成看似可信的轨迹。"""
    missing = np.flatnonzero(~np.isfinite(x))
    bad = []
    if len(missing):
        for run in np.split(missing, np.flatnonzero(np.diff(missing) != 1)+1):
            if len(run) > max_gap:
                bad.append((int(run[0]), int(run[-1])))
    return bad


@runlog.traced("lk")
def measure_chain(files, roi, redetect=30, gate_deg=2.0, gate_scale=0.03, gate_px=40.0, monitor=None,
                  exclude=None, diagnostics=None):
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
    methods = []
    coverage = []
    anchor_errors = []
    mask = None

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
            mask = _roi_mask(g.shape, roi, exclude)
            pts = cv2.goodFeaturesToTrack(g, 1400, 0.008, 10, mask=mask, blockSize=7)
            if pts is None or len(pts) < 12:
                raise SystemExit("ROI 内特征点不足，换个 --roi")
            steps.append(None)
            info.append((len(pts), 1.0))
            methods.append("first")
            coverage.append([[0.0]*4 for _ in range(4)])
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
        method = "missing"
        inlier_points = None
        if len(aa) >= 12:
            Ap, inl = cv2.estimateAffinePartial2D(aa, bb, method=cv2.RANSAC,
                                                  ransacReprojThreshold=0.8, confidence=0.999)
            if Ap is not None:
                ratio = float((inl.ravel() == 1).mean())
                inlier_points = aa[inl.ravel() == 1]
                th_p = math.degrees(math.atan2(Ap[1, 0], Ap[0, 0]))
                sc_p = float(np.hypot(Ap[0, 0], Ap[1, 0]))
                tr_p = float(np.hypot(Ap[0, 2], Ap[1, 2]))
                if (ratio >= 0.30 and abs(th_p) <= gate_deg
                        and abs(sc_p - 1.0) <= gate_scale and tr_p <= gate_px):
                    # 注意：转成「画幅中心位移」参数，_A_of 才能原样还原；
                    # 直接用仿射矩阵的原始平移项再回填会带上 (R-I)·c 的偏置，逐帧累积成螺旋。
                    step_par = _params_from_T(np.vstack([Ap, [0, 0, 1]]), 1.0, PROXY_W, ph)
                    method = "lk"
                else:
                    rejected += 1

        if step_par is None:
            # 兜底：SIFT 直接估这一对相邻帧，好过把这一帧冻成上一帧
            Af = _sift_pair(prev, g, mask=mask)
            if Af is not None:
                th_f = math.degrees(math.atan2(Af[1, 0], Af[0, 0]))
                sc_f = float(np.hypot(Af[0, 0], Af[1, 0]))
                tr_f = float(np.hypot(Af[0, 2], Af[1, 2]))
                if (abs(th_f) <= gate_deg * 1.5 and abs(sc_f - 1.0) <= gate_scale * 1.5
                        and tr_f <= gate_px):
                    step_par = _params_from_T(Af, 1.0, PROXY_W, ph)
                    fallback += 1
                    method = "sift_fallback"

        steps.append(step_par)
        info.append((len(aa), ratio))
        methods.append(method)
        coverage.append(_spatial_bins(inlier_points if inlier_points is not None else aa,
                                      roi, PROXY_W, ph))

        if i % redetect == 0 or ratio < 0.30:
            Aa = _sift_pair(anchor_gray, g, mask=mask)
            if Aa is not None:
                anchors.append((i, anchor_idx, Aa))
                p_anchor = _params_from_T(Aa, 1.0, PROXY_W, ph)
                anchor_errors.append(dict(frame=int(i), anchor=int(anchor_idx),
                                          dx=float(p_anchor[0]), dy=float(p_anchor[1]),
                                          angle=float(p_anchor[2]), scale=float(p_anchor[3])))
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
    failed_intervals = []
    raw_sp = sp.copy()
    raw_sp[0] = (0.0, 0.0, 0.0, 1.0)
    for c in range(4):
        col = _fill_nan(sp[:, c], max_gap=MAX_INTERP_GAP)
        for start, end in _missing_intervals(col, MAX_INTERP_GAP):
            failed_intervals.append(dict(start=start, end=end, reason="missing_correspondence"))
        if not np.isfinite(col).all():
            # 超长缺测不可静默插值。保留缺失区间并中止，让用户分段或换配准器。
            if diagnostics is not None:
                diagnostics.update(methods=methods, coverage=coverage, anchors=anchor_errors,
                                   failed_intervals=_merge_intervals(failed_intervals),
                                   roi=list(roi), exclude=[list(e) for e in (exclude or [])],
                                   model="similarity")
            bad = _missing_intervals(col, 0)
            where = bad[0] if bad else (int(np.flatnonzero(~np.isfinite(col))[0]),)*2
            raise ValueError(f"第 {where[0]+1}-{where[1]+1} 帧连续缺测超过 {MAX_INTERP_GAP} 帧，"
                             "请分段处理、调整 ROI 或改用其他 --reg")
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
    out = normalize_trajectory(out)
    if diagnostics is not None:
        diagnostics.update(methods=methods, coverage=coverage, anchors=anchor_errors,
                           failed_intervals=_merge_intervals(failed_intervals),
                           roi=list(roi), exclude=[list(e) for e in (exclude or [])],
                           model="similarity")
    print(f"  稳健化：闸门拦下 {rejected}，SIFT 兜底 {fallback}，锚定命中 {len(anchors)}/缺失 {sift_miss}，"
          f"其中真需要修正 {fixed}", flush=True)
    return np.array(out), orig_w, orig_h


def _merge_intervals(items):
    if not items:
        return []
    ordered = sorted((int(x["start"]), int(x["end"]), x.get("reason", "")) for x in items)
    out = [list(ordered[0])]
    for start, end, reason in ordered[1:]:
        if start <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end, reason])
    return [dict(start=a, end=b, reason=r) for a, b, r in out]


@runlog.traced("ecc")
def measure_ecc(files, roi, motion="euclidean", min_cc=0.55, redetect=30, verbose=True, monitor=None,
                exclude=None, diagnostics=None):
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
    mask = None
    methods = []
    anchor_errors = []
    ecc_coverage = None

    for i, p in enumerate(files):
        full = imread_any(p)
        if monitor is not None:
            monitor.observe(i, full)
        if prev is None:
            orig_h, orig_w = full.shape[:2]
            k = orig_w / PROXY_W
            ph = int(round(orig_h / k))
            mask = _roi_mask((ph, PROXY_W), roi, exclude)
            sample_pts = _grid(roi, PROXY_W, ph, 16, 16)
            if exclude:
                keep = np.ones(len(sample_pts), bool)
                for ex0, ey0, ex1, ey1 in np.asarray(exclude, np.float64):
                    keep &= ~((sample_pts[:, 0] >= ex0*(PROXY_W-1)) & (sample_pts[:, 0] <= ex1*(PROXY_W-1)) &
                              (sample_pts[:, 1] >= ey0*(ph-1)) & (sample_pts[:, 1] <= ey1*(ph-1)))
                sample_pts = sample_pts[keep]
            ecc_coverage = _spatial_bins(sample_pts, roi, PROXY_W, ph)
        g = cv2.resize(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY),
                       (PROXY_W, ph), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if prev is None:
            steps.append(None)
            info.append((np.count_nonzero(g), 1.0))
            methods.append("first")
            prev = g
            anchor_gray, anchor_idx = g.copy(), 0
            continue

        warp = np.eye(2, 3, dtype=np.float32) if prev_warp is None else prev_warp.copy()
        cc, W_ = 0.0, None
        method = "ecc"
        try:
            cc, W_ = cv2.findTransformECC(prev, g, warp.copy(), mode, crit, mask, 3)
        except cv2.error:
            cc, W_ = 0.0, None

        par = None
        if W_ is not None and cc >= min_cc:
            T = np.vstack([W_, [0, 0, 1]]).astype(np.float64)
            par = _params_from_T(T, 1.0, PROXY_W, ph)
            if motion == "affine":
                # 渲染链只支持相似变换，不把压回四参数的矩阵称作仿射。
                method = "ecc_affine_similarity_projected"
            prev_warp = W_.copy()
            # 用上一对增量当下一对的初值，但只保留平移与角度，别让累积误差滚大
            prev_warp[0, 2] = prev_warp[1, 2] = 0.0
        else:
            bad += 1
            prev_warp = None
            method = "missing"

        steps.append(par)
        info.append((np.count_nonzero(g), float(cc)))
        methods.append(method)

        # 长基线锚定：修掉逐对累积的漂移（每 redetect 帧一次，末帧也补一次）
        if i % redetect == 0 or i + 1 == n:
            if anchor_gray is not None and i - anchor_idx >= 3:
                At = np.eye(2, 3, dtype=np.float32)
                try:
                    cc2, At = cv2.findTransformECC(anchor_gray, g, At, mode, crit_anchor, mask, 5)
                except cv2.error:
                    cc2, At = 0.0, None
                if At is not None and cc2 >= min_cc * 0.8:
                    anchors.append((i, anchor_idx, np.vstack([At, [0, 0, 1]]).astype(np.float64)))
                    p_anchor = _params_from_T(np.vstack([At, [0, 0, 1]]), 1.0, PROXY_W, ph)
                    anchor_errors.append(dict(frame=int(i), anchor=int(anchor_idx),
                                              cc=float(cc2), dx=float(p_anchor[0]),
                                              dy=float(p_anchor[1]), angle=float(p_anchor[2]),
                                              scale=float(p_anchor[3])))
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
    failed_intervals = []
    for c in range(4):
        col = _fill_nan(sp[:, c], max_gap=MAX_INTERP_GAP)
        for start, end in _missing_intervals(col, MAX_INTERP_GAP):
            failed_intervals.append(dict(start=start, end=end, reason="ecc_failed"))
        if not np.isfinite(col).all():
            if diagnostics is not None:
                diagnostics.update(methods=methods, anchors=anchor_errors,
                                   coverage=[ecc_coverage]*n,
                                   points=[int(item[0]) for item in info],
                                   quality=[float(item[1]) for item in info],
                                   failed_intervals=_merge_intervals(failed_intervals),
                                   roi=list(roi), exclude=[list(e) for e in (exclude or [])],
                                   model="similarity" if motion == "euclidean"
                                   else "affine_projected_to_similarity")
            bad_run = _missing_intervals(col, 0)
            where = bad_run[0] if bad_run else (int(np.flatnonzero(~np.isfinite(col))[0]),)*2
            raise ValueError(f"第 {where[0]+1}-{where[1]+1} 帧 ECC 连续缺测超过 {MAX_INTERP_GAP} 帧，"
                             "请分段处理、调整 ROI 或改用其他 --reg")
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
    out = normalize_trajectory(out)
    if diagnostics is not None:
        diagnostics.update(methods=methods, anchors=anchor_errors,
                           coverage=[ecc_coverage]*n,
                           points=[int(item[0]) for item in info],
                           quality=[float(item[1]) for item in info],
                           failed_intervals=_merge_intervals(failed_intervals),
                           roi=list(roi), exclude=[list(e) for e in (exclude or [])],
                           model="similarity" if motion == "euclidean"
                           else "affine_projected_to_similarity")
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
            or _angle_delta(a[2],b[2])>1 or abs(a[3]-b[3])>.02):
        return None
    center = (a+b)/2
    offsets = np.abs(paths-center)
    support = ((np.linalg.norm(offsets[:,:2],axis=1)<=max(2.5*w/960,.18*scale))
               &(np.abs((paths[:,2]-center[2]+180)%360-180)<=2)
               &(offsets[:,3]<=.04))
    if support.sum()<max(1,len(paths)//2+1):
        return None
    return center.tolist(),int(support.sum())


@runlog.traced("verify")
def inspect_track(files,roi,w,h):
    """Use different time spacings and direct landmarks, never the submitted shifts."""
    from functools import lru_cache
    @lru_cache(maxsize=8)
    def gray(i):
        return np.rint(_proxy_gray(files[i])[0]*255).astype("uint8")
    direct = _roi_match(gray(0),gray(-1),roi)
    result = dict(trusted=False,method="unavailable",cc=None,width=int(w),height=int(h),
                  checkpoints=[dict(frame=0,fraction=0.0,method="identity",status="ok",
                                    params=[0.0,0.0,0.0,1.0])])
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
    # 0/25/50/75/100% 独立地标检查，用于发现中段漂移、转角与尺度误差。
    if len(files) >= 2:
        for fraction in (0.25, 0.5, 0.75):
            idx = int(round(fraction*(len(files)-1)))
            if idx <= 0 or any(c["frame"] == idx for c in result["checkpoints"]):
                continue
            match = _roi_match(gray(0), gray(idx), roi)
            point = dict(frame=idx, fraction=fraction, method="roi_sift")
            if match:
                point.update(status="ok", inliers=match[1],
                             params=list(_params_from_T(match[0], w/PROXY_W, w, h)))
            else:
                point.update(status="failed", reason="no_match")
            result["checkpoints"].append(point)
        if direct:
            result["checkpoints"].append(
                dict(frame=len(files)-1, fraction=1.0, method="roi_sift",
                     status="ok", inliers=direct[1],
                     params=list(_params_from_T(direct[0], w/PROXY_W, w, h))))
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
             (np.abs((values[:,None,2]-values[None,:,2]+180)%360-180)<=2)&
             (delta[:,:,3]<=.04))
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
    w = float(info.get("width") or 1920)
    h = float(info.get("height") or 1080)
    corners = np.array([[0., 0.], [w-1, 0.], [0., h-1.], [w-1, h-1.]])
    radius = 0.5*math.hypot(w, h)
    norm = max(1.0, math.hypot(tdx, tdy))
    endpoint_motion = max(norm, abs(info.get("angle", 0.0))*math.pi/180*radius,
                          abs(info.get("scale", 1.0)-1.0)*radius)
    translation_err = math.hypot(dx - tdx, dy - tdy)
    if endpoint_motion < 5.0:
        err = translation_err/2.0*warn
    else:
        err = translation_err / norm
    points = []
    worst_rel = err
    worst_abs = math.hypot(dx-tdx, dy-tdy)
    for point in info.get("checkpoints", []):
        if point.get("status") != "ok" or not point.get("params"):
            continue
        idx = int(point["frame"])
        idx = max(0, min(len(shifts)-1, idx))
        actual = [float(v) for v in shifts[idx, :4]]
        truth = [float(v) for v in point["params"]]
        A_act, A_truth = _A_of(actual, w, h), _A_of(truth, w, h)
        pa = corners@A_act[:2, :2].T + A_act[:2, 2]
        pt = corners@A_truth[:2, :2].T + A_truth[:2, 2]
        corner_px = np.linalg.norm(pa-pt, axis=1)
        abs_px = float(corner_px.max())
        motion_scale = max(1.0, math.hypot(truth[0], truth[1]),
                           abs(truth[2])*math.pi/180*radius,
                           abs(truth[3]-1.0)*radius)
        if motion_scale < 5.0:
            rel = abs_px/2.0*warn
            small = True
        else:
            rel = abs_px/motion_scale
            small = False
        points.append(dict(frame=idx, fraction=point.get("fraction"),
                           abs_error_px=round(abs_px, 3),
                           relative_error=round(rel, 4), small_span=small,
                           corner_errors=[round(float(v), 3) for v in corner_px]))
        worst_abs = max(worst_abs, abs_px)
        worst_rel = max(worst_rel, rel)
    flag = f"  偏差 {err:.1%}" + ("，建议换 --reg" if err > warn else "")
    print(f"  配准自检：轨迹末帧 ({dx:+.0f},{dy:+.0f}) vs 首末帧互配 ({tdx:+.0f},{tdy:+.0f})"
          f"{flag}", flush=True)
    if points:
        print(f"  分时地标检查：{len(points)} 个检查点，最大偏差 {worst_rel:.1%}，"
              f"最大角点误差 {worst_abs:.2f} px", flush=True)
    info["verification"] = dict(points=points, max_relative_error=round(worst_rel, 4),
                                max_abs_error_px=round(worst_abs, 3),
                                small_span=any(p["small_span"] for p in points),
                                failed=bool(worst_rel > warn))
    return worst_rel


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
    # 缩放是乘性量，单调化与平滑都在对数域进行，避免大比例端偏移。
    y = np.log(np.maximum(np.asarray(scale, np.float64), 1e-9))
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
    return np.exp(y), used


def stabilized_path(shifts, a):
    """算「交付给渲染的那条轨迹」：中值去跳点 → 分轴低通 → 缩放单调化（→ 可选平移匀化）。"""
    sm = smooth_path(shifts, a.smooth, median=getattr(a, "median", 5), sigma_rs=getattr(a, "smooth_rs", 0) or None)
    if not getattr(a, "no_scale_monotone", False):
        sm[:, 3], applied = monotone_path(sm[:, 3])
        if applied:
            print("  缩放单调化：已应用（本段是单向推近/拉远）", flush=True)
    if getattr(a, "pan_ease", False):
        sm, dev = ease_pan(sm, allow_turnback=getattr(a, "pan_ease_allow_turnback", False))
        if dev:
            print(f"  平移匀化：把不匀速的走位拉成等速（最大偏离 {dev:.1f} px，原生尺度）", flush=True)
        else:
            print("  平移匀化：检测到折返或闭环走位，默认保留原轨迹（如确认匀化请加 --pan-ease-allow-turnback）",
                  flush=True)
    return sm


def _has_turnback(sm):
    p = np.asarray(sm, np.float64)[:, :2]
    if len(p) < 8:
        return False
    delta = p[-1] - p[0]
    dist = float(np.linalg.norm(delta))
    if dist < 8.0:
        return float(np.ptp(p, axis=0).max()) > 8.0
    t = ((p - p[0]) @ delta) / (dist * dist)
    if t.min() < -0.05 or t.max() > 1.05:
        return True
    perp = np.abs((p[:, 0]-p[0, 0])*delta[1] - (p[:, 1]-p[0, 1])*delta[0]) / dist
    if perp.max() > max(8.0, 0.25*dist):
        return True
    steps = np.diff(t)
    return bool(steps.min() < -max(0.02, 2.0/max(dist, 1.0)))


def ease_pan(sm, allow_turnback=False):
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
    if not allow_turnback and _has_turnback(sm):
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
    out = normalize_trajectory(shifts)
    if len(out) == 0:
        return out
    if not np.isfinite(out).all():
        raise ValueError("轨迹包含无效值，无法平滑")
    # 缩放在对数域滤波，再指数还原；角度已在 normalize_trajectory 中展开。
    data = np.column_stack([out[:, 0], out[:, 1], out[:, 2],
                            np.log(np.maximum(out[:, 3], 1e-9))])
    if median and median >= 3:
        data = median_filter(data, size=(int(median) | 1, 1), mode="nearest")
    sr = max(1.0, sigma if sigma_rs is None else float(sigma_rs))
    for c in range(4):
        s = max(1.0, sigma) if c < 2 else sr
        data[:, c] = _trend(data[:, c], s)
    out[:, 0], out[:, 1], out[:, 2] = data[:, 0], data[:, 1], data[:, 2]
    out[:, 3] = np.exp(data[:, 3])
    return out


def fit_crop(orig_w, orig_h, Clist, out_w, out_h, margin=8, allow_upscale=False):
    """二分出最大的裁切窗口，使每一帧的采样窗都落在原画面内。"""
    from math import gcd
    g = gcd(int(out_w), int(out_h))
    pw, ph = int(out_w)//g, int(out_h)//g
    lo, hi, best = 0.20, 1.0, None
    for _ in range(24):
        mid = (lo + hi) / 2.0
        k = int(orig_w * mid) // pw
        if (pw % 2 or ph % 2) and k % 2 and k > 1:
            k -= 1
        if k < 1:
            hi = mid
            continue
        cw, ch = pw*k, ph*k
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
    if not allow_upscale and (best[0] < out_w or best[1] < out_h):
        raise SystemExit(f"平滑后可用画幅只有 {best[0]}x{best[1]}，不够 {out_w}x{out_h}；"
                         f"减小 --smooth、降低输出分辨率，或显式加 --allow-upscale")
    return best


def _crop_for_avail(avail_w, avail_h, out_w, out_h):
    """在可用宽高内取与目标完全同比例的最大整数裁切框。"""
    from math import gcd
    g = gcd(int(out_w), int(out_h))
    pw, ph = int(out_w)//g, int(out_h)//g
    k = min(int(avail_w)//pw, int(avail_h)//ph)
    if k < 1:
        raise ValueError("安全补偿后可用画幅不足以容纳目标比例；请降低分辨率或减小 --smooth")
    if (pw % 2 or ph % 2) and k % 2 and k > 1:
        k -= 1
    return pw*k, ph*k


def _zoom_box(crop_w, crop_h, x0, y0, orig_w, orig_h, extra, anchor, out_w, out_h):
    """额外推近后仍保持目标比例、偶尺寸并限制在原画面内。"""
    from math import gcd
    ax_, ay_ = anchor
    g = gcd(int(out_w), int(out_h))
    pw, ph = int(out_w)//g, int(out_h)//g
    k = min(int(crop_w)//pw, int(crop_h)//ph)
    nk = max(1, int(k / extra))
    if (pw % 2 or ph % 2) and nk % 2 and nk > 1:
        nk -= 1
    nw, nh = pw*nk, ph*nk
    if nw < 2 or nh < 2:
        raise ValueError("--zoom-extra 过大，裁切后不足 2x2；请减小推近倍数")
    px, py = x0 + crop_w * ax_, y0 + crop_h * ay_
    nx = int(round(px - nw * ax_))
    ny = int(round(py - nh * ay_))
    nx = max(0, min(nx, orig_w - nw))
    ny = max(0, min(ny, orig_h - nh))
    return nw, nh, nx, ny


def _native_crop_check(a, crop_w, crop_h, out_w, out_h):
    """交付母版拒绝隐式放大；仅出 --no-master 对比片代理时允许缩放。"""
    explicit_upscale = bool(getattr(a, "allow_upscale", False))
    comparison_proxy = bool(getattr(a, "no_master", False))
    allow_upscale = explicit_upscale or comparison_proxy
    if not allow_upscale and (crop_w < out_w or crop_h < out_h):
        raise ValueError(f"默认拒绝隐式放大：裁切后原生画幅 {crop_w}x{crop_h} 小于目标 "
                         f"{out_w}x{out_h}；请降低 --width/--height 降档输出，或显式加 --allow-upscale")
    return dict(crop=[int(crop_w), int(crop_h)],
                output=[int(out_w), int(out_h)],
                allow_upscale=allow_upscale,
                explicit_allow_upscale=explicit_upscale,
                comparison_proxy=comparison_proxy,
                upscaled=bool(crop_w < out_w or crop_h < out_h),
                aspect=round(crop_w / crop_h, 6),
                target_aspect=round(out_w / out_h, 6))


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


def _matches(prev, curr, points, win=25, prediction=None):
    opts = dict(winSize=(win, win), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 24, 0.005))
    if prediction is not None and len(prediction) == len(points):
        guess = np.asarray(prediction, np.float32).reshape(-1, 1, 2)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(
            prev, curr, points, guess.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
    else:
        q, ok, _ = cv2.calcOpticalFlowPyrLK(prev, curr, points, None, **opts)
    q = q.reshape(-1, 2)
    r, back, _ = cv2.calcOpticalFlowPyrLK(curr, prev, q, None, **opts)
    r = r.reshape(-1, 2)
    valid = (ok.ravel() & back.ravel()).astype(bool)
    valid &= np.linalg.norm(points-r, axis=1) < 0.65
    valid &= ((q > 5) & (q < np.array(curr.shape[::-1])-6)).all(axis=1)
    return points[valid], q[valid]


def _grid(roi, w, h, nx, ny):
    x0, y0, x1, y1 = roi
    x = (x0 + (np.arange(nx)+0.5)*(x1-x0)/nx)*(w-1)
    y = (y0 + (np.arange(ny)+0.5)*(y1-y0)/ny)*(h-1)
    return np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2).astype(np.float32)


@dataclass
class ExposureObservation:
    """相邻帧曝光观测，显式保留可用性、点数、饱和比例与离散度。"""
    step: np.ndarray
    valid: bool
    points: int
    saturation: float
    dispersion: float
    matched: int = 0
    reason: str = ""
    sides: tuple[float, float] | None = None

    @property
    def value(self):
        return self.step


def _source_size(path):
    try:
        if isinstance(path, tl_media.Frame):
            if path.kind == "linear":
                z = np.load(path.path, mmap_mode="r", allow_pickle=False)
                return int(z.shape[1]), int(z.shape[0])
            path = path.path
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def _proxy_prediction(shifts, index, pw, height, source_width, prev_index=None):
    """用已有配准结果给光流一个初始位置，避免移动镜头大位移时重新找点失败。"""
    if shifts is None or len(shifts) <= index or not source_width:
        return None
    if prev_index is None:
        prev_index = index - 1
    if prev_index < 0 or len(shifts) <= prev_index:
        return None
    scale = pw / float(source_width)
    cx, cy = (pw - 1) / 2.0, (height - 1) / 2.0
    a, b = np.asarray(shifts[prev_index][:4], float), np.asarray(shifts[index][:4], float)
    da, db = (b[0] - a[0]) * scale, (b[1] - a[1]) * scale
    dth = math.radians(b[2] - a[2])
    ds = b[3] / a[3] if a[3] else 1.0
    return (da, db, dth, ds, cx, cy)


def _apply_prediction(points, prediction):
    if prediction is None or len(points) == 0:
        return None
    dx, dy, th, sc, cx, cy = prediction
    p = np.asarray(points, np.float64)
    u = p[:, 0] - cx
    v = p[:, 1] - cy
    R = np.array([[math.cos(th), -math.sin(th)],
                  [math.sin(th), math.cos(th)]], np.float64) * sc
    out = np.column_stack([u, v]) @ R.T
    out[:, 0] += cx + dx
    out[:, 1] += cy + dy
    return out.astype(np.float32)


def _exposure_step(prev, curr, points, sides=None, prediction=None):
    # 在同一地物上测相邻帧的光度比。局部光流只用于取样，不变形画面。
    guess = _apply_prediction(points, prediction)
    p, q = _matches(prev[0], curr[0], points, 19, prediction=guess)
    matched = len(p)
    if matched < 16:
        if sides is not None:
            sides.append((np.nan, np.nan))
        return ExposureObservation(np.zeros(3), False, 0, 1.0, 0.0, matched, "matches", None)
    def sample(img, xy):
        return cv2.remap(img, xy[:, None, :], None, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)[:, 0]
    a, b = sample(prev[1], p), sample(curr[1], q)
    weights = np.array([0.0722, 0.7152, 0.2126])
    ya, yb = a @ weights, b @ weights
    peak = np.maximum(a, b).max(axis=1)
    saturation = float(np.mean(peak >= 0.94)) if matched else 1.0
    valid = (np.minimum(ya, yb) > 0.009) & (peak < 0.94)
    count = int(valid.sum())
    if count < 16:
        if sides is not None:
            sides.append((np.nan, np.nan))
        reason = "dark" if np.any(np.minimum(ya, yb) <= 0.009) else "saturated"
        return ExposureObservation(np.zeros(3), False, count, saturation, 0.0,
                                   matched, reason, None)
    dy = np.log2(yb[valid] / ya[valid])
    side_pair = None
    if sides is not None:
        left = p[valid, 0] < points[:, 0].mean()
        if min(left.sum(), (~left).sum()) >= 12:
            side_pair = (float(np.median(dy[left])), float(np.median(dy[~left])))
        sides.append(side_pair if side_pair is not None else (np.nan, np.nan))
    median = np.median(dy)
    dispersion = float(1.4826 * np.median(np.abs(dy - median)))
    agree = np.abs(dy-median) < max(0.015, 2.5*np.median(np.abs(dy-median)))
    dc = np.log2((b[valid][agree]+0.001)/(a[valid][agree]+0.001))
    db, dg, dr = np.median(dc, axis=0)
    return ExposureObservation(np.array([np.median(dy[agree]), dr-dg, db-dg]),
                               True, count, saturation, dispersion, matched, "", side_pair)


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


def _weighted_trend(x, weights, sigma):
    """带有效权重的局部线性回归；无效点不参与拟合，也不被跨缺口预测。"""
    from scipy.ndimage import gaussian_filter1d
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 0:
        w = np.full(len(x), float(w))
    w = np.clip(w, 0.0, None)
    if sigma <= 0 or len(x) < 3:
        return x.copy()
    t = np.linspace(-1, 1, len(x))
    def blur(v):
        return gaussian_filter1d(v, sigma, axis=0, mode="constant")
    sw = blur(w)
    safe = np.maximum(sw, 1e-12)
    m = blur(w*t)/safe
    var = np.maximum(blur(w*t*t)/safe-m*m, 1e-12)
    z = x.reshape(len(x), -1)
    # 无效点的数值（可能是 NaN）不能乘以 0 后泄漏到卷积里。
    clean = np.where(w[:, None] > 0, z, 0.0)
    wz = clean*w[:, None]
    avg = blur(wz)/safe[:, None]
    cov = blur(t[:, None]*wz)/safe[:, None]-m[:, None]*avg
    fit = (avg + cov*((t-m)/var)[:, None]).reshape(x.shape)
    fit[sw <= 1e-9] = np.nan
    return fit


def _segment_trend(x, weights, sigma, bridges=None):
    """只在连续有效段内做加权局部线性回归，长缺口两侧互不预测。"""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    fit = np.full_like(x, np.nan, dtype=np.float64)
    active = np.flatnonzero(w > 0)
    if not len(active):
        return fit
    start = prev = int(active[0])
    def flush(left, right):
        if right - left < 3:
            fit[left:right+1] = x[left:right+1]
            return
        fit[left:right+1] = _weighted_trend(x[left:right+1], w[left:right+1], sigma)
    for idx in active[1:]:
        idx = int(idx)
        # 非相邻帧或中间存在未观测步，都说明连续段已结束。
        if (idx != prev + 1 or not np.isfinite(x[idx]).all()
                or (bridges is not None and not bridges[idx])):
            flush(start, prev)
            start = idx
        prev = idx
    flush(start, prev)
    return fit


def measure_flicker(files, shifts, roi, sigma=10.0, limit=0.5, pw=720, strength=1.0,
                    sides=None, details=None, max_gap=2):
    """积分邻帧曝光增量，去掉慢趋势，只校正全局一致的短期明暗及色偏。

    缺测以观测对象记录；积分按连续有效段进行，短缺口经相邻锚点验证后补齐，
    长缺口不跨越预测，校正保持为零。details 可选传入字典以取回观测与拟议曲线。
    """
    n = len(files)
    prev = _photo_proxy(files[0], pw)
    points = _grid(roi, pw, len(prev[0]), 36, 20)
    size = _source_size(files[0])
    source_w = size[0] if size else None
    steps = [np.zeros(3)]
    observations = [None]
    for i, p in enumerate(files[1:], start=1):
        curr = _photo_proxy(p, pw)
        prediction = _proxy_prediction(shifts, i, pw, len(prev[0]), source_w)
        obs = _exposure_step(prev, curr, points, sides, prediction=prediction)
        observations.append(obs)
        steps.append(obs.step.copy() if obs.valid else np.full(3, np.nan))
        prev = curr
    step_arr = np.asarray(steps, dtype=np.float64)
    obs_valid = np.zeros(n, dtype=bool)
    obs_valid[0] = True
    for i in range(1, n):
        obs_valid[i] = observations[i].valid
    filled = obs_valid.copy()
    bridged = np.zeros(n, dtype=bool)
    i = 1
    while i < n:
        if filled[i]:
            i += 1
            continue
        j = i
        while j < n and not filled[j]:
            j += 1
        gap = j - i
        # 短缺口须由左右相邻有效锚点共同验证；长缺口保留为分段边界。
        if gap <= max_gap and i > 1 and j < n and obs_valid[i-1] and obs_valid[j]:
            left, right = step_arr[i-1], step_arr[j]
            if (np.isfinite(left).all() and np.isfinite(right).all()
                    and np.max(np.abs(left-right)) <= 0.25):
                for k in range(i, j):
                    u = (k-(i-1)) / (j-(i-1))
                    step_arr[k] = (1-u)*left + u*right
                    filled[k] = True
                    bridged[k] = True
        i = j
    # 帧权重来自与它相连的观测步；长缺口内的孤立帧保持 0，不参与拟合。
    edge = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        if filled[t] and np.isfinite(step_arr[t]).all():
            edge[t] = 1.0 if obs_valid[t] else 0.5
    weight = np.zeros(n, dtype=np.float64)
    weight[0] = 1.0 if n == 1 or edge[1] > 0 else 0.0
    for t in range(1, n):
        if edge[t] > 0:
            weight[t] = edge[t]
        elif t + 1 < n and edge[t+1] > 0:
            # 长缺口后的首帧本身是有效观测，只是与前一帧之间无法配对。
            weight[t] = edge[t+1]
    y = np.zeros((n, 3), dtype=np.float64)
    active = weight > 0
    for t in range(1, n):
        if active[t] and active[t-1] and filled[t] and np.isfinite(step_arr[t]).all():
            y[t] = y[t-1] + step_arr[t]
        elif active[t]:
            # 新连续段从零基准开始积分，避免跨长缺口把两段拼成一条折线。
            y[t] = 0.0
        else:
            y[t] = y[t-1]
    fitted = _segment_trend(y, weight, sigma, bridges=filled)
    ev = np.zeros(n, dtype=np.float64)
    usable = weight > 0
    ev[usable] = np.clip(fitted[usable, 0] - y[usable, 0], -limit, limit)
    ev[~np.isfinite(ev)] = 0.0
    color_fit = _segment_trend(y[:, 1:], weight, min(8, sigma), bridges=filled)
    rb = np.zeros((n, 2), dtype=np.float64)
    good_color = usable & np.isfinite(color_fit).all(axis=1)
    rb[good_color] = np.clip(0.7*(color_fit[good_color] - y[good_color, 1:]), -0.02, 0.02)
    # 色偏补偿对中性灰保持亮度，防止白平衡修正再次引入闪烁。
    rgb = np.column_stack([rb[:, 0], np.zeros_like(ev), rb[:, 1]])
    offset = np.log2(np.exp2(rgb) @ np.array([0.2126, 0.7152, 0.0722]))
    corr = rgb + (ev-offset)[:, None]
    if details is not None:
        details.update(observations=observations[1:], valid=obs_valid[1:],
                       bridged=bridged[1:], filled=filled[1:], frame_weight=weight,
                       relative=y, proposed_ev=ev.copy(), proposed_color=rb.copy(),
                       sides=sides)
    return (corr*strength).astype(np.float32), y[:, 0], ev*strength


def _exif_ev(path):
    """读取单帧 EXIF 的曝光时间、光圈、ISO，返回 (真实曝光量 EV, 明细)。"""
    try:
        if isinstance(path, tl_media.Frame):
            path = path.path
        from PIL import Image
        with Image.open(path) as im:
            tags = im.getexif()
            ex = tags.get_ifd(34665)
            def read(key):
                value = ex.get(key, tags.get(key))
                return float(value) if value not in (None, 0) else None
            shutter, fnumber, iso = read(33434), read(33437), read(34855)
    except Exception:
        return None, {}
    if not (shutter and fnumber and iso):
        return None, dict(shutter=shutter, f_number=fnumber, iso=iso)
    ev = math.log2(fnumber*fnumber/shutter) - math.log2(iso/100.0)
    return ev, dict(shutter=shutter, f_number=fnumber, iso=iso)


def exif_exposure_steps(files, observations=None):
    """列出快门/光圈/ISO 变化候选，并与分区亮度交叉验证。

    只有 EXIF 变化与左右分区亮度同向且量级一致时才标为 confirmed；
    未验证或冲突的候选只报告，不据此改写整段校正。
    """
    values = [_exif_ev(f)[0] for f in files]
    details = [_exif_ev(f)[1] for f in files]
    candidates = []
    for i in range(1, len(files)):
        if values[i] is None or values[i-1] is None:
            continue
        delta = values[i-1] - values[i]  # 正数表示当前帧更亮
        changes = {}
        for key in ("shutter", "f_number", "iso"):
            a, b = details[i-1].get(key), details[i].get(key)
            if a and b and abs(math.log2(b/a)) > 1e-6:
                changes[key] = [a, b]
        if abs(delta) < 0.05 and not changes:
            continue
        obs = None
        if observations is not None:
            # 同时兼容按帧索引（首项为 None）与仅含 1..n-1 步观测的列表。
            if len(observations) == len(files) and observations[0] is None:
                obs = observations[i]
            elif i - 1 < len(observations):
                obs = observations[i-1]
        evidence = dict(exif_delta_ev=round(float(delta), 4), changes=changes,
                        measured_ev=None, sides=None, status="exif_only")
        if obs is not None and isinstance(obs, ExposureObservation) and obs.valid:
            measured = float(obs.step[0])
            evidence["measured_ev"] = round(measured, 4)
            if obs.sides is not None:
                evidence["sides"] = [round(float(v), 4) for v in obs.sides]
                left, right = obs.sides
                tol = max(0.12, 0.35*abs(delta))
                uniform = (np.isfinite([left, right]).all()
                           and left*right > 0
                           and abs(left-right) <= max(0.08, 0.5*abs(delta)))
                match = (abs(measured-delta) <= tol
                         and abs(left-delta) <= tol and abs(right-delta) <= tol)
                if uniform and match:
                    evidence["status"] = "confirmed"
                else:
                    evidence["status"] = "conflict"
        candidates.append(dict(frame=i, **evidence))
    return candidates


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
def measure_grid(files, roi, monitor=None, exclude=None, diagnostics=None):
    """每帧重新均匀取点，避免长链集中在少数楼顶。每帧只用一张全局变换。"""
    prev = None
    steps, quality = [], []
    coverage = []
    for i, path in enumerate(files):
        img = imread_any(path)
        if monitor is not None:
            monitor.observe(i, img)
        if prev is None:
            h, w = img.shape[:2]
            k = w/PROXY_W
            ph = round(h/k)
            pts = _grid(roi, PROXY_W, ph, 52, 26)
            if exclude:
                keep = np.ones(len(pts), bool)
                for ex0, ey0, ex1, ey1 in np.asarray(exclude, np.float64):
                    keep &= ~((pts[:, 0] >= ex0*(PROXY_W-1)) & (pts[:, 0] <= ex1*(PROXY_W-1)) &
                              (pts[:, 1] >= ey0*(ph-1)) & (pts[:, 1] <= ey1*(ph-1)))
                pts = pts[keep]
                if len(pts) < 24:
                    raise GridTrackingError("排除区后 ROI 内网格点不足，请调整 --roi/--exclude")
        if img.shape[:2] != (h, w):
            raise SystemExit(f"第 {i+1} 帧尺寸与首帧不一致")
        g = cv2.cvtColor(cv2.resize(img, (PROXY_W, ph), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        if prev is None:
            steps.append((0, 0, 0, 1))
            quality.append((len(pts), 1.0))
            coverage.append(_spatial_bins(pts, roi, PROXY_W, ph))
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
            coverage.append(_spatial_bins(p, roi, PROXY_W, ph))
        prev = g
        if (i+1) % 50 == 0:
            print(f"  网格光流 {i+1}/{len(files)}", flush=True)
    shifts = _integrate(steps, k, w, h)
    if diagnostics is not None:
        diagnostics.update(methods=["grid"]*len(files), coverage=coverage,
                           failed_intervals=[], roi=list(roi),
                           exclude=[list(e) for e in (exclude or [])], model="similarity")
    return np.column_stack([shifts, quality]), w, h


def _integrate(steps, k, w, h):
    T = np.eye(3)
    out = []
    for step in steps:
        T = _A_of(step, PROXY_W, round(h/k)) @ T
        out.append(_params_from_T(T, k, w, h))
    return normalize_trajectory(np.array(out))


@runlog.traced("choose")
def choose_registration(files, roi, a):
    """Cross-check sampled steps against independent ROI corner RANSAC."""
    scores = {"grid": [], "ecc": []}
    # 覆盖整段的多个时段，并额外补测最差/失败区间附近，避免只看 7 对相邻帧。
    count = min(15, max(1, len(files)-1))
    indices = list(np.unique(np.rint(np.linspace(0, len(files)-2, count)).astype(int)))
    extra_budget = 4
    per_pair = []
    exclude = getattr(a, "exclude", None)
    mode = (cv2.MOTION_EUCLIDEAN if getattr(a,"ecc_motion","euclidean")=="euclidean"
            else cv2.MOTION_AFFINE)
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,60,1e-6)
    valid = 0
    evaluated = set()
    while indices:
        i = int(indices.pop(0))
        if i in evaluated or i < 0 or i >= len(files)-1:
            continue
        evaluated.add(i)
        u, v = _gray(files[i]), _gray(files[i+1])
        check = _pair(u, v, roi, exclude=exclude or None)
        pair_info = dict(frame=int(i), status="failed")
        if check is None or check[1] < .12 or check[2] > 1.5:
            per_pair.append(pair_info)
            for near in (i-1, i+1):
                if (0 <= near < len(files)-1 and near not in evaluated
                        and near not in indices and extra_budget > 0):
                    indices.append(near)
                    extra_budget -= 1
            continue
        valid += 1
        h, w = u.shape
        mask = _roi_mask((h, w), roi, exclude)
        points = np.array([[.5,.5],[.25,.25],[.25,.75],[.75,.25],[.75,.75]])*[w-1,h-1]
        def flow(T):
            return points@T[:2,:2].T+T[:2,2]-points
        truth = flow(check[0])
        norm = max(1.,float(np.sqrt(np.mean(np.sum(truth**2,axis=1)))))
        # 独立相位相关检查参考角点是否被光流假设带偏；高置信冲突时不让它参与投票。
        phase_info = None
        if min(h, w) >= 32:
            x0, y0, x1, y1 = np.rint(np.asarray(roi)*[w, h, w, h]).astype(int)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if min(x1-x0, y1-y0) >= 16:
                try:
                    (pdx, pdy), resp = cv2.phaseCorrelate(
                        u[y0:y1, x0:x1].astype(np.float32),
                        v[y0:y1, x0:x1].astype(np.float32))
                    center_flow = flow(check[0])[0]
                    diff = math.hypot(pdx-center_flow[0], pdy-center_flow[1])
                    phase_info = dict(dx=float(pdx), dy=float(pdy),
                                      response=float(resp), diff=float(diff))
                except cv2.error:
                    phase_info = None
        if phase_info and phase_info["response"] >= .2 and phase_info["diff"] > max(3., .25*norm):
            pair_info.update(status="reference_conflict", phase=phase_info,
                             inlier_ratio=float(check[1]))
            per_pair.append(pair_info)
            for near in (i-1, i+1):
                if (0 <= near < len(files)-1 and near not in evaluated
                        and near not in indices and extra_budget > 0):
                    indices.append(near)
                    extra_budget -= 1
            continue
        pair_err = {"grid": None, "ecc": None}
        def score(name,T):
            diff = flow(T)-truth
            err = float(np.sqrt(np.mean(np.sum(diff**2,axis=1))))/norm
            if np.isfinite(err):
                scores[name].append(err)
                pair_err[name] = err
        p, q = _matches(u, v, _grid(roi, w, h, 52, 26), 17)
        if exclude:
            keep = np.ones(len(p), bool)
            for ex0, ey0, ex1, ey1 in np.asarray(exclude, np.float64):
                keep &= ~((p[:, 0] >= ex0*(w-1)) & (p[:, 0] <= ex1*(w-1)) &
                          (p[:, 1] >= ey0*(h-1)) & (p[:, 1] <= ey1*(h-1)))
            p, q = p[keep], q[keep]
        step = _similarity_step(p, q, w, h)
        if step is not None:
            score("grid", _A_of(step, w, h))
        try:
            cc, M = cv2.findTransformECC(u, v, np.eye(2,3,dtype="f"), mode, crit, mask, 3)
        except cv2.error:
            cc, M = 0.0, None
        if M is not None and cc>=.55 and np.isfinite(M).all() and np.linalg.det(M[:,:2])>0:
            score("ecc",_A_of(_params_from_T(np.vstack([M,[0,0,1]]),1,w,h),w,h))
        pair_info.update(status="ok", grid=pair_err["grid"], ecc=pair_err["ecc"],
                         inlier_ratio=float(check[1]), phase=phase_info)
        per_pair.append(pair_info)
        best = max((e for e in pair_err.values() if e is not None), default=None)
        if best is not None and best > .25 and extra_budget > 0:
            for near in (i-1, i+1):
                if (0 <= near < len(files)-1 and near not in evaluated
                        and near not in indices and extra_budget > 0):
                    indices.append(near)
                    extra_budget -= 1
    needed = max(math.ceil(.5*len(evaluated)),math.ceil(.7*valid))
    report = dict(sample_pairs=len(evaluated), references=valid, required=needed,
                  pairs=per_pair)
    eligible = {}
    for name,values in scores.items():
        err = float(np.median(values)) if values else None
        report[name] = dict(relative_error=err, pairs=len(values))
        if len(values)>=needed and err<=.25:
            eligible[name] = err
    selected = min(eligible,key=eligible.get) if eligible else None
    report["reason"] = "有效帧对充足且抽样相对偏差最小" if selected else "两路均缺少可靠依据"
    return selected,report


def _verify_enabled(a):
    """默认开启画质复测；--no-compare 默认跳过，但显式 --verify 仍测母版。"""
    requested = getattr(a, "verify", None)
    if requested is not None:
        return bool(requested)
    return not bool(getattr(a, "no_compare", False))


@runlog.traced("motion")
def inspect_plan(files, a):
    """仅抽样，不渲染。显式模式始终优先于识别结果。"""
    try:
        info = inspect_motion(files, a.roi, exclude=getattr(a, "exclude", None))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if isinstance(files[0], scene_grade.GroundFrame) and info.get("kind") == "跟踪依据不足":
        raise ValueError(scene_grade.GROUND_ERROR)
    mode = info["mode"] if a.mode == "auto" else a.mode
    if not info.get("roi"):
        info["roi"] = a.roi or [0.05, 0.40, 0.95, 0.78]
    info["selected_mode"] = mode
    # 运动意图、跟踪范围、锁帧、复测分开记录，手动模式不暗中改写无关默认值。
    info["motion_intent"] = dict(detected=info.get("mode"), selected=mode,
                                 manual=a.mode != "auto")
    info["tracking_scope"] = dict(include=list(info["roi"]),
                                  exclude=[list(e) for e in (getattr(a, "exclude", None) or [])],
                                  source="manual" if a.roi else "auto",
                                  point_coverage=info.get("point_coverage"),
                                  failed_frames=info.get("failed_frames", []))
    requested = bool(getattr(a, "lock_mountain", False) or getattr(a, "band", None))
    info["lock"] = dict(enabled=requested, requested=requested,
                        reason="explicit_mask_confirmation" if requested else "default_off")
    info["verify"] = dict(requested=getattr(a, "verify", None),
                          enabled=_verify_enabled(a))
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
        a.tracking_files = [
            scene_grade.GroundFrame(f, imread_any, getattr(a, "roi", None))
            for f in files]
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
    if a.automatic or a.mode == "static" or (a.mode == "moving" and a.auto_reg):
        info = inspect_plan(a.tracking_files, a)
    else:
        info = dict(selected_mode=a.mode, kind="手动指定", frames=len(files),
                    roi=a.roi or [0.05, 0.40, 0.95, 0.78])
        if a.mode=="moving":
            info["reg"] = a.reg
        info["motion_intent"] = dict(detected=None, selected=a.mode, manual=True)
        info["tracking_scope"] = dict(include=list(info["roi"]),
                                      exclude=[list(e) for e in (getattr(a, "exclude", None) or [])],
                                      source="manual" if a.roi else "auto",
                                      point_coverage=None, failed_frames=[])
        info["lock"] = dict(enabled=False, requested=False, reason="default_off")
        info["verify"] = dict(requested=getattr(a, "verify", None),
                              enabled=_verify_enabled(a))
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
    if getattr(a, "city_monitor", None) is not None:
        a.city_monitor.moving = a.mode == "moving"
    a.roi = info["roi"]
    for track in getattr(a, "tracking_files", ()) or ():
        if isinstance(track, scene_grade.GroundFrame):
            track.set_roi(a.roi)
    a.reg = info.get("reg", a.reg)
    a.smooth = info.get("smooth", a.smooth if a.smooth is not None else 15.0)
    if a.automatic and a.mode == "moving" and info.get("rotation_span_deg", 0) > 6:
        a.no_scale_monotone = True
    # 锁帧默认关闭；只有用户显式 --lock/--lock-mountain 或 --band 确认蒙版后才启用。
    requested_lock = bool(getattr(a, "lock_mountain", False) or getattr(a, "band", None))
    explicit_unlock = bool(getattr(a, "no_lock", False))
    lock_enabled = requested_lock and not explicit_unlock
    if a.mode == "moving":
        lock_enabled, lock_reason = False, "moving_mode_no_static_skyline"
    elif scene.get("selected") == "stars":
        lock_enabled, lock_reason = False, "stars_ground_mode_blocks_lock"
    elif lock_enabled:
        lock_reason = "explicit_mask_confirmation"
    else:
        lock_reason = "default_off" if not explicit_unlock else "user_no_lock"
    a.no_lock = not lock_enabled
    info["lock"] = dict(enabled=lock_enabled, requested=requested_lock,
                        reason=lock_reason, window=int(getattr(a, "win", LOCK_WIN)))
    info["verify"] = dict(requested=getattr(a, "verify", None),
                          enabled=_verify_enabled(a))
    info["tracking_scope"]["roi"] = list(a.roi)
    info["tracking_scope"]["exclude"] = [list(e) for e in (getattr(a, "exclude", None) or [])]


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
    manual_strength = 1.0 if a.defl_strength is None else a.defl_strength
    # 始终记录左右分区观测，供自动强度与 EXIF 交叉验证共用。
    sides = []
    details = {}
    proposed_corr, ys, proposed_ev = measure_flicker(
        files, shifts, a.roi, a.defl_sigma, a.defl_limit,
        strength=1.0, sides=sides, details=details)
    if auto:
        strength, note = flicker_strength(sides)
        a.plan["deflicker"] = note
    else:
        strength = manual_strength
        a.plan["deflicker"] = "手动指定"
    corr = proposed_corr.copy()
    ev = proposed_ev.copy()
    corr *= strength
    ev *= strength
    guard = np.ones(len(files), dtype=np.float64)
    if hasattr(a,"light_guard"):
        guard = np.asarray(a.light_guard, dtype=np.float64)
        corr *= guard[:,None]
        ev *= guard
    a.defl_strength = strength
    a.plan["strength"] = strength
    exif_steps = exif_exposure_steps(files, details.get("observations"))
    observations = details.get("observations") or []
    valid_mask = np.asarray(details.get("valid", []), dtype=bool)
    report = dict(
        source="global", strength=float(strength),
        proposed=dict(max_abs_ev=float(np.abs(proposed_ev).max()),
                      step_sigma=float(np.nanstd(np.diff(ys), ddof=0))
                      if len(ys) > 1 else 0.0),
        applied=dict(max_abs_ev=float(np.abs(ev).max()),
                     step_sigma=float(np.nanstd(np.diff(ys+ev), ddof=0))
                     if len(ys) > 1 else 0.0),
        light_guard=bool(np.any(guard != 1.0)),
        observations=dict(total=len(observations),
                          valid=int(valid_mask.sum()) if len(valid_mask) else 0,
                          missing=int((~valid_mask).sum()) if len(valid_mask) else 0,
                          bridged=int(np.asarray(details.get("bridged", [])).sum())
                          if len(details.get("bridged", [])) else 0,
                          min_points=min((o.points for o in observations
                                          if isinstance(o, ExposureObservation)), default=0),
                          max_saturation=max((o.saturation for o in observations
                                              if isinstance(o, ExposureObservation)), default=0.0),
                          max_dispersion=max((o.dispersion for o in observations
                                              if isinstance(o, ExposureObservation)), default=0.0)),
        exif_steps=exif_steps,
        note="proposed 为应用强度与亮灯保护前的拟议测量；applied 为本次实际应用；"
             "最终画面指标仍应以解码母版复测为准。")
    report["light_guard_min"] = float(np.min(guard)) if len(guard) else 1.0
    a.plan["exposure"] = report
    a.exposure_proposed_ev = np.asarray(proposed_ev, dtype=np.float64)
    a.exposure_guard = guard
    print(f"去闪 {a.plan['deflicker']}，强度 {strength:.2f}，相对曝光逐帧变化 σ "
          f"{np.diff(ys).std():.4f} → {np.diff(ys+ev).std():.4f} EV，"
          f"拟议最大 {np.abs(proposed_ev).max():.3f} / 实际最大 {np.abs(ev).max():.3f} EV", flush=True)
    if exif_steps:
        print("EXIF 曝光阶梯候选: " + ", ".join(
            f"第{e['frame']}帧 {e['status']} ({e['exif_delta_ev']:+.2f} EV)"
            for e in exif_steps[:8]), flush=True)
    runlog.event("deflicker",strength=strength)
    return (corr, ys, ev) if strength > 0 else None


def flicker_strength(sides):
    """只响应跨区域同步的高频亮度变化，避免单边车灯或构图变化引起全局校正。"""
    if len(sides) < 6:
        return 0.0, "有效帧不足"
    z = np.asarray(sides, dtype=np.float64)
    valid = np.isfinite(z).all(axis=1)
    if valid.mean() < 0.65:
        return 0.0, "跨区域测光不足"
    fitted = _segment_trend(z, valid.astype(float), 4)
    high = (z - fitted)[valid]
    if not np.isfinite(high).all() or len(high) < 6:
        return 0.0, "有效帧不足"
    x, y = high.T
    power = np.mean(x*y)
    overlap = 2*power / max(1.e-10, np.mean(x*x+y*y))
    rms = math.sqrt(max(0, power))
    note = (f"左右区域同步波动 {rms:.4f} EV，一致性 {overlap:.2f}，"
            f"有效帧对 {int(valid.sum())}/{len(valid)}")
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
            crop = fit_crop(w, h, correction, out_w, out_h, margin=32,
                            allow_upscale=(bool(getattr(a, "allow_upscale", False))
                                           or bool(getattr(a, "no_master", False))))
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
    failed = bool(a.plan["endpoint"].get("verification", {}).get("failed"))
    runlog.event("trajectory",reg=reg,width=w,height=h,dx=shifts[-1,0],dy=shifts[-1,1],
                 relative_error=err,cc=info["cc"])
    if err is None or err>.25 or failed:
        runlog.event("warning",reason="no_convergence" if err is None else "drift")
    if err is not None and (err>.25 or failed) and a.cmd=="run":
        folder = a.out.resolve()
        a.plan["delivery"] = "配准偏差超限"
        save_shifts(folder,shifts)
        if not getattr(a,"failure_dir",None):
            (folder/"analysis.json").write_text(json.dumps(a.plan,ensure_ascii=False,indent=2),encoding="utf8")
        runlog.event("blocked",reason="drift")
        raise ValueError("可信地景对表偏差超过 25% 或分时地标/小跨度绝对误差超限，已停止编码，请核对 ROI 与配准方式")
    return reg, shifts, w, h


def _register(files, a):
    diag = {}
    exclude = getattr(a, "exclude", None)
    if a.reg == "grid":
        try:
            shifts, w, h = measure_grid(files, a.roi, monitor=a.city_monitor,
                                        exclude=exclude, diagnostics=diag)
            a.plan["tracking_diagnostics"] = diag
            a.plan["registration_model"] = "similarity"
            return "grid", shifts, w, h
        except GridTrackingError as exc:
            if not a.auto_reg:
                raise
            if a.plan["scene"]["selected"]=="stars":
                raise ValueError(scene_grade.GROUND_ERROR) from exc
            runlog.event("warning",reason="grid_fallback",reg="lk")
            print(f"{exc}，自动回退到链式配准", flush=True)
            shifts, w, h = measure_chain(files, a.roi, a.redetect, monitor=a.city_monitor,
                                         exclude=exclude, diagnostics=diag)
            a.plan["tracking_diagnostics"] = diag
            a.plan["registration_model"] = "similarity"
            return "lk", shifts, w, h
    reg = a.reg
    if reg == "ecc":
        print("  配准方式：逐对 ECC（锁定 ROI 内）+ 长基线锚定", flush=True)
        shifts, orig_w, orig_h = measure_ecc(files, a.roi,
                                             motion=getattr(a, "ecc_motion", "euclidean"),
                                             redetect=a.redetect, monitor=a.city_monitor,
                                             exclude=exclude, diagnostics=diag)
        requested = getattr(a, "ecc_motion", "euclidean")
        a.plan["registration_model"] = ("similarity" if requested == "euclidean"
                                        else "affine_projected_to_similarity")
        if requested == "affine":
            a.plan["model_warning"] = "当前渲染链仅支持相似变换，ECC 仿射结果已明确标记为投影到相似模型"
    else:
        shifts, orig_w, orig_h = measure_chain(files, a.roi, a.redetect, monitor=a.city_monitor,
                                               exclude=exclude, diagnostics=diag)
        a.plan["registration_model"] = "similarity"
    a.plan["tracking_diagnostics"] = diag
    return reg, shifts, orig_w, orig_h


def _pair_step_960(a, b, roi, exclude=None):
    """Return 960-proxy centre step and quality for a neighbor pair."""
    try:
        pair = _pair(a, b, roi, exclude=exclude or None)
    except TypeError:
        pair = _pair(a, b, roi)
    if pair is None:
        return None
    A, ratio, err = pair
    h, w = a.shape
    cx, cy = (w-1)/2.0, (h-1)/2.0
    dx = A[0,0]*cx + A[0,1]*cy + A[0,2] - cx
    dy = A[1,0]*cx + A[1,1]*cy + A[1,2] - cy
    return dict(dx=float(dx), dy=float(dy), ratio=float(ratio), error=float(err))


def _verify_static_outlier(files, idx, roi, exclude, width, original):
    """用邻帧双向匹配与独立背景块确认真实一步震动或单帧误配。"""
    n = len(files)
    if idx <= 0 or idx >= n-1:
        return "uncertain", "endpoint_insufficient", {}
    try:
        grays = [_gray(files[idx-1]), _gray(files[idx]), _gray(files[idx+1])]
    except Exception:
        return "uncertain", "decode_failed", {}
    roi = list(roi) if roi is not None else [0.05, 0.40, 0.95, 0.78]
    x0, y0, x1, y1 = roi
    mid = (x0 + x1) / 2.0
    blocks = []
    if mid - x0 >= 0.12:
        blocks.append([x0, y0, mid, y1])
    if x1 - mid >= 0.12:
        blocks.append([mid, y0, x1, y1])
    expected = [
        ("prev", grays[0], grays[1], (original[idx, :2]-original[idx-1, :2])*(960.0/width)),
        ("next", grays[1], grays[2], (original[idx+1, :2]-original[idx, :2])*(960.0/width)),
    ]
    detail = {}
    agreement = []
    supported_blocks = 0
    decisive_mismatch = False
    for label, a, b, expect in expected:
        full = _pair_step_960(a, b, roi, exclude)
        if full is None:
            detail[label] = dict(status="failed")
            agreement.append(False)
            continue
        tol = max(1.5, 0.35*float(np.linalg.norm(expect)))
        ok = (math.hypot(full["dx"]-expect[0], full["dy"]-expect[1]) <= tol
              and full["ratio"] >= 0.18)
        block_ok = 0
        for box in blocks:
            block = _pair_step_960(a, b, box, exclude)
            if (block is not None and block["ratio"] >= 0.18
                    and math.hypot(block["dx"]-expect[0], block["dy"]-expect[1]) <= tol):
                block_ok += 1
        detail[label] = dict(status="ok", dx=round(full["dx"], 3), dy=round(full["dy"], 3),
                             expected=[round(float(expect[0]), 3), round(float(expect[1]), 3)],
                             ratio=round(full["ratio"], 3), agree=bool(ok),
                             blocks_ok=block_ok, blocks=len(blocks))
        agreement.append(bool(ok))
        supported_blocks += block_ok
        if full["ratio"] >= 0.25 and not ok:
            decisive_mismatch = True
    if all(agreement) and supported_blocks >= min(2, 2*len(blocks)):
        return "accept", "real_motion_confirmed", detail
    if len(agreement) == 2 and decisive_mismatch and not any(agreement):
        return "replace", "mismatch_rejected", detail
    if len(agreement) == 2 and decisive_mismatch:
        return "replace", "mismatch_rejected", detail
    return "uncertain", "insufficient_evidence", detail


def _check_window_span(check, n):
    for lo_key in ("start", "first", "begin", "from", "win_start"):
        if lo_key in check:
            lo = int(check[lo_key])
            for hi_key in ("end", "last", "stop", "to", "win_end"):
                if hi_key in check:
                    hi = int(check[hi_key])
                    return max(0, lo), min(n-1, hi)
            return max(0, lo), min(n-1, lo)
    if "frames" in check and isinstance(check["frames"], (list, tuple)) and check["frames"]:
        return min(check["frames"]), max(check["frames"])
    if "window" in check and isinstance(check["window"], (list, tuple)) and len(check["window"]) == 2:
        return int(check["window"][0]), int(check["window"][1])
    return None


def guard_static(shifts, width, height, plan, files=None, roi=None, exclude=None):
    """固定机位异常测量保护：原始测量另存，真实冲击保留，误配只替换该帧。"""
    n = len(shifts)
    original = np.array(shifts[:, :4], dtype=np.float64, copy=True)
    # 所有分量统一换算为 1920 宽等效像素；旋转/缩放按画面对角线比例换算。
    factor = 1920.0 / float(width)
    proxy_h = float(height) * factor
    radius = .5 * math.hypot(1920.0, proxy_h)
    scale = np.array([factor, factor, radius*math.pi/180.0, radius])
    values = (original - [0, 0, 0, 1]) * scale
    if not np.isfinite(values).all():
        raise ValueError("固定配准出现无效值，检查地景跟踪区")
    peak = float(np.linalg.norm(values, axis=1).max())
    span = plan.get("span_px")
    legacy_plan = files is None and "sample_indices" not in plan
    locked_candidate = (span is not None and span < 1 and peak > 5
                        and plan.get("jitter_px", 0) < .5
                        and plan.get("inlier_ratio", 1) >= .7)
    bad = np.zeros(n, bool)
    for j in range(4):
        filtered = _hampel(values[:, j], win=11, k=5., floor=3.)
        suspect = np.abs(values[:, j] - filtered) > 3.
        bad |= suspect
    bad[0] = False

    accepted = np.ones(n, bool)
    reason = ["ok"] * n
    replaced = np.zeros(n, bool)
    uncertain = np.zeros(n, bool)
    locked = False
    if legacy_plan and locked_candidate:
        locked = True
        shifts[:, :4] = [0, 0, 0, 1]
        accepted[:] = False
        reason = ["sampled_static_conflict"] * n
        print("抽样确认机位近乎静止，全程跟踪与其矛盾，停用几何补偿", flush=True)
        rejected = sorted(int(i) for i in np.flatnonzero(bad))
    else:
        details = {}
        for idx in np.flatnonzero(bad):
            idx = int(idx)
            strong = bool(shifts[idx, 5] >= .45 and shifts[idx, 4] >= 64)
            weak = bool(shifts[idx, 5] < .25 or shifts[idx, 4] < 16)
            if files is not None:
                decision, why, detail = _verify_static_outlier(
                    files, idx, roi or plan.get("roi"), exclude, width, original)
                details[idx] = detail
            elif strong:
                decision, why = "accept", "strong_support_preserved"
            elif weak:
                decision, why = "replace", "weak_match_interpolated"
            else:
                decision, why = "uncertain", "insufficient_evidence"
            if decision == "accept":
                reason[idx] = why
            elif decision == "replace":
                replaced[idx] = True
                accepted[idx] = False
                reason[idx] = why
            else:
                uncertain[idx] = True
                accepted[idx] = False
                reason[idx] = why
        unresolved = replaced | uncertain
        # 先做独立复核，再阻断真正低质量的固定跟踪；真实往复/冲击复核通过时保留。
        if bad.mean() > .25 and unresolved.mean() > .25:
            raise ValueError("固定机位跟踪不可靠，检查 --roi 后重新配准")
        if replaced.any():
            for j in range(4):
                shifts[:, j] = _fill_nan(np.where(replaced, np.nan, shifts[:, j]))
            print(f"已仅替换 {int(replaced.sum())} 帧异常配准，保留其余测量", flush=True)
        if uncertain.any():
            print(f"标记 {int(uncertain.sum())} 帧配准证据不足区间，未整段重置", flush=True)
        if replaced.any() or uncertain.any():
            # 局部失效窗口：只记录/降低受影响区间的置信度，不关闭全段分行或锁帧。
            intervals = []
            for idx in sorted(set(np.flatnonzero(replaced).tolist() +
                                  np.flatnonzero(uncertain).tolist())):
                intervals.append(dict(start=max(0, idx-1), end=min(n-1, idx+1),
                                      reason=reason[idx]))
            plan["local_invalidations"] = intervals
        rejected = sorted(set(np.flatnonzero(replaced).tolist() +
                              np.flatnonzero(uncertain).tolist()))
    plan["static_guard"] = dict(
        locked=bool(locked), raw_peak_px=round(peak, 3),
        flagged=[] if (legacy_plan and locked_candidate) else np.flatnonzero(bad).tolist(),
        rejected=rejected, replaced=np.flatnonzero(replaced).tolist(),
        uncertain=np.flatnonzero(uncertain).tolist(),
        measured=[[round(float(v), 5) for v in row] for row in original],
        accepted=accepted.tolist(), reason=reason,
        columns=["measured", "accepted", "reason"],
        proxy_width=1920, factor=round(factor, 8))
    return locked or bool(replaced.any())


@runlog.traced("registration")
def static_track(files, a, collect_samples):
    rows = None
    if a.row_stabilize:
        if __package__:
            from .static_rows import RowStabilizer
        else:
            from static_rows import RowStabilizer
        rows = RowStabilizer(len(files))
    shifts, w, h, samples = measure(a.tracking_files, a.roi, collect_samples, rows,
                                    monitor=a.city_monitor,
                                    exclude=getattr(a, "exclude", None))
    guard_static(shifts, w, h, a.plan, files=a.tracking_files, roi=a.roi,
                 exclude=getattr(a, "exclude", None))
    guard = a.plan["static_guard"]
    invalid = sorted(set(guard.get("rejected", [])))
    if guard.get("locked"):
        # 保留旧式整段静止冲突保护；正常流程下真实冲击/误配均为局部处理。
        rows = None
        a.no_lock = True
        samples = []
    elif invalid:
        # 局部失效：只影响异常帧附近的窗口/锁帧置信度，不关闭全段分行和锁帧。
        if rows is not None:
            if hasattr(rows, "invalidate"):
                try:
                    rows.invalidate(invalid)
                except Exception:
                    pass
            for check in getattr(rows, "checks", []):
                span = _check_window_span(check, len(files))
                if span is not None and any(span[0] <= i <= span[1] for i in invalid):
                    check["accepted"] = False
                    check["reason"] = "invalid_trajectory_frame"
        confidence = np.ones(len(files), np.float64)
        for idx in invalid:
            confidence[max(0, idx-2):min(len(files), idx+3)] *= 0.25
        a.lock_confidence = confidence
        if samples:
            stride = max(1, len(files) // SAMPLE_EVERY or 1)
            sample_ids = list(range(0, len(files), stride))
            keep = [s for s, frame_id in zip(samples, sample_ids) if frame_id not in set(invalid)]
            samples = keep
            if not samples and not a.no_lock:
                a.no_lock = True
        a.plan["row_windows_recomputed"] = [check for check in getattr(rows, "checks", [])
                                            if check.get("reason") == "invalid_trajectory_frame"]
    else:
        a.lock_confidence = np.ones(len(files), np.float64)
    if rows is not None:
        accepted = sum(check["accepted"] for check in rows.checks)
        print(f"固定镜头分行补偿：{accepted}/{len(rows.checks)} 个窗口通过验证", flush=True)
        a.plan["row_stabilization"] = dict(active=rows.active, windows=rows.checks)
        if not rows.active:
            rows = None
    else:
        a.plan["row_stabilization"] = dict(active=False, disabled=True)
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


class _Encoder:
    """One ffmpeg child with continuous stderr draining and a single owner."""
    def __init__(self, proc, path=None):
        self.proc = proc
        self.path = Path(path) if path is not None else None
        self._chunks = []
        self._size = 0
        self._thread = None
        stderr = getattr(proc, "stderr", None)
        if stderr is not None and hasattr(stderr, "read"):
            self._thread = threading.Thread(target=self._drain, args=(stderr,), daemon=True)
            self._thread.start()

    def _drain(self, stream):
        try:
            while True:
                try:
                    chunk = stream.read(4096)
                except (OSError, ValueError):
                    break
                if not chunk:
                    break
                self._chunks.append(chunk)
                self._size += len(chunk)
                while self._size > 200000 and len(self._chunks) > 1:
                    self._size -= len(self._chunks.pop(0))
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                try:
                    close()
                except OSError:
                    pass

    @property
    def stdin(self):
        return self.proc.stdin

    @property
    def frames(self):
        return getattr(self.proc, "frames", None)

    @property
    def stderr_text(self):
        return b"".join(self._chunks).decode("utf-8", "replace")

    def close_stdin(self):
        try:
            self.proc.stdin.close()
        except (BrokenPipeError, OSError, ValueError):
            pass

    def wait(self):
        try:
            code = self.proc.wait()
        finally:
            if self._thread is not None:
                self._thread.join(timeout=5)
        return code

    def poll(self):
        method = getattr(self.proc, "poll", None)
        return method() if method is not None else 0

    def kill(self):
        method = getattr(self.proc, "kill", None)
        if method is not None:
            try:
                method()
            except OSError:
                pass


class _EncodingFiles:
    """Own only this invocation's pending media. Leave completed QC evidence alone."""
    def __init__(self):
        self.files = {}
        self.active = []
        self.published = []
        self.committed = False

    def stage(self,target):
        import uuid
        if target.exists() or target.is_symlink():
            raise ValueError(f"输出已存在，请使用新目录 {target.name}")
        if target in self.files:
            raise ValueError(f"输出规格重复 {target.name}")
        path = target.with_name(".encoding-"+uuid.uuid4().hex+".mp4")
        self.files[target] = path
        return path

    def publish(self,target):
        import os
        if target not in self.files:
            raise ValueError(f"未登记的待发布文件 {target.name}")
        temp = self.files[target]
        if not temp.exists():
            del self.files[target]
            return  # In-memory encoder sinks have no output file.
        if target.exists() or target.is_symlink():
            raise ValueError(f"输出已存在，请使用新目录 {target.name}")
        if os.name=="nt":
            temp.rename(target)
        else:
            os.link(temp,target)
            temp.unlink()
        self.published.append(target)
        del self.files[target]

    def commit(self):
        self.committed = True
        self.published.clear()

    def cleanup(self):
        for proc in self.active:
            try:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            except (OSError, AttributeError):
                runlog.event("warning",stage="encoding",reason="io_error")
        self.active.clear()
        for path in list(self.files.values()):
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:
                runlog.event("warning",stage="encoding",reason="io_error")
        self.files.clear()
        if not self.committed:
            for path in self.published:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    runlog.event("warning",stage="encoding",reason="io_error")
        self.published.clear()


def _run(a,repair=None):
    import contextlib
    if __package__:
        from . import cache_guard
    else:
        import cache_guard
    source = getattr(a,"source",None)
    cache_root = cache_guard.find_cache_root(source,getattr(a,"input","auto")) if source is not None else None
    guard = cache_guard.lease(cache_root,"shared") if cache_root is not None else contextlib.nullcontext()
    with guard:
        if repair is not None:
            return _render_run(a,repair,None)
        staging = _EncodingFiles()
        try:
            result = _render_run(a,None,staging)
            staging.commit()
            return result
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
    if not hasattr(a, "no_lock"):
        # 旧调用方在移动模式可能不经过 prepare；移动模式本身不做静态锁帧。
        a.no_lock = a.mode == "moving"
    a.run_stage = "输入、显影与参考图预检"
    files = open_sequence(a)
    grade = a.grade

    a.run_stage = "机位和场景识别"
    prepare(files, a)
    outdir.mkdir(parents=True, exist_ok=True)
    out_w = a.width
    out_h = a.height or int(round(out_w * 9 / 16))
    if (a.no_master and getattr(a, "panel_mode", "source") == "source"
            and (a.mode == "moving" or a.no_lock)):
        # 只生成对比片时，不需要为未生成的 4K 母版预留画幅。
        out_w, out_h = 1920, 1080
    out_w = max(2, out_w // 2 * 2)
    out_h = max(2, out_h // 2 * 2)
    fps = fps_info(getattr(a, "fps", 30) or 30)
    win = int(getattr(a, "win", LOCK_WIN))
    if win < 1 or win % 2 == 0:
        raise ValueError("--win 须为正奇数，以免锁帧窗口中心偏移")
    if a.mode != "moving" and not a.no_lock:
        frame_bytes = out_w * out_h * (6 if grade else 3)
        estimated = (win + 2) * frame_bytes
        if estimated > 4 * 1024**3:
            raise ValueError(f"锁帧窗口 {win} 预计占用 {estimated/2**30:.2f} GiB，"
                             "超过 4 GiB 内存预算，请减小 --win")

    print(f"源目录 {src}\n帧数 {len(files)}  目标 {out_w}x{out_h} @ {fps['ratio']} fps")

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
        proposed = getattr(a, "exposure_proposed_ev", evser)
        guard = getattr(a, "exposure_guard", np.ones(len(files)))
        np.savetxt(outdir / "exposure.csv", np.c_[np.arange(len(files)), yser, evser, corr],
                   delimiter=",", header="frame,relative_ev,delta_ev,red,green,blue", comments="")
        np.savetxt(outdir / "exposure_proposed.csv",
                   np.c_[np.arange(len(files)), proposed, guard],
                   delimiter=",", header="frame,proposed_delta_ev,light_guard", comments="")

    # 画幅
    thetas, scales = shifts[:, 2], shifts[:, 3]
    Clist = None
    if moving:
        # 对比片可缩放到面板尺寸，只有交付母版才要求原生分辨率。
        need_w, need_h = ((16, 9) if a.no_master
                          and getattr(a, "panel_mode", "source") == "source"
                          else (out_w, out_h))
        Clist, (crop_w, crop_h, x0, y0) = trajectory(
            shifts, orig_w, orig_h, a, need_w, need_h)
        cx_, cy_ = (orig_w - 1) / 2.0, (orig_h - 1) / 2.0
        cdx = np.array([C[0, 0] * cx_ + C[0, 1] * cy_ + C[0, 2] - cx_ for C in Clist])
        cdy = np.array([C[1, 0] * cx_ + C[1, 1] * cy_ + C[1, 2] - cy_ for C in Clist])
        max_sx, max_sy = float(np.abs(cdx).max()), float(np.abs(cdy).max())
        print(f"  轨迹平滑 窗口 {a.smooth} 帧   修正 dx [{cdx.min():+.1f},{cdx.max():+.1f}]"
              f" dy [{cdy.min():+.1f},{cdy.max():+.1f}] px")
    else:
        # 固定延时：抠掉最大位移 + 边距，与所有模式共用目标比例和居中采样中心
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
        if avail_w <= 0 or avail_h <= 0:
            raise ValueError("安全补偿量超过源画幅，无法裁切；请减小 --smooth 或缩短序列")
        crop_w, crop_h = _crop_for_avail(avail_w, avail_h, out_w, out_h)
        x0, y0 = (orig_w - crop_w) // 2, (orig_h - crop_h) // 2
    a.plan["max_correction_px"] = [float(max_sx),float(max_sy)]
    if max_sx > .02*orig_w or max_sy > .02*orig_h:
        runlog.event("warning",stage="crop",max_x=max_sx,max_y=max_sy)
        print("警告：安全补偿量超过画幅 2%，请复核跟踪与裁切",flush=True)
    extra = float(getattr(a, "zoom_extra", 1.0) or 1.0)
    if extra > 1.0001:
        ax_, ay_ = getattr(a, "zoom_anchor", (0.5, 0.5))
        nw, nh, nx, ny = _zoom_box(crop_w, crop_h, x0, y0, orig_w, orig_h,
                                   extra, (ax_, ay_), out_w, out_h)
        print(f"  额外推近 {extra:.2f}x（锚点 {ax_:.2f},{ay_:.2f}）: "
              f"{crop_w}x{crop_h} -> {nw}x{nh}", flush=True)
        crop_w, crop_h, x0, y0 = nw, nh, nx, ny
    # 推近、分行场与旋转之后统一检查采样范围与原生像素，默认拒绝隐式放大。
    if crop_w < 2 or crop_h < 2 or x0 < 0 or y0 < 0 or x0 + crop_w > orig_w or y0 + crop_h > orig_h:
        raise ValueError("裁切窗口超出源画面有效范围，请调整 --zoom-extra/--smooth")
    if moving:
        corners=np.array([[x0,y0,1],[x0+crop_w-1,y0,1],
                          [x0,y0+crop_h-1,1],[x0+crop_w-1,y0+crop_h-1,1]],np.float64).T
        for k,C in enumerate(Clist):
            points=(C@corners)[:2]
            if (points[0].min()<2 or points[1].min()<2 or
                    points[0].max()>orig_w-3 or points[1].max()>orig_h-3):
                raise ValueError(f"第 {k} 帧裁切超出有效采样范围，请减小平滑窗口")
    a.plan["native_check"] = _native_crop_check(
        a, crop_w, crop_h, out_w, out_h)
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
        M = np.asarray(M, np.float64)
        # Match the source panel's sampling: when the crop is downscaled,
        # area-prefilter first and keep the half-pixel center convention in the
        # prefilter map. This avoids aliasing cubic samples on fine textures.
        scales = np.linalg.svd(M[:, :2], compute_uv=False)
        factor = float(scales.max()) if scales.size else 1.0
        if factor > 1.05:
            sw = max(1, int(round(orig_w / factor)))
            sh = max(1, int(round(orig_h / factor)))
            if sw < orig_w and sh < orig_h:
                small = cv2.resize(full, (sw, sh), interpolation=cv2.INTER_AREA)
                sx, sy = orig_w / sw, orig_h / sh
                # full = S @ small, with OpenCV's pixel-center resize convention.
                S = np.array([[sx, 0, (sx - 1) / 2],
                              [0, sy, (sy - 1) / 2],
                              [0, 0, 1]], np.float64)
                Ms = np.linalg.inv(S) @ np.vstack([M, [0, 0, 1]])
                return cv2.warpAffine(small, Ms[:2], (out_w, out_h),
                                      flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                      borderMode=cv2.BORDER_REFLECT_101)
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
    master = outdir / f"master-{out_w}x{out_h}-{fps['label']}.mp4"
    if repair is not None:
        master = master.with_name(master.stem+"_deblow.mp4")
        if a.deblow_region:
            _highlight_module().bounds(a.deblow_region,out_w,out_h)
    verify_requested = _verify_enabled(a)
    pending = master.with_name("unchecked-" + master.name) if repair is not None else master
    if repair is not None:
        _highlight_module().new_path(master)
        _highlight_module().new_path(pending)
    encode_to = pending
    if staging and not a.no_master:
        if master.exists() or master.is_symlink():
            raise ValueError("母版已存在，请使用新输出目录")
        # Keep the formal name untouched until full decode and QC finish.
        encode_to = staging.stage(master)
    common_out = ["-c:v", "libx264", "-preset", a.preset,
                  "-profile:v", "high10", "-level", str(a.level),
                  "-pix_fmt", "yuv420p10le",
                  "-b:v", a.bitrate, "-maxrate", a.bitrate, "-bufsize", "240M",
                  "-g", str(max(1, int(round(fps["value"] * 2)))),
                  "-color_primaries", "bt709", "-color_trc", "bt709",
                  "-colorspace", "bt709", "-color_range", "tv",
                  "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                  "-movflags", "+faststart", str(encode_to)]
    vf_in = "scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p10le"
    p_master = None
    if not a.no_master:
        runlog.event("encoder_start",artifact="master",width=out_w,height=out_h,fps=a.fps)
        p_master = _Encoder(subprocess.Popen(
            [ff, "-n" if repair is not None else "-y", "-v", "error",
             "-f", "rawvideo", "-pix_fmt", "bgr48le" if grade else "bgr24",
             "-s", f"{out_w}x{out_h}", "-r", _ffmpeg_rate(fps), "-i", "-",
             "-vf", vf_in] + common_out,
            stdin=subprocess.PIPE, stderr=subprocess.PIPE), encode_to)

    if staging and p_master is not None:
        staging.active.append(p_master)
    if repair is not None and p_master is not None:
        repair.active_encoders.append(p_master)
    cw, ch = 1920, 1080
    cmp_enc = {}
    cmp_specs = []
    merge_notes = []
    if not a.no_compare:
        f_big, f_small = _font(30), _font(22)
        panel_mode = getattr(a, "panel_mode", "source")
        requested = ["source", "resize"] if panel_mode == "both" else [panel_mode]
        for pm in requested:
            actual, reason = pm, None
            if pm == "source":
                if repair is not None:
                    actual, reason = "resize", "高光修复只作用于成片"
                elif grade:
                    actual, reason = "resize", "显影/调色在线性流程中完成，原图无法直接复现"
                elif alpha is not None:
                    actual, reason = "resize", "锁帧需要逐帧混合，原图面积滤波无法复现"
                elif rows is not None:
                    actual, reason = "resize", "分行补偿需要逐帧变形，原图面积滤波无法复现"
            existing = next((s for s in cmp_specs if s["panel"] == actual), None)
            if existing is not None:
                origin = existing["requested"][0]
                existing["requested"].append(pm)
                if reason and not existing.get("reason"):
                    existing["reason"] = reason
                why = reason or existing.get("reason") or "目标口径相同"
                if existing.get("reason") and origin != pm:
                    note = (f"{origin} 合并为 {actual}：{existing['reason']}"
                            + (f"（与 {pm} 同规格）" if pm != origin else ""))
                else:
                    note = f"{pm} 合并为 {actual}：{why}"
                existing["merges"].append(note)
                merge_notes.append(note)
            else:
                cmp_specs.append(dict(panel=actual, requested=[pm], reason=reason, merges=[]))
        for idx, spec in enumerate(cmp_specs):
            fn = "compare-1080p.mp4" if idx == 0 else "compare-1080p-from4k.mp4"
            spec["path"] = outdir / fn
        if merge_notes:
            print("  对比片规格合并：" + "；".join(merge_notes), flush=True)
        a.plan["comparison_specs"] = [
            dict(panel=s["panel"], requested=list(s["requested"]),
                 file=s["path"].name, merge_reason=s["reason"], merged_requests=list(s["merges"]))
            for s in cmp_specs]
        for spec in cmp_specs:
            pm = spec["panel"]
            cmp_path = spec["path"]
            # 细密纹理中的弱亮度变化易受帧间压缩影响。高质量评测时给编码器额外余量。
            color_params = "colorprim=bt709:transfer=bt709:colormatrix=bt709"
            rate = (["-crf", "14", "-maxrate", "65M", "-bufsize", "90M",
                     "-x264-params", "mbtree=0:aq-mode=2:" + color_params] if a.compare_hq else
                    ["-crf", "17", "-maxrate", "30M", "-bufsize", "60M",
                     "-x264-params", color_params])
            runlog.event("encoder_start",artifact="comparison",panel=pm,width=cw,height=ch*2,fps=a.fps)
            enc = _Encoder(subprocess.Popen(
                [ff, "-y", "-v", "error",
                 "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{cw}x{ch*2}", "-r", _ffmpeg_rate(fps), "-i", "-",
                 "-vf", "scale=in_range=full:out_range=tv:out_color_matrix=bt709",
                 "-c:v", "libx264", "-preset", a.preset, *rate,
                 "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                 "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                 "-movflags", "+faststart", str(staging.stage(cmp_path) if staging else cmp_path)],
                stdin=subprocess.PIPE, stderr=subprocess.PIPE), cmp_path)
            cmp_enc[pm] = (enc, cmp_path)
            if staging:
                staging.active.append(enc)
            if repair is not None:
                repair.active_encoders.append(enc)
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
            lock_conf = getattr(a, "lock_confidence", None)
            if lock_conf is not None:
                blend = blend * float(lock_conf[i])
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
    for enc, name in closers:
        if enc is None:
            continue
        enc.close_stdin()
    errors = []
    for enc, name in closers:
        if enc is None:
            continue
        code = enc.wait()
        runlog.event("encoder_exit",artifact="master" if enc is p_master else "comparison",
                     code=code,status="failed" if code else "success")
        if code != 0:
            errors.append((name, code, enc.stderr_text))
    if errors:
        for name, code, err in errors:
            print(err[-2500:])
        raise SystemExit(f"{errors[0][0]}编码失败 exit={errors[0][1]}")
    if staging:
        staging.active.clear()
    save_shifts(outdir,shifts)
    guard = a.plan.get("static_guard")
    if guard and guard.get("columns"):
        lines = ["frame,measured,accepted,reason"]
        for frame, (meas, ok, why) in enumerate(zip(guard["measured"],
                                                    guard["accepted"], guard["reason"])):
            lines.append(f"{frame},{json.dumps(meas, ensure_ascii=False)},{'1' if ok else '0'},{why}")
        (outdir / "guard.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if moving:
        a.plan.update(reg=reg, smooth=a.smooth)
    a.plan["crop"] = [crop_w, crop_h, x0, y0]
    a.plan["lock"] = alpha is not None

    def staged_path(path):
        return staging.files.get(path, path) if staging else path

    def is_simulated(enc, path):
        return (enc is not None and not Path(path).exists()
                and enc.frames is not None)

    sibling_probe = Path(ff).with_name("ffprobe")
    ffprobe = str(sibling_probe) if sibling_probe.is_file() else shutil.which("ffprobe")
    actual_master = encode_to if p_master is not None else None
    integrity = dict(master=None, comparisons={}, ok=True)
    technical_errors = []
    if p_master is not None:
        if is_simulated(p_master, actual_master):
            frames = p_master.frames
            mcheck = dict(ok=(frames == len(files)), simulated=True, decoded_frames=frames,
                          checks=dict(decodable=True, frames=frames == len(files),
                                      timestamps=True, size=True, color=True, fps=True),
                          errors=[] if frames == len(files) else ["模拟编码帧数不符"])
        else:
            mcheck = verify_video(
                actual_master, len(files), out_w, out_h, a.fps,
                pix_fmt="yuv420p10le",
                color=dict(color_primaries="bt709", color_transfer="bt709",
                           color_space="bt709", color_range="tv"),
                ffprobe=ffprobe, ffmpeg=ff)
        integrity["master"] = mcheck
        if not mcheck.get("ok"):
            technical_errors.append("母版完整性检查失败：" +
                                    ("；".join(mcheck.get("errors") or []) or "未通过"))
    for pm, (enc, cmp_path) in cmp_enc.items():
        actual_cmp = staged_path(cmp_path)
        if is_simulated(enc, actual_cmp):
            frames = enc.frames
            ccheck = dict(ok=(frames == len(files)), simulated=True, decoded_frames=frames,
                          checks=dict(decodable=True, frames=frames == len(files),
                                      timestamps=True, size=True, color=True, fps=True),
                          errors=[] if frames == len(files) else ["模拟编码帧数不符"])
        else:
            ccheck = verify_video(
                actual_cmp, len(files), cw, ch*2, a.fps, pix_fmt="yuv420p",
                color=dict(color_primaries="bt709", color_transfer="bt709",
                           color_space="bt709", color_range="tv"),
                ffprobe=ffprobe, ffmpeg=ff)
        integrity["comparisons"][cmp_path.name] = ccheck
        if not ccheck.get("ok"):
            technical_errors.append(
                f"对比片 {cmp_path.name} 完整性检查失败：" +
                ("；".join(ccheck.get("errors") or []) or "未通过"))
    a.plan["integrity"] = integrity
    if technical_errors:
        runlog.event("blocked",reason="integrity_failed")
        a.plan["quality"] = dict(status="blocked", verified=False, measurement=None,
                                 requires_user_confirmation=False)
        a.plan["delivery_decision"] = dict(action="blocked", reason="；".join(technical_errors),
                                           user_confirmation_required=False)
        raise SystemExit("文件完整性检查失败，未发布正式文件：" + "；".join(technical_errors))

    qc = None
    quality = dict(status="未复测", verified=False, measurement=None,
                   requires_user_confirmation=True)
    can_verify = p_master is not None or bool(cmp_enc)
    if verify_requested and can_verify:
        a.run_stage = "母版画质复测"
        print("正在从解码母版与同裁切原片复测画质 ..." if p_master is not None else "正在复测对比片 ...",
              flush=True)
        transform0 = mats[0] if mats is not None else frame_matrix(0)
        if p_master is not None:
            if is_simulated(p_master, actual_master):
                qc = dict(status="模拟编码，未做文件复测", simulated=True)
            else:
                def qc_source(i):
                    if grade:
                        rgb = files[i].linear()
                        return cv2.cvtColor(grade.source_table[rgb], cv2.COLOR_RGB2BGR)
                    return imread_any(files[i])
                try:
                    with runlog.stage("validation"):
                        qc = check_master_quality(
                            actual_master, qc_source, a.roi, len(files),
                            crop=(x0, y0, crop_w, crop_h),
                            source_size=(orig_w, orig_h), transform=transform0,
                            output_size=(out_w, out_h), fps=a.fps,
                            ffprobe=ffprobe, ffmpeg=ff)
                except Exception as exc:
                    qc = dict(status="原片解码失败", reason=str(exc))
        else:
            _, first_cmp = next(iter(cmp_enc.values()))
            first_enc = next(iter(cmp_enc.values()))[0]
            actual_cmp = staged_path(first_cmp)
            if is_simulated(first_enc, actual_cmp):
                qc = dict(status="模拟编码，未做文件复测", simulated=True)
            else:
                with runlog.stage("validation"):
                    qc = check_comparison(
                        actual_cmp, a.roi, len(files),
                        crop=(x0, y0, crop_w, crop_h),
                        source_size=(orig_w, orig_h), transform=transform0,
                        output_size=(out_w, out_h), fps=a.fps)
        status = qc.get("status")
        runlog.event("quality",status={"已测量":"measured","无改善":"unchanged","变差":"worse",
                                       "片段过短，仅检查帧数":"short",
                                       "跟踪不足，需人工复核":"unavailable"}.get(status,"blocked"),
                     delta=qc.get("delta",{}).get("jitter_px"),
                     flicker_delta=qc.get("delta",{}).get("flicker_ev"),
                     frames=qc.get("frames"),coverage=qc.get("coverage"),
                     raw_jitter=qc.get("raw",{}).get("jitter_px"),jitter=qc.get("processed",{}).get("jitter_px"),
                     raw_flicker=qc.get("raw",{}).get("flicker_ev"),flicker=qc.get("processed",{}).get("flicker_ev"),
                     worst_1s=qc.get("worst_1s",{}).get("processed_jitter_px"),
                     peak_frame=qc.get("peak_frame"),
                     motion_retained=qc.get("motion_retained"))
        a.plan["comparison"] = qc
        print("画质复测", json.dumps(qc, ensure_ascii=False), flush=True)
        technical_qc = status in ("无法解码对比片", "对比片尺寸异常", "帧数异常",
                                  "无法解码母版", "母版尺寸异常", "原片解码失败",
                                  "原片裁切区域为空", "母版完整性检查失败", "评估区域过小")
        measured = bool(qc.get("raw") and qc.get("processed"))
        quality = dict(status=status, verified=bool(measured and status in ("已测量","无改善","变差")),
                       measurement=qc.get("measurement",
                                          "comparison_video" if p_master is None else "decoded_master_plus_source_crop"),
                       requires_user_confirmation=bool(status != "已测量"),
                       warnings=list(qc.get("warnings") or []))
        a.plan["quality"] = quality
        if technical_qc:
            runlog.event("blocked",reason="qc_failed")
            a.plan["integrity"]["ok"] = False
            a.plan["delivery"] = "复测未通过"
            a.plan["delivery_decision"] = dict(action="blocked", reason=status,
                                               user_confirmation_required=False)
            raise SystemExit("复测技术失败，未发布母版：" + status)
    elif getattr(a, "verify", None) is False:
        quality["status"] = "跳过（--no-verify）"
        a.plan["quality"] = quality
    elif a.no_compare:
        quality["status"] = "跳过（--no-compare）"
        a.plan["quality"] = quality
    else:
        quality["status"] = "跳过（--no-verify）"
        a.plan["quality"] = quality

    if repair is not None:
        if len(repair.processor.rows)!=len(files):
            raise ValueError("高光修复帧数不完整")
        repair.finish(None if a.no_master else master,a.fps)
        a.plan["deblow"] = dict(enabled=True,frames=len(files),manual=bool(a.deblow_region))
    a.run_stage = "参考帧复核"
    if audit is not None:
        audit_master = (actual_master if p_master is not None and not is_simulated(p_master, actual_master)
                        and Path(actual_master).is_file() else None)
        audit.finish(audit_master)
        runlog.event("reference_qc",status=a.reference_info["judgement"],
                     delta_e00_median=a.reference_info["delta_e00_median"],
                     delta_e00_p90=a.reference_info["delta_e00_p90"])
        a.plan["grade"]["reference"].update({key:a.reference_info[key] for key in
                ("delta_e00_median","delta_e00_p90","judgement","criterion")})

    # 预览副本：母版是 120 Mbps 10bit，很多机器/手机解不动，播放时掉帧会被当成「抖」。
    # 所以另出一份 4K 8bit、45 Mbps 封顶的 review 文件，专门用来在电脑和手机上看。
    if getattr(a, "review", False) and not a.no_master:
        rv = outdir / ("master-review-4k-45M_deblow.mp4" if repair is not None else "master-review-4k-45M.mp4")
        if p_master is not None and not is_simulated(p_master, actual_master) and Path(actual_master).is_file():
            print(f"  预览副本: {rv.name}（4K 8bit，码率封顶 45 Mbps）", flush=True)
            runlog.event("encoder_start",artifact="preview")
            rv_write = staging.stage(rv) if staging else rv
            r = subprocess.run([ff, "-y", "-v", "error", "-i", str(actual_master),
                                "-c:v", "libx264", "-preset", "medium", "-crf", "21",
                                "-maxrate", "45M", "-bufsize", "90M",
                                "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                                "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv",
                                "-x264-params", "colorprim=bt709:transfer=bt709:colormatrix=bt709",
                                "-movflags", "+faststart", str(rv_write)],
                               capture_output=True)
            runlog.event("encoder_exit",artifact="preview",code=r.returncode,
                         status="warning" if r.returncode else "success")
            if r.returncode != 0:
                print("  预览副本转码失败：" + r.stderr.decode("utf-8", "replace")[-800:])
                if staging:
                    staging.files.pop(rv, None)
                try:
                    Path(rv_write).unlink(missing_ok=True)
                except OSError:
                    pass
            else:
                pcheck = verify_video(rv_write, len(files), out_w, out_h, a.fps,
                                      pix_fmt="yuv420p",
                                      color=dict(color_primaries="bt709",
                                                 color_transfer="bt709",
                                                 color_space="bt709",
                                                 color_range="tv"),
                                      ffprobe=ffprobe, ffmpeg=ff)
                if not pcheck.get("ok"):
                    print("  预览副本完整性检查失败，不发布：" +
                          "；".join(pcheck.get("errors") or []))
                    if staging:
                        staging.files.pop(rv, None)
                    try:
                        Path(rv_write).unlink(missing_ok=True)
                    except OSError:
                        pass
                else:
                    a.plan["preview_integrity"] = pcheck

    a.run_stage = "发布母版"
    quality_confirmed = bool(quality.get("verified")
                             and not quality.get("requires_user_confirmation")
                             and quality.get("status") == "已测量")
    accept_quality = bool(getattr(a, "accept_quality", False))
    unchecked_master = None
    if repair is None and not a.no_master and not quality_confirmed and not accept_quality:
        unchecked_master = master.with_name("unchecked-" + master.name)
        if unchecked_master.exists() or unchecked_master.is_symlink():
            raise ValueError("输出已存在，请使用新目录 " + unchecked_master.name)
        if staging and master in staging.files:
            staging.files[unchecked_master] = staging.files.pop(master)
    delivered_master = unchecked_master or master
    if repair is not None and not a.no_master and pending != master:
        _highlight_module().publish(pending,master)
        if pending.exists():
            pending.unlink()
    if staging:
        targets = list(staging.files)
        # Publish the master first, then comparisons and the optional review copy.
        if delivered_master in targets:
            targets.remove(delivered_master)
            targets.insert(0, delivered_master)
        for target in targets:
            staging.publish(target)
    if repair is None and not a.no_master and delivered_master.is_file() and delivered_master.stat().st_size:
        if unchecked_master is None:
            a.plan["published"] = _cache_tools().published(master,[p for _,p in cmp_enc.values()],
                                                           a.input_info.get("cache")=="develop")
        else:
            a.plan["retained_master"] = unchecked_master.name
    if accept_quality and not quality_confirmed and not a.no_master:
        quality["accepted_by_user"] = True
    published = bool(a.plan.get("published"))
    if a.no_master:
        action = "preview_only"
    elif published:
        action = "published"
    else:
        action = "not_published"
    a.plan["delivery_decision"] = dict(
        action=action, quality_status=quality.get("status"),
        user_confirmation_required=bool(quality.get("requires_user_confirmation")
                                        and not accept_quality),
        accepted_by_user=bool(accept_quality and not quality_confirmed and not a.no_master),
        retained_master=(unchecked_master.name if unchecked_master is not None else None))
    a.run_stage = "写入交付报告"
    a.plan["no_master"] = bool(a.no_master)
    conclusions = delivery.summary(a.plan) if repair is None else []
    report = [
        f"版本 {VERSION}",
        f"源目录: {src}",
        f"帧数: {len(files)}",
        f"母版: " + ("未出（--no-master）" if a.no_master else
                    f"{delivered_master.name}  {out_w}x{out_h} @ {fps['ratio']} fps ({fps['value']:.6g})  "
                    f"H.264 High10 / {a.bitrate}"),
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
    if merge_notes:
        report.append("对比片规格合并: " + "；".join(merge_notes))
    if "integrity" in a.plan:
        integ = a.plan["integrity"]
        m = integ.get("master")
        if m is not None:
            check_text = ("模拟编码" if m.get("simulated") else
                          ("通过" if m.get("ok") else "未通过"))
            report.append(
                f"文件完整性（母版）: {check_text}；解码 {m.get('decoded_frames', 0)}/"
                f"{len(files)} 帧，时间戳、尺寸和色彩标记"
                + ("已核对。" if not m.get("simulated") else "未做文件核对。"))
        else:
            report.append("文件完整性（母版）: 未出母版（--no-master）。")
        for cname, c in (integ.get("comparisons") or {}).items():
            ctext = ("模拟编码" if c.get("simulated") else
                     ("通过" if c.get("ok") else "未通过"))
            report.append(f"文件完整性（{cname}）: {ctext}；解码 "
                          f"{c.get('decoded_frames', 0)}/{len(files)} 帧。")
    if "quality" in a.plan:
        qinfo = a.plan["quality"]
        qtext = qinfo.get("status", "未知")
        if qinfo.get("verified"):
            qtext += f"（{qinfo.get('measurement') or '已测量'}）"
            if qinfo.get("requires_user_confirmation"):
                qtext += ("，用户已通过 --accept-quality 明确接受"
                          if qinfo.get("accepted_by_user") else "，画质存疑需用户确认保留")
        elif qinfo.get("requires_user_confirmation"):
            qtext += ("，用户已通过 --accept-quality 明确接受"
                      if qinfo.get("accepted_by_user") else "，未作为绿色通过，需用户确认保留")
        report.append("画质证据: " + qtext)
        comp = a.plan.get("comparison") or {}
        if comp.get("raw") and comp.get("processed"):
            extra = []
            if comp.get("coverage") is not None:
                extra.append(f"有效覆盖 {comp['coverage']:.1%}")
            if comp.get("worst_1s"):
                extra.append(f"最差1秒 {comp['worst_1s'].get('processed_jitter_px')} px")
            if comp.get("peak_frame") is not None:
                extra.append(f"峰值帧 {comp['peak_frame']}")
            if comp.get("motion_retained") is not None:
                extra.append(f"运动保留 {comp['motion_retained']}")
            if comp.get("coordinate_system"):
                extra.append("坐标系已记录")
            if extra:
                report.append("画质证据明细: " + "，".join(extra))
    if "delivery_decision" in a.plan:
        dec = a.plan["delivery_decision"]
        action_text = {"published": "已发布母版", "preview_only": "仅预览，未出正式母版",
                       "blocked": "技术失败，禁止发布", "not_published": "未发布母版"}.get(
                           dec.get("action"), str(dec.get("action")))
        if dec.get("action") == "not_published" and dec.get("retained_master"):
            action_text = "未发布正式母版（保留 unchecked 待确认）"
        confirm = "需要用户确认是否保留" if dec.get("user_confirmation_required") else "无需额外确认"
        if dec.get("accepted_by_user"):
            confirm = "已通过 --accept-quality 明确接受画质并保留"
        report.append(f"用户交付决定: {action_text}；{confirm}。")
        if dec.get("retained_master"):
            report.append(f"待确认文件: {dec['retained_master']}（未发布正式母版；"
                          "确认可接受后用 --accept-quality 重跑，或人工核验后处理）")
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
    runlog.event("result",master=not a.no_master,comparisons=len(cmp_enc),
                 verified=bool((a.plan.get("quality") or {}).get("verified")),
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
    import rawpy
    import scipy
    import PIL

    print(VERSION, sys.executable)
    for module in (cv2, np, scipy, PIL, rawpy):
        print(module.__name__, getattr(module,"__version__","unknown"))
    tl_media.engine()
    print("RAW engine OK")
    # Keep PyAV out of the main process: its bundled FFmpeg can collide with OpenCV's.
    try:
        checked = subprocess.run(
            [sys.executable, "-c", "import av; print(getattr(av, '__version__', 'unknown'))"],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"PyAV 独立进程检查失败：{exc}") from exc
    if checked.returncode:
        detail = (checked.stderr or checked.stdout or "").strip()[-800:]
        raise RuntimeError(f"PyAV 独立进程检查失败：{detail}")
    print("av", checked.stdout.strip() or "unknown", "(isolated process)")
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
        p.add_argument("--exclude", nargs=4, type=float, action="append", default=None,
                       metavar=("X0", "Y0", "X1", "Y1"),
                       help="排除区（归一化，可重复），各配准后备方法与识别都遵守")
        p.add_argument("--lock", "--lock-mountain", dest="lock_mountain",
                       action="store_true", default=False,
                       help="显式确认蒙版后启用固定机位山体锁帧（默认关闭）")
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
        p.add_argument("--pan-ease-allow-turnback", action="store_true",
                       help="仅 moving：明确确认折返可被匀化重铺（默认保留折返）")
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
    r.add_argument("--fps", type=str, help="帧率，支持 24000/1001 等有理数，默认取 look.fps，未配置时 30")
    r.add_argument("--allow-upscale", action="store_true",
                   help="显式允许裁切后原生像素小于输出尺寸（默认拒绝隐式放大）")
    r.add_argument("--bitrate", default="120M")
    r.add_argument("--level", default="6.2")
    r.add_argument("--preset", default="medium")
    r.add_argument("--win", type=int, default=LOCK_WIN)
    r.add_argument("--no-lock", action="store_true", help="只对齐，不做山体锁帧")
    r.add_argument("--band", nargs=2, type=float, default=None, metavar=("Y0", "Y1"),
                   help="只在该纵向条带内锁帧（0–1，如 0.42 0.50），用于山脊窄、下方云海在流动的素材")
    r.add_argument("--no-compare", action="store_true", help="不生成对比片")
    r.add_argument("--verify", action=argparse.BooleanOptionalAction, default=None,
                   help="从解码母版与同裁切原片复测画质，默认开启；--no-compare 时默认跳过，"
                        "但显式 --verify 仍复测母版")
    r.add_argument("--accept-quality", action="store_true",
                   help="复测为无改善/变差/跟踪不足或未复测时，仍明确接受并保留正式母版；"
                        "技术失败仍禁止发布")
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
    if hasattr(a, "fps") and a.fps is not None:
        try:
            info = fps_info(a.fps)
        except (ValueError, TypeError) as exc:
            ap.error(f"--fps 无效：{exc}")
        a.fps = info["value"]
        a.fps_num, a.fps_den, a.fps_ratio, a.fps_label = (
            info["num"], info["den"], info["ratio"], info["label"])
    for box in (getattr(a, "exclude", None) or []):
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
            ap.error("--exclude 要求 0 <= x0 < x1 <= 1，0 <= y0 < y1 <= 1")
    if getattr(a, "band", None) is not None:
        y0, y1 = a.band
        if not (0 <= y0 < y1 <= 1):
            ap.error("--band 要求 0 <= Y0 < Y1 <= 1")
    if getattr(a, "lock_mountain", False) and getattr(a, "no_lock", False):
        ap.error("--lock/--lock-mountain 与 --no-lock 不能同时指定")
    if hasattr(a, "win"):
        if a.win < 1 or a.win % 2 == 0:
            ap.error("--win 须为正奇数（锁帧窗口以当前帧为中心）")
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
