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


def measure_chain(files, roi, redetect=30):
    """帧间链式配准，累积出「首帧坐标 -> 第 k 帧坐标」的相似变换参数。"""
    prev = None
    pts = mask = None
    T = np.eye(3)
    k = 1.0
    orig_w = orig_h = 0
    out = []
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
            out.append((0.0, 0.0, 0.0, 1.0, len(pts), 1.0))
            prev = g
            continue

        g = bandpass(cv2.resize(cv2.cvtColor(full, cv2.COLOR_BGR2GRAY),
                                (PROXY_W, prev.shape[0]), interpolation=cv2.INTER_AREA))
        q, st, err = cv2.calcOpticalFlowPyrLK(prev, g, pts, None, winSize=(31, 31), maxLevel=3)
        good = (st.ravel() == 1) & (err.ravel() < 18)
        aa, bb = pts.reshape(-1, 2)[good], q.reshape(-1, 2)[good]
        ratio = 0.0
        if len(aa) >= 12:
            Ap, inl = cv2.estimateAffinePartial2D(aa, bb, method=cv2.RANSAC,
                                                  ransacReprojThreshold=0.8, confidence=0.999)
            if Ap is not None:
                T = np.vstack([Ap, [0, 0, 1]]) @ T
                ratio = float((inl.ravel() == 1).mean())
        dx, dy, th, s = _params_from_T(T, k, orig_w, orig_h)
        out.append((dx, dy, th, s, len(aa), ratio))
        if ratio < 0.35:
            print(f"  第 {i+1} 帧跟踪内点率 {ratio:.2f}，重提特征", flush=True)
        if i % redetect == 0 or ratio < 0.35:
            fresh = cv2.goodFeaturesToTrack(g, 1400, 0.008, 10, mask=mask, blockSize=7)
            if fresh is not None and len(fresh) >= 12:
                pts = fresh
        prev = g
        if (i + 1) % 60 == 0 or i + 1 == len(files):
            print(f"  链式配准 {i+1}/{len(files)}", flush=True)
    return np.array(out), orig_w, orig_h


def smooth_path(shifts, sigma):
    from scipy.ndimage import gaussian_filter1d
    out = shifts.copy()
    for c in range(4):
        out[:, c] = gaussian_filter1d(shifts[:, c].astype(np.float64), max(1.0, sigma), mode="nearest")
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


def measure_flicker(files, shifts, roi, sigma=5.0, limit=0.3, pw=480):
    """返回 (每帧每通道 EV 校正量, log2 亮度序列, 全局 EV 校正)。

    测量区默认取配准 ROI（真实地形，已排除天空与流动的云），
    所有帧先按相似变换对齐，保证测的是同一块地。
    """
    ys, rgs, bgs = [], [], []
    for i, p in enumerate(files):
        img = imread_any(p)
        h, w = img.shape[:2]
        if i == 0:
            k = pw / float(w)
        ph = int(round(h * k))
        small = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if i > 0:
            th = math.radians(float(shifts[i][2]))
            sc = float(shifts[i][3])
            R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) * sc
            c = np.array([(w - 1) / 2.0, (h - 1) / 2.0])
            A = np.eye(3)
            A[:2, :2] = R
            A[:2, 2] = c + np.array([shifts[i][0], shifts[i][1]]) - R @ c
            S, Si = np.diag([k, k, 1.0]), np.diag([1 / k, 1 / k, 1.0])
            small = cv2.warpAffine(small, (S @ A @ Si)[:2], (pw, ph),
                                   flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                   borderMode=cv2.BORDER_REPLICATE)
        lin = _srgb_to_lin(small)
        y0, y1 = int(roi[1] * ph), int(roi[3] * ph)
        x0, x1 = int(roi[0] * pw), int(roi[2] * pw)
        pat = lin[y0:y1, x0:x1]
        mn = [float(pat[..., c_].mean()) for c_ in (0, 1, 2)]      # B, G, R
        Y = mn[0] * 0.0722 + mn[1] * 0.7152 + mn[2] * 0.2126
        ys.append(math.log2(max(Y, 1e-5)))
        rgs.append(math.log2(max(mn[2], 1e-5) / max(mn[1], 1e-5)))
        bgs.append(math.log2(max(mn[0], 1e-5) / max(mn[1], 1e-5)))

    from scipy.ndimage import gaussian_filter1d
    y, rg, bg = np.array(ys), np.array(rgs), np.array(bgs)
    ev = np.clip(gaussian_filter1d(y, sigma, mode="nearest") - y, -limit, limit)
    rb_r = np.clip(0.7 * (gaussian_filter1d(rg, 3.5, mode="nearest") - rg), -0.025, 0.025)
    rb_b = np.clip(0.7 * (gaussian_filter1d(bg, 3.5, mode="nearest") - bg), -0.025, 0.025)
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
        shifts, orig_w, orig_h = measure_chain(files, a.roi, a.redetect)
        samples = []
        if not a.no_lock:
            print("  移动延时不做山体锁帧（构图在变，静态天际线掩膜无意义），已自动关闭")
        a.no_lock = True
    else:
        shifts, orig_w, orig_h, samples = measure(files, a.roi, collect_samples=not a.no_lock)
    dxs, dys = shifts[:, 0], shifts[:, 1]
    print(f"  位移 dx [{dxs.min():+.2f},{dxs.max():+.2f}]  dy [{dys.min():+.2f},{dys.max():+.2f}] (原始像素)")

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
        sm = smooth_path(shifts, a.smooth)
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
    p_master = subprocess.Popen([ff, "-y", "-v", "error",
                                 "-f", "rawvideo", "-pix_fmt", "bgr24",
                                 "-s", f"{out_w}x{out_h}", "-r", str(a.fps), "-i", "-",
                                 "-vf", vf_in] + common_out,
                                stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    p_cmp = None
    if not a.no_compare:
        cw, ch = 1920, 1080
        cmp_path = outdir / "compare-1080p.mp4"
        p_cmp = subprocess.Popen([ff, "-y", "-v", "error",
                                  "-f", "rawvideo", "-pix_fmt", "bgr24",
                                  "-s", f"{cw}x{ch*2+6}", "-r", str(a.fps), "-i", "-",
                                  "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                                  "-pix_fmt", "yuv420p", "-color_primaries", "bt709",
                                  "-color_trc", "bt709", "-colorspace", "bt709",
                                  "-movflags", "+faststart", str(cmp_path)],
                                 stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        f_big, f_small = _font(30), _font(22)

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
        panel = None
        if p_cmp is not None:
            raw = full[y0:y0 + crop_h, x0:x0 + crop_w]
            panel = cv2.resize(raw, (1920, 1080), interpolation=cv2.INTER_AREA)
        return aligned, panel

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
        try:
            p_master.stdin.write(out.tobytes())
        except BrokenPipeError:
            break

        if p_cmp is not None:
            raw_panel = q[i - (nxt - cnt)][1]
            bot = cv2.resize(out, (1920, 1080), interpolation=cv2.INTER_AREA)
            top = tag_panel(raw_panel.copy(), "原始素材", f"frame {i+1} · 未做任何稳定", f_big, f_small)
            lock_tag = "对齐" if alpha is None else "对齐 + 山体锁定"
            bot = tag_panel(bot, "处理版", f"frame {i+1} · {lock_tag}", f_big, f_small)
            stack = np.vstack([top, np.full((6, 1920, 3), 16, np.uint8), bot])
            try:
                p_cmp.stdin.write(stack.tobytes())
            except BrokenPipeError:
                pass

        while q and (nxt - len(q)) < (i + 1 - half):
            old = q.popleft()
            acc = acc - old[0].astype(np.uint16)

        if (i + 1) % 30 == 0 or i + 1 == len(files):
            print(f"  渲染 {i+1}/{len(files)}", flush=True)

    print("阶段4/4 收尾 ...", flush=True)
    for proc, name in ((p_master, "母版"), (p_cmp, "对比片")):
        if proc is None:
            continue
        proc.stdin.close()
        err = proc.stderr.read().decode("utf-8", "replace")
        code = proc.wait()
        if code != 0:
            print(err[-2500:])
            raise SystemExit(f"{name}编码失败 exit={code}")

    np.savetxt(outdir / "shifts.csv", np.c_[np.arange(len(files)), dxs, dys, thetas, scales],
               delimiter=",", header="frame,dx,dy,theta_deg,scale", comments="",
               fmt=["%d", "%.4f", "%.4f", "%.5f", "%.7f"])
    report = [
        f"源目录: {src}",
        f"帧数: {len(files)}",
        f"母版: {master.name}  {out_w}x{out_h} @ {a.fps}fps  H.264 High10 / {a.bitrate}",
        f"裁切: {crop_w}x{crop_h} at ({x0},{y0})   最大补偿 {max_sx:.1f} / {max_sy:.1f} px",
        f"位移: dx [{dxs.min():+.2f},{dxs.max():+.2f}]  dy [{dys.min():+.2f},{dys.max():+.2f}]",
        "模式: " + (f"移动延时（链式配准 + 轨迹平滑 {a.smooth} 帧）" if moving else "固定延时（锚定首帧）"),
        f"旋转: [{thetas.min():+.4f},{thetas.max():+.4f}]°   缩放 [{scales.min():.6f},{scales.max():.6f}]"
        f"（已按相似变换全量补偿）",
        f"山体锁帧: {'关闭' if alpha is None else f'{a.win} 帧滑动平均，覆盖 {100*alpha.mean():.1f}%'}"
        + ("" if alpha is None or not a.band else f"（仅条带 y {a.band[0]:.2f}–{a.band[1]:.2f}）"),
        "去闪: " + ("关闭" if corr is None else
                   f"开（σ {a.defl_sigma} 帧，限幅 ±{a.defl_limit} EV，最大校正 {np.abs(evser).max():.3f} EV）"),
        f"对比片: {'无' if p_cmp is None else 'compare-1080p.mp4'}",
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
        sm = smooth_path(shifts, a.smooth)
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
        p.add_argument("--redetect", type=int, default=30,
                       help="moving 模式每隔多少帧重提特征（抑制累积漂移）")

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
    r.add_argument("--deflicker", action="store_true",
                   help="去亮度闪（静态地形区逐帧测 log2 亮度，高斯高频残差限幅校正，另治 R/B 白平衡漂移）")
    r.add_argument("--defl-sigma", type=float, default=5.0, help="去闪的高斯核（帧），越大越平滑")
    r.add_argument("--defl-limit", type=float, default=0.3, help="单帧最大校正量（EV）")
    r.add_argument("--ffmpeg", default=None)
    r.set_defaults(func=cmd_run)

    p = sub.add_parser("probe", help="只测抖动，不渲染")
    add_common(p)
    p.set_defaults(func=cmd_probe)

    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()
