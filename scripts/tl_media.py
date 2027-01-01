"""Input selection, linear RGB handoff and SDR grading for timelapse.py."""
from __future__ import annotations

import csv
import io
import math
import re
import shutil
import time
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

if __package__:
    from . import runlog, cache_guard, install_raw
else:
    import runlog, cache_guard, install_raw

RAW_EXT = set("3fr arw cr2 cr3 dng erf fff iiq kdc mef mos mrw nef nrw orf pef raf raw rw2 rwl sr2 srf srw x3f".split())


def engine():
    install_raw.ensure_installed()
    try:
        if __package__:
            from ._raw_engine import sequence, plan
        else:
            from _raw_engine import sequence, plan
    except ModuleNotFoundError as exc:
        raise SystemExit(f"缺少 {exc.name}。请运行 python -m pip install -r requirements-raw.txt。") from exc
    return sequence, plan


def decoder():
    try:
        import rawpy
    except ImportError as exc:
        raise SystemExit("RAW 显影需要 rawpy，请在运行当前脚本的 Python 环境安装 rawpy。") from exc
    return rawpy


@contextmanager
def decoding(source):
    rawpy = decoder()
    try:
        yield rawpy
    except rawpy.LibRawError as exc:
        raise ValueError(f"RAW 读取失败 {source}。请检查文件、机型和压缩格式是否受当前 LibRaw 支持。{exc}") from exc


def add_input(p):
    group = p.add_mutually_exclusive_group()
    group.add_argument("--log-dir", type=Path, help="独立 JSONL 日志目录，默认 ~/.timelapse-stabilizer/logs")
    group.add_argument("--no-log", action="store_true", help="关闭本次结构化日志")
    p.add_argument("--input", choices=("auto", "raw", "jpg", "linear"), default="auto",
                   help="同名 RAW+JPG 默认用 RAW。linear 读取带 cache.json 的显影目录。")
    p.add_argument("--raw-ext", help="只取指定 RAW 扩展名，例如 NEF")
    p.add_argument("--wb", nargs=4, type=float, metavar=("R", "G", "B", "G2"),
                   help="RAW 显影整段使用同一组白平衡系数，默认取首帧")
    p.add_argument("--look", type=Path, help="整段 SDR 调色 JSON")


def read_config(path):
    if not path:
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("look.json 应为 JSON 对象")
    return data


def _icc_description(icc):
    if not icc:
        return None
    try:
        from PIL import ImageCms
        profile = ImageCms.ImageCmsProfile(io.BytesIO(bytes(icc)))
        return (ImageCms.getProfileDescription(profile) or "").strip() or "嵌入配置"
    except Exception as exc:
        raise ValueError(f"图片 ICC 配置损坏或不受支持：{exc}") from exc


def _icc_is_srgb(name):
    text = (name or "").casefold()
    return "srgb" in text or "iec61966-2.1" in text or "iec 61966-2.1" in text


def _header_bit_depth(path, im):
    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        try:
            bits = im.tag_v2.get(258)
        except (AttributeError, KeyError, TypeError):
            bits = None
        if isinstance(bits, int):
            bits = (bits,)
        if bits and all(isinstance(v, int) for v in bits):
            return max(bits)
    if suffix == ".png":
        try:
            with path.open("rb") as f:
                head = f.read(33)
            if head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR":
                return int(head[24])
        except (OSError, ValueError, IndexError):
            pass
    return 8


def _probe_photo(path):
    path = Path(path)
    try:
        from PIL import Image
        with Image.open(path) as im:
            mode = im.mode
            width, height = im.size
            orientation = 1
            try:
                value = im.getexif().get(274, 1)
                orientation = int(value) if int(value) in range(1, 9) else 1
            except (AttributeError, TypeError, ValueError):
                pass
            icc = im.info.get("icc_profile")
            if icc is None:
                try:
                    icc = im.tag_v2.get(34675)
                except (AttributeError, KeyError, TypeError):
                    icc = None
            if isinstance(icc, (tuple, list)):
                icc = bytes(icc)
            bits = _header_bit_depth(path, im)
            transparency = im.info.get("transparency") is not None
            taken = None
            try:
                tags = im.getexif()
                nested = tags.get_ifd(34665) if 34665 in tags else {}
                for key in (36867, 36868, 306):
                    value = nested.get(key) or tags.get(key)
                    if value:
                        try:
                            import datetime as _dt
                            taken = _dt.datetime.strptime(str(value).strip(chr(0) + " "),
                                                          "%Y:%m:%d %H:%M:%S")
                            break
                        except ValueError:
                            continue
            except (OSError, ValueError, TypeError, KeyError, SyntaxError):
                taken = None
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"无法识别的图片 {path.name}：{exc}") from exc
    supported = ("RGB", "L", "P")
    if mode not in supported or transparency or bits not in (8, 16):
        raise ValueError(
            f"不支持的图片输入 {path.name}：模式 {mode}、位深 {bits}"
            + ("、含透明通道" if transparency else "")
            + "。仅支持 8/16 位 RGB、8 位灰度或不透明调色板图片，透明通道/CMYK/高位灰度等请先转换。")
    if bits == 16 and mode != "RGB":
        raise ValueError(f"不支持的 16 位图片输入 {path.name}：仅支持 16 位 RGB TIFF/PNG")
    name = _icc_description(icc)
    return dict(width=width, height=height, orientation=orientation, mode=mode,
                bit_depth=bits, channels="gray" if mode == "L" else "RGB",
                icc=bytes(icc) if icc else None, icc_name=name,
                transfer="sRGB", color_space="sRGB", taken=taken)


def _apply_orientation(array, orientation):
    if orientation == 2:
        return array[:, ::-1]
    if orientation == 3:
        return array[::-1, ::-1]
    if orientation == 4:
        return array[::-1, :]
    if orientation == 5:
        return np.swapaxes(array, 0, 1)
    if orientation == 6:
        return np.rot90(array, 3, axes=(0, 1))
    if orientation == 7:
        return np.rot90(np.swapaxes(array, 0, 1), 2, axes=(0, 1))
    if orientation == 8:
        return np.rot90(array, 1, axes=(0, 1))
    return array


def decode_photo(path):
    """Decode a normal image with explicit depth, channel, ICC and orientation."""
    path = Path(path)
    header = _probe_photo(path)
    try:
        buffer = np.frombuffer(path.read_bytes(), dtype=np.uint8)
    except OSError as exc:
        raise ValueError(f"无法读取 {path}：{exc}") from exc
    image = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"无法解码 {path}")
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"不支持的图片位深 {path.name}：{image.dtype}（仅支持 8/16 位）")
    bits = 16 if image.dtype == np.uint16 else 8
    if image.ndim == 2:
        array = image
    elif image.ndim == 3 and image.shape[2] == 1:
        array = image[:, :, 0]
    elif image.ndim == 3 and image.shape[2] == 3:
        array = image
    elif image.ndim == 3 and image.shape[2] == 4:
        raise ValueError(f"不支持的图片输入 {path.name}：含透明通道，请先移除 alpha 或统一铺底")
    else:
        raise ValueError(f"不支持的图片通道布局 {path.name}：{image.shape}")
    if array.ndim == 2:
        if bits == 16:
            raise ValueError(f"不支持的 16 位灰度图片 {path.name}：仅支持 16 位 RGB")
        bgr = cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
        channels = "gray"
    else:
        bgr = array
        channels = "RGB"
    if bits != header["bit_depth"]:
        raise ValueError(f"图片 {path.name} 的实际位深 {bits} 与文件头 {header['bit_depth']} 不一致")
    icc_name = header["icc_name"]
    if header["icc"]:
        if not _icc_is_srgb(icc_name):
            if bits == 16:
                raise ValueError(
                    f"不支持的 16 位图片 ICC 配置 {icc_name}（{path.name}）：仅支持 sRGB 或未标记")
            try:
                from PIL import Image, ImageCms
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                with Image.fromarray(rgb, "RGB") as source:
                    converted = ImageCms.profileToProfile(
                        source, ImageCms.ImageCmsProfile(io.BytesIO(header["icc"])),
                        ImageCms.createProfile("sRGB"), outputMode="RGB")
                    bgr = cv2.cvtColor(np.asarray(converted).copy(), cv2.COLOR_RGB2BGR)
            except Exception as exc:
                raise ValueError(f"图片 ICC 转换失败 {path.name}：{exc}") from exc
            icc_name = f"{icc_name} → sRGB"
    bgr = _apply_orientation(bgr, header["orientation"])
    info = dict(bit_depth=bits, channels=channels, orientation=header["orientation"],
                icc=icc_name or "未标记，假定 sRGB", transfer="sRGB", color_space="sRGB",
                width=int(bgr.shape[1]), height=int(bgr.shape[0]))
    return np.ascontiguousarray(bgr), info


def read_display_bgr(path):
    """8-bit display BGR for analysis/proxy paths; render uses Frame.linear()."""
    bgr, info = decode_photo(path)
    if info["bit_depth"] == 16:
        linear = TO_LINEAR16[cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)]
        return cv2.cvtColor(TO_DISPLAY[linear], cv2.COLOR_RGB2BGR)
    return bgr


def read_image_bgr(path):
    """Depth-preserving encoded BGR (uint8 or uint16) after orientation/ICC."""
    return decode_photo(path)[0]


def sort_paths(files, key):
    def stable(path):
        natural = tuple(key(path)) if key else (path.stem.casefold(),)
        return natural, path.name.casefold(), path.name
    return sorted(files, key=stable)


def sequence_preflight(files, probe_images=True):
    """Detect ambiguous ordering, gaps, time reversal and geometry changes."""
    ordered = list(files)
    report = dict(count=len(ordered), ordered=[p.name for p in ordered],
                  warnings=[], requires_confirmation=False, checks={})
    probes = []
    if probe_images:
        for path in ordered:
            probes.append((path, _probe_photo(path)))
        sizes = {(h["width"], h["height"]) for _, h in probes}
        orientations = {h["orientation"] for _, h in probes}
        depths = {h["bit_depth"] for _, h in probes}
        if len(sizes) > 1:
            detail = ", ".join(f"{p.name}={h['width']}x{h['height']}" for p, h in probes[:6])
            raise ValueError(f"输入序列尺寸发生变化，请按镜头拆分后分别处理：{detail}")
        if len(orientations) > 1:
            raise ValueError(f"输入序列方向发生变化（EXIF orientation={sorted(orientations)}），请先统一方向")
        if len(depths) > 1:
            raise ValueError(f"输入序列位深不一致（{sorted(depths)}），请统一为 8 位或 16 位")
        report["checks"]["size"] = list(next(iter(sizes)))
        report["checks"]["orientation"] = sorted(orientations)
        report["checks"]["bit_depth"] = sorted(depths)
        report["has_16bit"] = 16 in depths
        report["icc"] = sorted({h["icc_name"] or "未标记，假定 sRGB" for _, h in probes})
    parsed = []
    for path in ordered:
        match = re.fullmatch(r"(.*?)(\d+)", path.stem)
        parsed.append((match.group(1), int(match.group(2))) if match else (path.stem, None))
    prefixes = {prefix for prefix, _ in parsed}
    if len(prefixes) > 1:
        report["warnings"].append({
            "code": "multiple_prefixes", "prefixes": sorted(prefixes)[:12],
            "message": f"发现多个文件名前缀 {sorted(prefixes)[:8]}，请确认是否同一镜头"})
    numbered = [(path, prefix, number) for path, (prefix, number) in zip(ordered, parsed)
                if number is not None]
    if numbered:
        numbers = [item[2] for item in numbered]
        seen, duplicates = set(), []
        for number in numbers:
            if number in seen and number not in duplicates:
                duplicates.append(number)
            seen.add(number)
        if duplicates:
            report["warnings"].append({
                "code": "duplicate_number", "numbers": duplicates[:20],
                "message": f"发现重复序号 {duplicates[:8]}，排序将按完整文件名稳定决定，请确认镜头边界"})
        if len(prefixes) == 1:
            missing = [n for n in range(min(numbers), max(numbers) + 1) if n not in seen]
            if missing:
                report["warnings"].append({
                    "code": "number_gap", "missing": missing[:50], "count": len(missing),
                    "message": f"序列序号存在 {len(missing)} 个缺口（如 {missing[:8]}），不会自动补帧"})
    if probe_images:
        timed = [(path, h["taken"]) for path, h in probes if h.get("taken") is not None]
        reversals = []
        for (p0, t0), (p1, t1) in zip(timed, timed[1:]):
            if t1 < t0:
                reversals.append([p0.name, p1.name])
        if reversals:
            report["warnings"].append({
                "code": "time_regression", "pairs": reversals[:12],
                "message": f"发现 EXIF 拍摄时间倒退 {reversals[:4]}，请确认镜头边界或文件顺序"})
        report["checks"]["timestamps"] = len(timed)
    if report["warnings"]:
        report["requires_confirmation"] = True
    return report


def raw_preflight(paths, wb=None, sample_count=5):
    """Lightweight RAW sample without full development: size, WB and clipping."""
    started = time.monotonic()
    rawpy = decoder()
    total = len(paths)
    if total <= sample_count:
        indices = list(range(total))
    else:
        indices = sorted({int(round(v)) for v in np.linspace(0, total - 1, sample_count)})
    frames, errors, sizes = [], [], set()
    for index in indices:
        path = paths[index]
        try:
            with rawpy.imread(str(path)) as raw:
                dims = getattr(raw, "sizes", None)
                width = int(getattr(dims, "width", getattr(raw, "raw_width", 0)))
                height = int(getattr(dims, "height", getattr(raw, "raw_height", 0)))
                white = float(getattr(raw, "white_level", 65535) or 65535)
                black = float(getattr(raw, "black_level", 0) or 0)
                camera = list(getattr(raw, "camera_whitebalance", []) or [])
                if len(camera) == 4 and camera[3] == 0:
                    camera[3] = camera[1]
                camera = [float(v) for v in camera] if len(camera) == 4 else None
                pixels = getattr(raw, "raw_image_visible", None)
                colors = getattr(raw, "raw_colors_visible", None)
                if colors is None:
                    colors = getattr(raw, "raw_colors", None)
                clipping, means = {}, {}
                if pixels is not None:
                    array = np.asarray(pixels)
                    threshold = white - max(1.0, white * 1e-4)
                    clipped = array >= threshold
                    if colors is not None and np.shape(colors) == array.shape:
                        colors = np.asarray(colors)
                        for channel, name in enumerate(("R", "G1", "B", "G2")):
                            mask = colors == channel
                            if mask.any():
                                clipping[name] = float(clipped[mask].mean())
                                means[name] = float(array[mask].astype("f").mean())
                    else:
                        clipping["all"] = float(clipped.mean())
                sizes.add((width, height))
                frames.append(dict(index=index, file=path.name, width=width, height=height,
                                   white_level=white, black_level=black, camera_wb=camera,
                                   channel_clipping=clipping, channel_mean=means))
        except Exception as exc:
            errors.append(dict(index=index, file=path.name, error=str(exc)))
    if not frames:
        raise ValueError("RAW 预检失败，无法读取任何抽样帧：" +
                         "; ".join(f"{e['file']} {e['error']}" for e in errors[:3]))
    if len(sizes) > 1:
        raise ValueError(f"RAW 抽样帧尺寸/方向发生变化 {sorted(sizes)}，请按镜头拆分后分别显影")
    width, height = next(iter(sizes))
    warnings = []
    if errors:
        warnings.append({"code": "preflight_errors", "count": len(errors),
                         "message": f"RAW 抽检有 {len(errors)} 帧读取失败，显影时仍会完整校验"})

    def clip_score(entry):
        values = list(entry["channel_clipping"].values())
        return float(np.mean(values)) if values else 0.0

    def balance(entry):
        means = entry["channel_mean"]
        if not all(k in means for k in ("R", "G1", "B")):
            return 0.0
        return abs(math.log2((means["R"] + 1) / (means["G1"] + 1))) + \
            abs(math.log2((means["B"] + 1) / (means["G1"] + 1)))

    valid = [entry for entry in frames if entry["camera_wb"] and
             all(np.isfinite(v) and v > 0 for v in entry["camera_wb"])]
    chosen = min(valid, key=lambda e: (clip_score(e), balance(e), abs(e["index"] - (total - 1) / 2))
                 ) if valid else None
    if wb is not None:
        selected_wb, source = list(wb), "user"
    elif chosen is not None:
        selected_wb, source = list(chosen["camera_wb"]), f"frame:{chosen['index']}"
    else:
        selected_wb, source = None, "first_frame"
    max_clip = max((clip_score(entry) for entry in frames), default=0.0)
    highlight_clipped = max_clip > 0.005
    if highlight_clipped:
        warnings.append({
            "code": "highlight_clipped", "max_clip_fraction": max_clip,
            "message": f"RAW 抽样帧通道削顶率最高 {max_clip:.2%}，已削顶高光无法恢复；"
                       "显影使用关闭自动提亮的线性 sRGB 16 位，请据此控制后续调色"})
    result = dict(sampled_indices=indices, size=[width, height], frames=frames,
                  selected_index=chosen["index"] if chosen else 0,
                  wb_source=source, wb=selected_wb, highlight_clipped=highlight_clipped,
                  max_clip_fraction=max_clip, clipping_limit="1 LSB raw / white level",
                  warnings=warnings, errors=errors,
                  elapsed_s=round(time.monotonic() - started, 4),
                  pipeline="抽检 -> 代理分析 -> 按需全分辨率 AHD 显影（linear sRGB uint16 RGB）")
    return result


def select(a, image_ext, key):
    root = a.source.resolve()
    if not root.is_dir():
        raise ValueError(f"找不到序列目录 {root}")
    names = [f for f in root.iterdir() if cache_guard.is_source_file(f)]
    raw = [f for f in names if f.suffix.lower()[1:] in RAW_EXT]
    photos = [f for f in names if f.suffix.lower() in image_ext]
    marker = root / "cache.json"
    if root.name == "linear" and (root.parent / "cache.json").is_file():
        marker = root.parent / "cache.json"
    if (a.input=="linear" and not marker.is_file() and (root/"develop"/"cache.json").is_file()):
        marker = root/"develop"/"cache.json"
    kind = a.input
    if a.raw_ext:
        ext = a.raw_ext.lower().lstrip(".")
        if kind not in ("auto", "raw") or ext not in RAW_EXT:
            raise ValueError("--raw-ext 需要一个支持的 RAW 扩展名，不能和其它输入类型组合")
        kind = "raw"
        raw = [f for f in raw if f.suffix.lower() == "." + ext]
    if kind == "auto":
        if marker.is_file() and (photos or raw):
            raise ValueError("目录同时有缓存和原片，请用 --input 指定素材")
        if raw and photos:
            if (any(f.suffix.lower() not in (".jpg", ".jpeg") for f in photos) or
                    not {f.stem.casefold() for f in photos} <= {f.stem.casefold() for f in raw}):
                raise ValueError("RAW 和图片未配对，请分镜头存放或指定 --input raw / --input jpg")
        kind = "linear" if marker.is_file() else "raw" if raw else "jpg"
    if kind == "linear":
        return kind, cache_frames(marker, a.limit, a)
    if getattr(a,"cache_source",None) is not None or getattr(a,"allow_cache_mismatch",False):
        raise ValueError("缓存复用参数仅用于显影缓存")
    if a.cmd!="develop" and (getattr(a,"margin",None) is not None or getattr(a,"align",None) is not None):
        raise ValueError("仅 develop 可预配准原片，其余入口的 --margin 和 --align 仅核对缓存")
    if kind == "raw":
        if len({f.suffix.lower() for f in raw}) > 1:
            raise ValueError("找到多种 RAW 文件，请用 --raw-ext 选择一种")
        files = sort_paths(raw, key) if key is not None else sort_paths(raw, engine()[0].natural)
    else:
        files = sort_paths(photos, key)
    if not files:
        raise ValueError(f"{root} 没有匹配的 {kind} 图片。显影缓存必须带 cache.json 和 registration.csv。")
    return kind, files[:a.limit or None]


def cache_frames(marker, limit, a=None, verify_content=False):
    if not marker.is_file():
        raise ValueError("缺少上游 cache.json，无法确认线性 RGB")
    info = read_config(marker)
    root = marker.parent
    with cache_guard.lease(root,"shared"):
        count, size = info.get("count"), info.get("size")
        if (info.get("linear") != "sRGB uint16" or info.get("order", "RGB") != "RGB"
                or info.get("channels", "RGB") != "RGB" or info.get("transfer", "linear") != "linear"
                or type(count) is not int or count < 1 or not isinstance(size, list) or len(size) != 2
                or not all(type(v) is int and v > 0 for v in size)):
            raise ValueError("需要上游 develop 的线性 sRGB uint16 RGB 缓存")
        files = sorted((root / "linear").glob("*.npy"))
        if not files:
            raise ValueError("该目录显影缓存已回收或帧文件缺失（cache.json 仍在），请改用 RAW 原片目录，去掉 --input linear 重新显影到新目录")
        if limit and limit>count:
            raise ValueError("显影缓存帧数少于 --limit，请重新显影")
        if len(files) != count or any(p.name != f"{i:06d}.npy" for i, p in enumerate(files)):
            raise ValueError("缓存数量或编号不完整，请重新显影到新目录")
        with (root / "registration.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f)
            if not rows.fieldnames or rows.fieldnames[:2] != ["index", "file"]:
                raise ValueError("registration.csv 表头异常")
            records = list(rows)
            if [row.get("index") for row in records] != [str(i) for i in range(count)]:
                raise ValueError("registration.csv 与缓存序号不一致")
        content = verify_content or bool(getattr(a,"cache_check_content",False))
        state = cache_guard.verify(info,[r["file"] for r in records],RAW_EXT,a,
                                   root=root,verify_content=content)
        if a is not None:
            a.cache_state = state
        subset = files[:limit or None]
        for path in subset:
            z = np.load(path, mmap_mode="r", allow_pickle=False)
            if z.dtype != np.uint16 or z.shape != (size[1], size[0], 3):
                raise ValueError(f"{path.name} 不是标记尺寸的 uint16 RGB，已停止")
        return subset


@runlog.traced("develop")
def develop(a, paths, dest, wb):
    with cache_guard.lease(dest,"exclusive"):
        return _develop(a, paths, dest, wb)


def _develop(a, paths, dest, wb):
    if dest == a.source.resolve() or a.source.resolve() in dest.parents:
        raise ValueError("显影目录必须在原始素材之外")
    if dest.exists():
        raise ValueError(f"显影目录已存在。直接读取已有完整缓存或另选新目录 {dest}")
    seq, _ = engine()
    decoder()
    align = getattr(a, "align", None)
    margin = getattr(a, "margin", None)
    if align:
        seq.rect(align, 960, 540)
    if margin is not None and not 0 <= margin < .25:
        raise ValueError("--margin 需要在 [0, 0.25) 范围内")
    opts = SimpleNamespace(out=dest, wb=wb, width=a.raw_width, start=0, stride=1,
                           margin=(.015 if align else 0.) if margin is None else margin, align=align)
    extension = getattr(a,"raw_ext",None)
    extension = extension.lower().lstrip(".") if extension else None
    accepted = {extension} if extension else RAW_EXT
    original,snapshot = cache_guard.inventory(a.source.resolve(),accepted)
    if original[:a.limit or None]!=paths:
        raise ValueError("原片列表已变化，请重新选择序列")
    started = time.monotonic()
    dest.mkdir(parents=True, exist_ok=False)
    # The upstream develop command writes cache.json only after the last frame.
    with decoding(a.source):
        try:
            seq.cache(opts, paths)
        except ValueError as exc:
            budget = re.fullmatch(r"Need about ([0-9.]+) GB for cache",str(exc))
            if not budget:
                raise
            required = float(budget.group(1))*1.02
            free = shutil.disk_usage(dest).free/1e9
            flag = "--width" if a.cmd=="develop" else "--raw-width"
            raise ValueError(f"显影缓存含预留约需 {required:.2f} GB / 可用 {free:.2f} GB / "
                             f"缺口约 {max(0.,required-free):.2f} GB。可用 {flag} 降采样，"
                             "或检查旧 develop 缓存后释放空间，重试时请选择新目录。") from exc
    marker = dest/"cache.json"
    meta = read_config(marker)
    # Remove the unsealed upstream marker until the full manifest is sealed.
    marker.unlink()
    count = meta.get("count")
    if type(count) is not int or count != len(paths):
        raise ValueError("显影缓存帧数记录异常，请重新显影")
    try:
        blocks = cache_guard.manifest(dest/"linear",[f"{i:06d}.npy" for i in range(count)])
    except OSError as exc:
        raise ValueError("显影缓存帧文件不完整，请重新显影") from exc
    meta["engine"] = cache_guard.current_engine()
    meta["fingerprint"] = cache_guard.seal(meta,snapshot,extension,a.limit,manifest=blocks)
    meta["develop_seconds"] = round(time.monotonic()-started,3)
    staged = dest/"cache.pending.json"
    # Clean up only the temporary metadata file created by this invocation.
    pending = staged.open("x",encoding="utf8")
    try:
        with pending as f:
            json.dump(meta,f,ensure_ascii=False,indent=2,allow_nan=False)
        staged.replace(marker)
    finally:
        try:
            if staged.exists():
                staged.unlink()
        except OSError:
            runlog.event("warning",artifact="cache",reason="io_error")
    frames = cache_frames(marker, 0)
    runlog.event("result",artifact="cache",frames=len(frames))
    return frames


def srgb_table(n):
    x = np.arange(65536, dtype=np.float32) / 65535
    y = np.where(x <= .0031308, x * 12.92, 1.055 * x**(1/2.4) - .055)
    return np.rint(y * n).astype(np.uint8 if n == 255 else np.uint16)


TO_DISPLAY = srgb_table(255)
_s = np.arange(256, dtype=np.float32) / 255
TO_LINEAR = np.rint(np.where(_s <= .04045, _s/12.92, ((_s+.055)/1.055)**2.4) * 65535).astype(np.uint16)
_s16 = np.arange(65536, dtype=np.float32) / 65535
TO_LINEAR16 = np.rint(np.where(_s16 <= .04045, _s16/12.92,
                               ((_s16+.055)/1.055)**2.4) * 65535).astype(np.uint16)


class Frame:
    """Only analysis sees BGR8. The render path always calls linear()."""
    def __init__(self, path, kind, wb, crop):
        self.path, self.kind, self.wb, self.crop = path, kind, wb, crop

    def linear(self):
        if self.kind == "linear":
            rgb = np.load(self.path, mmap_mode="r", allow_pickle=False)
        elif self.kind == "raw":
            seq, _ = engine()
            with decoding(self.path) as rawpy, rawpy.imread(str(self.path)) as raw:
                rgb = seq.develop(raw, self.wb)
        else:
            bgr, info = decode_photo(self.path)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if info["bit_depth"] == 16:
                rgb = TO_LINEAR16[rgb]
            else:
                rgb = cv2.LUT(rgb, TO_LINEAR)
        if self.crop:
            rgb = rgb[engine()[0].rect(self.crop, rgb.shape[1], rgb.shape[0])]
        return rgb

    def proxy(self, width=None):
        if self.kind == "raw":
            seq, _ = engine()
            with decoding(self.path) as rawpy, rawpy.imread(str(self.path)) as raw:
                sizes = getattr(raw, "sizes", None)
                full_width = int(getattr(sizes, "width", getattr(raw, "raw_width", 0)) or 0)
                half = bool(width and full_width and full_width // 2 >= width)
                rgb = seq.develop(raw, self.wb, half=half)
            if self.crop:
                rgb = rgb[engine()[0].rect(self.crop, rgb.shape[1], rgb.shape[0])]
            h, w = rgb.shape[:2]
            if width and width < w:
                rgb = cv2.resize(rgb, (width, round(width*h/w)), interpolation=cv2.INTER_AREA)
            return cv2.cvtColor(TO_DISPLAY[rgb], cv2.COLOR_RGB2BGR)
        rgb = self.linear()
        h, w = rgb.shape[:2]
        if width and width < w:
            rgb = cv2.resize(rgb, (width, round(width*h/w)), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(TO_DISPLAY[rgb], cv2.COLOR_RGB2BGR)

    def photo(self, width):
        rgb = self.linear()
        h, w = rgb.shape[:2]
        rgb = cv2.resize(rgb, (width, round(width*h/w)), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(TO_DISPLAY[rgb], cv2.COLOR_RGB2GRAY)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype("f") / 65535
        return gray, cv2.GaussianBlur(bgr, (0, 0), 3.0)



class Grade:
    """The look's static ROIs and masks refer to the stabilized output canvas."""
    def __init__(self, a, c, n, jpeg):
        seq, self.plan = engine()
        if not isinstance(c, dict):
            raise ValueError("look/recipe 应为 JSON 对象")
        # Legacy reference audits were written into look.json. They are not
        # recipe fields; ignore them on reload instead of rejecting the recipe.
        c = {k: v for k, v in c.items() if k != "_reference_audit"}
        if c.get("readonly") is True and "recipe_file" in c:
            raise ValueError("audit.json 是只读审计记录，请用 recipe.json 作为 --look 配方")
        self.config = c
        if not isinstance(c.get("areas", {}), dict) or not isinstance(c.get("smooth_areas", {}), dict):
            raise ValueError("areas 和 smooth_areas 应为区域名到参数的映射")
        self.local = np.zeros((n, len(c.get("areas", {}))), dtype="f")
        self.corr = np.zeros((n, 3), dtype="f")
        self.use_regions = bool(c.get("static")) and a.deflicker is not False
        self.strength = a.defl_strength if a.defl_strength is not None else 1.
        keys = {"wb", "rgb_gain", "static", "areas", "smooth_areas", "sigma", "limit", "sdr",
                "ridge", "lit", "peak", "feather", "crop", "fps", "hdr", "proof_frames"}
        if set(c) - keys:
            raise ValueError(f"本流程未支持这些 look 字段 {sorted(set(c)-keys)}")
        opts = c.get("sdr", {})
        regional = {"sky", "sun", "shade", "peak", "cloud", "front", "warmth", "detail"}
        if not isinstance(opts, dict) or set(opts) - regional - {"ev", "curve"}:
            raise ValueError("请检查 look 的 sdr 参数名称")
        if regional.intersection(opts) and "ridge" not in c:
            raise ValueError("分区调色需要 ridge 分界线")
        if "peak" in opts and "peak" not in c:
            raise ValueError("峰区调色需要设置 peak 椭圆")
        if "crop" in c:
            seq.rect(c["crop"], 1920, 1080)
        if not c.get("static") and any(k in c for k in ("smooth_areas", "sigma", "limit")):
            raise ValueError("区域去闪需要 look.static 指定静止区域")
        for box in list(c.get("static", [])) + list(c.get("areas", {}).values()):
            seq.rect(box, 480, 270)
        for name, (first, last, sigma, limit) in c.get("smooth_areas", {}).items():
            if name not in c.get("areas", {}) or not (0 <= first < last < n and sigma > 0 and limit > 0):
                raise ValueError(f"局部去闪窗口 {name} 无效，请检查区域名和帧号")
        if not (0 <= c.get("limit", .3) <= 10 and c.get("sigma", 5) >= 0):
            raise ValueError("检查 look 的去闪范围和宽度")
        gain = np.asarray(c.get("rgb_gain", [1, 1, 1]), dtype="f")
        if gain.shape != (3,) or not np.isfinite(gain).all() or gain.min() <= 0:
            raise ValueError("rgb_gain 需要三个正数，顺序为 R G B")
        self.balance = np.log2(gain)
        self.transfer = None if jpeg and "curve" not in opts else self.plan.response(c)
        # The uncorrected comparison panel uses the same default RAW rendering as a neutral look.
        self.source_table = TO_DISPLAY if jpeg else np.rint(
            self.plan.response({})(np.arange(65536, dtype="f") / 65535) * 255).astype(np.uint8)
        self.srgb = srgb_table(65535) if self.transfer is None else None
        # Validate even the deferred masks/keyframes before a large RAW decode.
        for name, values in opts.items():
            if name != "curve":
                if not np.isfinite(np.asarray(values, dtype=float)).all():
                    raise ValueError(f"{name} 包含无效数值")
                self.plan.at(values, 0)
        self.apply(np.zeros((54, 96, 3), np.uint16), 0)

    def prepare(self, a, out, aligned, automatic, width, height):
        (out / "look.json").write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf8")
        proposed_corr = proposed_local = None
        applied_corr = applied_local = None
        if self.use_regions:
            class Stabilized:
                n = len(self.corr)
                shape = (height, width, 3)

                def __getitem__(source, i):
                    return aligned(i)

            source = Stabilized()
            self.corr, self.local = self.plan.measure(source, self.config, out)
            proposed_corr, proposed_local = self.corr.copy(), self.local.copy()
            self.corr *= self.strength
            self.local *= self.strength
            guard = np.ones(len(self.corr), dtype="f")
            if hasattr(a, "light_guard"):
                guard = np.asarray(a.light_guard, dtype="f")
                self.corr *= guard[:,None]
                self.local *= guard[:,None]
            applied_corr, applied_local = self.corr.copy(), self.local.copy()
            a.plan.update(deflicker="look.static", strength=self.strength)
            self._report_exposure(a, out, proposed_corr, proposed_local,
                                  applied_corr, applied_local, guard)
        elif automatic is not None:
            self.corr = automatic
            proposed_corr = applied_corr = self.corr.copy()
        self.corr = self.corr + self.balance
        np.savez(out / "correction.npz", corr=self.corr, local=self.local)
        a.plan["grade"] = {"working": "linear sRGB uint16 RGB", "output": "SDR",
                           "look": "look.json", "regions": self.use_regions,
                           "curve": "look" if "curve" in self.config.get("sdr", {}) else
                                    "sRGB" if self.transfer is None else "raw-timelapse SDR"}

    def _report_exposure(self, a, out, proposed_corr, proposed_local,
                         applied_corr, applied_local, guard):
        """jumps.json 只代表应用强度/保护前的拟议测量，另报实际应用结果。"""
        jumps_path = out / "jumps.json"
        proposed_info = read_config(jumps_path) if jumps_path.is_file() else {}
        actual_info = dict(proposed_info)
        actual_info["static_EV_after"] = None
        actual_info["applied_status"] = "unmeasured"
        tracks_path = out / "tracks.csv"
        if tracks_path.is_file():
            try:
                rows = np.loadtxt(tracks_path, delimiter=",", skiprows=1)
                if rows.ndim == 1:
                    rows = rows[None, :]
                rel = rows[:, 1]
                def worst(x):
                    if len(x) < 2:
                        return [0, 0.0]
                    step = np.abs(np.diff(x))
                    return [int(step.argmax()+1), round(float(step.max()), 5)]
                actual_info["static_EV_before"] = worst(rel)
                actual_info["static_EV_after"] = worst(rel + applied_corr[:, 1])
                actual_info["applied_status"] = "recomputed_from_tracks"
            except (OSError, ValueError, IndexError):
                pass
        report = dict(
            source="look.static", strength=float(self.strength),
            light_guard=bool(np.any(guard != 1)),
            proposed=dict(
                jumps=proposed_info,
                max_abs_ev=float(np.abs(proposed_corr).max()) if len(proposed_corr) else 0.0,
                max_abs_local=float(np.abs(proposed_local).max()) if proposed_local.size else 0.0),
            applied=dict(
                jumps=actual_info,
                max_abs_ev=float(np.abs(applied_corr).max()) if len(applied_corr) else 0.0,
                max_abs_local=float(np.abs(applied_local).max()) if applied_local.size else 0.0),
            note="jumps.json 的 proposed 为应用强度与亮灯保护前的拟议测量；"
                 "最终画面指标应由解码母版复测，不能直接以 jumps.json 代替。")
        (out / "exposure_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        merged = dict(proposed_info)
        merged.update(stage="proposed_before_strength_and_light_guard",
                      proposed=proposed_info, applied=actual_info, note=report["note"])
        jumps_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf8")
        a.plan["exposure"] = report
        print(f"区域去闪 拟议最大 {report['proposed']['max_abs_ev']:.3f} EV / "
              f"实际应用 {report['applied']['max_abs_ev']:.3f} EV，"
              f"亮灯保护 {'已应用' if report['light_guard'] else '未触发'}", flush=True)

    def apply(self, rgb, i):
        z = rgb.astype("f") / 65535
        z = self.plan.grade(z, i, self.config, self.corr, self.local, "sdr")
        if not np.isfinite(z).all():
            raise ValueError(f"第 {i} 帧调色超出范围")
        if self.transfer is None:
            display = self.srgb[np.rint(np.clip(z, 0, 1) * 65535).astype(np.uint16)]
        else:
            display = np.rint(self.transfer(z) * 65535).astype(np.uint16)
        return cv2.cvtColor(display, cv2.COLOR_RGB2BGR)


def open_sequence(a, image_ext, key):
    kind, paths = select(a, image_ext, key)
    runlog.event("input",kind=kind,frames=len(paths),raw_width=getattr(a,"raw_width",0))
    a.input_info = {"type": kind, "count": len(paths), "extension": paths[0].suffix.lower()}
    sequence_info = None
    if kind == "jpg":
        sequence_info = sequence_preflight(paths, True)
        a.sequence_preflight = sequence_info
        a.input_info["sequence"] = sequence_info
        a.input_info["color"] = {
            "input": "sRGB 16-bit RGB" if sequence_info.get("has_16bit") else "sRGB 8-bit RGB",
            "icc": sequence_info.get("icc", []),
            "transfer": "sRGB", "working": "linear sRGB uint16 RGB",
            "display": "sRGB", "video": "BT.709 limited range"}
        for warning in sequence_info["warnings"]:
            print(f"输入序列预检提示：{warning['message']}", file=sys.stderr)
    elif kind == "raw":
        sequence_info = sequence_preflight(paths, False)
        a.sequence_preflight = sequence_info
        a.input_info["sequence"] = sequence_info
        for warning in sequence_info["warnings"]:
            print(f"输入序列预检提示：{warning['message']}", file=sys.stderr)
        a.input_info["color"] = {
            "input": "RAW → AHD linear sRGB uint16 RGB",
            "icc": ["rawpy sRGB"], "transfer": "scene-linear sRGB",
            "working": "linear sRGB uint16 RGB", "display": "sRGB",
            "video": "BT.709 limited range"}
    elif kind == "linear":
        a.input_info["color"] = {
            "input": "upstream linear sRGB uint16 RGB", "transfer": "linear",
            "working": "linear sRGB uint16 RGB", "display": "sRGB",
            "video": "BT.709 limited range"}
    if kind=="raw" and getattr(a,"references",None):
        sidecars={p.stem.casefold() for p in paths[0].parent.iterdir()
                  if p.is_file() and p.suffix.casefold()==".xmp"}
        count=sum(p.stem.casefold() in sidecars for p in paths)
        a.input_info["xmp"]={"matched":count,"total":len(paths),"applied":False}
        print(f"发现 {count}/{len(paths)} 张 RAW 有同名 XMP。当前版本不应用 Adobe 参数；"
              "如需保留 Lightroom 调色，请在 Classic 选中 RAW 按 Ctrl+S，"
              "保留同名 XMP 和可能生成的 ACR。参考图仿色继续运行。",flush=True)
    if a.cmd != "develop" and len(paths) < 3:
        raise ValueError("帧数太少，至少需要 3 帧")
    c = read_config(a.look)
    if "_reference_audit" in c:
        c.pop("_reference_audit")
        if not getattr(a,"references",None):
            print("此 look 只复用基础参数，复现仿色请同时提供 --references",file=sys.stderr)
    wb = a.wb if a.wb is not None else c.get("wb")
    if a.wb is not None:
        c["wb"] = a.wb
    if (kind=="jpg" and a.wb) or (kind!="raw" and getattr(a,"raw_width",0)):
        raise ValueError("--wb 和 --raw-width 仅用于 RAW 显影")
    if wb is not None and (not isinstance(wb, list) or len(wb) != 4 or
                           not all(type(v) in (float, int) and np.isfinite(v) and v > 0 for v in wb)):
        raise ValueError("白平衡需要四个正数 R G B G2")
    if kind == "jpg" and wb is not None:
        raise ValueError("JPG 已经显影，请用 rgb_gain 调色并删除 RAW 的 wb")
    raw_info = None
    if kind == "raw":
        raw_info = raw_preflight(paths, wb)
        a.input_info["raw_preflight"] = raw_info
        for warning in raw_info["warnings"]:
            print(f"RAW 预检提示：{warning['message']}", file=sys.stderr)
        if wb is None and raw_info.get("wb"):
            wb = raw_info["wb"]
            a.input_info["wb_source"] = raw_info["wb_source"]
        elif wb is not None:
            a.input_info["wb_source"] = "user"
    if a.cmd == "develop":
        if kind != "raw":
            raise ValueError("develop 需要 RAW 原片")
        dest = a.out.resolve()
        develop(a, paths, dest, wb)
        print(f"显影完成，共 {len(paths)} 帧，可复用 {dest}")
        try:
            size = sum(p.stat().st_size for p in (dest/"linear").glob("*.npy"))
            seconds = read_config(dest/"cache.json")["develop_seconds"]
            runlog.event("result",artifact="cache",cache_bytes=size,rebuild_seconds=seconds)
            if size>=2**30:
                print(f"显影缓存 {size/2**30:.2f} GiB，本次显影耗时 {seconds/60:.1f} 分钟。可保留供二次调色。")
        except OSError:
            runlog.event("warning",artifact="cache",reason="io_error")
        return
    if a.cmd == "run":
        if a.fps is None:
            a.fps = float(c.get("fps", 30))
        if not np.isfinite(a.fps) or a.fps <= 0:
            raise ValueError("帧率应为正数")
    a.grade = None
    if a.references:
        if c.get("crop"):
            raise ValueError("参考图匹配需要原构图，请去掉 look.crop")
    if kind == "jpg" and not a.look and not a.references:
        if not (sequence_info and sequence_info.get("has_16bit")):
            return paths
        a.input_info["pipeline"] = "linear16"
    if a.cmd == "run" and a.out.exists() and any(a.out.iterdir()):
        raise ValueError("显影或调色请用新的输出目录，避免覆盖已有配置或测量记录")
    try:
        a.grade = Grade(a, c, len(paths), kind == "jpg")
    except (TypeError, IndexError, KeyError, AttributeError) as exc:
        raise ValueError(f"请检查 look 参数的格式和数组长度。{exc}") from exc
    if a.references:
        preview_wb = wb
        if kind == "raw":
            preview_index = raw_info.get("selected_index", 0) if raw_info else 0
            with decoding(paths[preview_index]) as rawpy, rawpy.imread(str(paths[preview_index])) as raw:
                preview_wb = engine()[0].wb_values(raw, wb)
        with runlog.stage("preflight"):
            if __package__:
                from .reference_match import resolve
            else:
                from reference_match import resolve
            resolve(a,paths,kind,lambda i: Frame(paths[i],kind,preview_wb,None).linear())
            runlog.event("references",count=len(a.matches))
    if kind == "raw" and a.cmd == "run":
        dest = a.out.resolve() / "develop"
        paths = develop(a, paths, dest, wb)
        kind = "linear"
        a.input_info["cache"] = "develop"
    if kind == "raw":
        preview_index = raw_info.get("selected_index", 0) if raw_info else 0
        with decoding(paths[preview_index]) as rawpy, rawpy.imread(str(paths[preview_index])) as raw:
            wb = engine()[0].wb_values(raw, wb)
        a.input_info["wb"] = wb
    if kind == "linear":
        meta = read_config(paths[0].parent.parent / "cache.json")
        if wb is not None and (not meta.get("wb") or not np.allclose(meta["wb"], wb)):
            if not getattr(a,"allow_cache_mismatch",False):
                raise ValueError("显影缓存的白平衡与 look 不同，请从原片重新显影")
            a.cache_state = "override"
            runlog.event("warning",artifact="cache",mismatch=True)
            print("警告，保留缓存内白平衡，显影后无法更改。",file=sys.stderr)
        a.input_info["cache_state"] = getattr(a,"cache_state","verified")
        print(f"缓存白平衡 {meta.get('wb')}，边距 {meta.get('margin')}，对齐区域 {meta.get('align')}",file=sys.stderr)
        a.input_info.update(wb=meta.get("wb"), prealigned=bool(meta.get("align")), size=meta["size"])
        if meta.get("align"):
            print("此缓存显影时已预配准，运动识别只反映剩余位移。移动镜头请使用未预配准的原片。", file=sys.stderr)
    return [Frame(p, kind, wb, c.get("crop")) for p in paths]
