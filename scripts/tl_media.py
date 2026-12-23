"""Input selection, linear RGB handoff and SDR grading for timelapse.py."""
from __future__ import annotations

import csv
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


def select(a, image_ext, key):
    root = a.source.resolve()
    if not root.is_dir():
        raise ValueError(f"找不到序列目录 {root}")
    names = [f for f in root.iterdir() if f.is_file()]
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
        files = sorted(raw, key=engine()[0].natural)
    else:
        files = sorted(photos, key=key)
    if not files:
        raise ValueError(f"{root} 没有匹配的 {kind} 图片。显影缓存必须带 cache.json 和 registration.csv。")
    return kind, files[:a.limit or None]


def cache_frames(marker, limit, a=None):
    if not marker.is_file():
        raise ValueError("缺少上游 cache.json，无法确认线性 RGB")
    info = read_config(marker)
    root = marker.parent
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
    state = cache_guard.verify(info,[r["file"] for r in records],RAW_EXT,a)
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
    meta["fingerprint"] = cache_guard.seal(meta,snapshot,extension,a.limit)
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
            image = cv2.imdecode(np.fromfile(self.path, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"无法解码 {self.path}")
            rgb = cv2.LUT(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), TO_LINEAR)
        if self.crop:
            rgb = rgb[engine()[0].rect(self.crop, rgb.shape[1], rgb.shape[0])]
        return rgb

    def proxy(self, width=None):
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
        if self.use_regions:
            class Stabilized:
                n = len(self.corr)
                shape = (height, width, 3)

                def __getitem__(source, i):
                    return aligned(i)

            source = Stabilized()
            self.corr, self.local = self.plan.measure(source, self.config, out)
            self.corr *= self.strength
            self.local *= self.strength
            if hasattr(a, "light_guard"):
                self.corr *= a.light_guard[:,None]
                self.local *= a.light_guard[:,None]
            a.plan.update(deflicker="look.static", strength=self.strength)
        elif automatic is not None:
            self.corr = automatic
        self.corr = self.corr + self.balance
        np.savez(out / "correction.npz", corr=self.corr, local=self.local)
        a.plan["grade"] = {"working": "linear sRGB uint16 RGB", "output": "SDR",
                           "look": "look.json", "regions": self.use_regions,
                           "curve": "look" if "curve" in self.config.get("sdr", {}) else
                                    "sRGB" if self.transfer is None else "raw-timelapse SDR"}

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
        return paths
    if a.cmd == "run" and a.out.exists() and any(a.out.iterdir()):
        raise ValueError("显影或调色请用新的输出目录，避免覆盖已有配置或测量记录")
    try:
        a.grade = Grade(a, c, len(paths), kind == "jpg")
    except (TypeError, IndexError, KeyError, AttributeError) as exc:
        raise ValueError(f"请检查 look 参数的格式和数组长度。{exc}") from exc
    if a.references:
        preview_wb = wb
        if kind == "raw":
            with decoding(paths[0]) as rawpy, rawpy.imread(str(paths[0])) as raw:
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
        with decoding(paths[0]) as rawpy, rawpy.imread(str(paths[0])) as raw:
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
