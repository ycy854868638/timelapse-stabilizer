"""Classify light patterns independently of camera motion and time JPG grades."""
from pathlib import Path
import csv
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.interpolate import PchipInterpolator

if __package__:
    from . import city_light
else:
    import city_light


def features(bgr):
    """Use relative image bands, not coordinates from a particular shot."""
    bgr = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sky = gray[:200]
    # Compact maxima on smooth dark background. Reject branches and text edges.
    blur = cv2.GaussianBlur(sky, (0, 0), 3)
    contrast = sky.astype('f') - cv2.GaussianBlur(sky, (0, 0), 2)
    flat = cv2.morphologyEx(blur, cv2.MORPH_GRADIENT, np.ones((11,11), np.uint8)) < 6
    peak = (sky == cv2.dilate(sky, np.ones((5,5), np.uint8))) & (contrast > 10)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(contrast > 6))
    compact = (stats[:,4] <= 12) & (stats[:,2] < 6) & (stats[:,3] < 6)
    y, x = np.where(peak & compact[labels] & flat & (blur < 70))
    stars = len(np.unique(x//64 + 10*(y//40)))
    ground = gray[140:]
    lights = (ground > 130) & (ground.astype('f') - cv2.GaussianBlur(ground, (0,0), 4) > 48)
    lit = int((cv2.resize(lights.astype('f'), (16,8), interpolation=cv2.INTER_AREA) > .008).sum())
    # A sunlit snow ridge can be as bright as windows. Check vertical runs too.
    gx = np.abs(cv2.Sobel(gray,cv2.CV_32F,1,0))
    gy = np.abs(cv2.Sobel(gray,cv2.CV_32F,0,1))
    vertical = np.uint8((gx > 65) & (gx > 4*gy))
    runs = cv2.morphologyEx(vertical,cv2.MORPH_OPEN,np.ones((6,1),np.uint8))
    open_sky = np.mean((blur < 85) & flat)
    # Robust log luminance and warm/cool balance. Isolated stars, cars and the sun
    # contribute little to these statistics.
    small = cv2.resize(bgr, (80,45), interpolation=cv2.INTER_AREA).astype('f')
    luma = small @ np.float32([.0722,.7152,.2126])
    warm = np.log2((small[:,:,2]+12)/(small[:,:,0]+12))
    return np.array([stars, lit, np.median(sky), np.median(ground),
                     np.log2(np.median(luma[:20])+5), np.log2(np.median(luma[26:])+5),
                     np.median(warm[:20]), np.median(warm[26:]),
                     np.log2(np.percentile(luma[:23], 85)+5), lights.mean(), runs.sum(), open_sky])


def classify(track, override="auto"):
    stars, lamps, sky, ground = track.T[:4]
    dark = sky < 80
    stellar = (stars >= 6) & dark & (track[:,11] > .37)
    urban = (lamps >= 26) & (ground < 125) & (track[:,10] > 350)
    required = max(2, int(np.ceil(.10*len(track))))
    if np.sum(urban) >= required and np.median(lamps[urban]) >= 48:
        route = "city"
    elif np.sum(stellar) >= required and np.median(stars[stellar]) >= 8:
        route = "stars"
    elif np.sum(urban) >= required or np.median(track[:,10]) > 2600:
        route = "city"
    elif np.sum(dark) > .8*len(track) and np.median(ground) < 35:
        route = "neutral"
    else:
        route = "nature"
    return dict(detected=route, selected=route if override=="auto" else override,
                samples=len(track), star_samples=int(stellar.sum()), city_samples=int(urban.sum()))


def progress(ids, track, scene, anchors, n, moving=False, city=None):
    """Integrate bounded light changes between exact anchors, in either direction."""
    signals = track[:,4:10].copy()
    if scene == "city":
        if city is None:
            city = dict(ambient=city_light.baseline(track), events=[])
        delta = city_light.speed(signals, track, ids, city)
    elif scene == "stars":
        # Ignore the foreground and the number of stars. Discount noise near black.
        # A day-to-stars shot transitions smoothly from landscape to sky weighting.
        night = np.clip((100-gaussian_filter1d(track[:,2],1.5))/65,0,1)[:,None]
        weights = ((1-night)*[.65,.55,.65,.24,.35,0] + night*[.7,0,.16,0,.5,0])[1:]
    elif scene == "nature":
        weights = [.65,.55,.65,.24,.35,0]
    else:
        weights = np.zeros(6)
    if scene != "city":
        filtered = gaussian_filter1d(median_filter(signals, size=(3,1), mode="nearest"),
                                     1.25, axis=0, mode="nearest")
        delta = np.linalg.norm(np.diff(filtered, axis=0)*weights, axis=1)
    delta = np.minimum(delta, .16)
    if scene == "stars":
        delta *= np.clip((track[1:,2]+5)/55, .18, 1.)
    timeline = np.arange(n)
    cumulative = PchipInterpolator(ids, np.r_[0.,np.cumsum(delta)])(timeline)
    phase = np.zeros(n)
    for k,(left,right) in enumerate(zip(anchors, anchors[1:])):
        seg = slice(left,right+1)
        t = (timeline[seg]-left)/(right-left)
        span = cumulative[right]-cumulative[left]
        mix = (.32 if moving else .72)*np.clip((span-.08)/.55,0,1)
        u = (1-mix)*t + mix*(cumulative[seg]-cumulative[left])/max(span,1e-8)
        # Ease into and out of each chosen look without overshooting or reversing.
        phase[seg] = k + u*u*(3-2*u)
        phase[left], phase[right] = k, k+1
    phase[anchors[-1]:] = len(anchors)-1
    return phase


def analyze(files, a):
    count = len(files)
    ids = np.unique(np.rint(np.linspace(0, count-1, min(count, 97 if a.references else 25))).astype(int))
    def sample(f):
        if hasattr(f, "proxy"):
            return f.proxy(640)
        img = cv2.imdecode(np.fromfile(f,np.uint8),cv2.IMREAD_REDUCED_COLOR_2)
        if img is None:
            raise ValueError(f"无法读取场景样本 {f}")
        return img
    samples = []
    def measure_sample(i):
        img = sample(files[i])
        if a.cmd == "inspect" and a.scene in ("auto","city"):
            samples.append(cv2.resize(img,(640,360),interpolation=cv2.INTER_AREA))
        return features(img)
    track = np.stack([measure_sample(i) for i in ids])
    info = classify(track, a.scene)
    a.light_track = ids, track
    a.city_monitor = None
    if info["selected"] == "city":
        if a.cmd == "inspect":
            obs = np.stack([city_light.light_map(frame) for frame in samples])
            info["city"] = city_light.describe(track, obs, ids, a.mode=="moving")
            info["city"]["sampled"] = True
        else:
            a.city_monitor = city_light.Monitor(count)
    if a.references:
        info["reference_frames"] = sorted(a.matches)
    return info


def match(folder, source, kind):
    if kind == "linear":
        with (source[0].parent.parent/"registration.csv").open(encoding="utf-8-sig",newline="") as f:
            names = [Path(row["file"]) for row in csv.DictReader(f)][:len(source)]
    else:
        names = source
    lookup = {}
    for i,p in enumerate(names):
        key = p.stem.casefold()
        if key in lookup:
            raise ValueError(f"同名原片不唯一 {p.name}")
        lookup[key] = i
    refs = [folder] if folder.is_file() else list(folder.iterdir())
    pairs = {}
    for ref in refs:
        if not ref.is_file() or ref.suffix.lower() not in (".jpg",".jpeg"):
            continue
        i = lookup.get(ref.stem.casefold())
        if i is None or i in pairs or ref.resolve() == names[i].resolve():
            raise ValueError(f"请将参考 JPG 单独存放，保留原片文件名且每帧仅一张。请检查 {ref.name}")
        pairs[i] = ref
    if not pairs:
        raise ValueError("未找到可用的 JPG 参考图")
    return pairs


def fit(base, target):
    """Robust per-channel tone mapping in SDR display space. Preserve endpoints."""
    # Refuse mismatched frames even when their filenames happen to match.
    a = cv2.cvtColor(base,cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    if min(a.std(), b.std()) > .012 and np.corrcoef(a.ravel(),b.ravel())[0,1] < .55:
        raise ValueError("同名参考图与原片的明暗结构不符，请检查对应帧和裁切")
    table = []
    for c in range(3):
        x,y = base[:,:,c].ravel(),target[:,:,c].ravel()
        edges = np.linspace(0,1,25)
        bins = np.digitize(x, edges)
        xx,yy = [0.],[0.]
        for j in range(1,len(edges)):
            sel = bins==j
            if sel.sum() < 32:
                continue
            centre = float(np.median(x[sel]))
            if .002 < centre < .998:
                xx.append(centre)
                yy.append(float(np.clip(np.median(y[sel]), centre-.28, centre+.28)))
        if len(xx)<3:
            raise ValueError("参考原片有效色阶不足，无法可靠拟合")
        curve = PchipInterpolator(xx+[1.], np.maximum.accumulate(yy+[1.]))
        table.append(curve(np.linspace(0,1,65536)).astype("f")*65535)
    return np.asarray(table)


class ReferenceGrade:
    def __init__(self, a, files, out):
        frames = sorted(a.matches)
        self.tables = []
        for i in frames:
            src = files[i].linear()
            ref = cv2.imdecode(np.fromfile(a.matches[i],np.uint8),cv2.IMREAD_COLOR)
            h,w = src.shape[:2]
            if ref is None or abs(ref.shape[1]*h/(ref.shape[0]*w)-1)>.015:
                raise ValueError(f"参考图需能解码并保持原构图 {a.matches[i].name}")
            size = (480,round(480*h/w))
            sample = cv2.resize(src,size,interpolation=cv2.INTER_AREA)
            base = a.grade.apply(sample,i).astype("f")/65535
            target = cv2.resize(ref,size,interpolation=cv2.INTER_AREA).astype("f")/255
            self.tables.append(fit(base,target))
        self.phase = progress(*a.light_track, a.plan["scene"]["selected"], frames,
                              len(files), a.mode=="moving", a.plan["scene"].get("city"))
        np.savetxt(out/"transition.csv", np.c_[np.arange(len(files)),self.phase],
                   header="frame,reference_position",delimiter=",",comments="",fmt=["%d","%.8f"])
        np.savez(out/"reference_grade.npz", frames=frames, tables=self.tables, phase=self.phase)

    def apply(self, image, i):
        pos = self.phase[i]
        j = int(pos)
        t = pos-j
        table = np.rint(self.tables[j]*(1-t) + self.tables[min(j+1,len(self.tables)-1)]*t).astype(np.uint16)
        for c in range(3):
            image[:,:,c] = table[c,image[:,:,c]]
        return image
