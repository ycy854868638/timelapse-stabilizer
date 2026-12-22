"""Classify light patterns independently of camera motion and time JPG grades."""
import json
import sys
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
    stats = np.asarray(stats).reshape(-1,5)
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
    # Broad lights together with converging lower-frame edges (roads).
    roads = 0
    if lit >= 32 and np.median(ground)<125:
        lines = cv2.HoughLinesP(cv2.Canny(ground,50,130),1,np.pi/180,35,
                                minLineLength=65,maxLineGap=8)
        if lines is not None:
            segments = np.asarray(lines,dtype=np.float64).reshape(-1,4)
            dx,dy = (segments[:,2:]-segments[:,:2]).T
            slopes = dy.astype(float)*np.sign(dx)
            roads = min(np.sum(slopes>20),np.sum(slopes<-20))
    open_sky = np.mean((blur < 85) & flat)
    # Robust log luminance and warm/cool balance. Isolated stars, cars and the sun
    # contribute little to these statistics.
    small = cv2.resize(bgr, (80,45), interpolation=cv2.INTER_AREA).astype('f')
    luma = small @ np.float32([.0722,.7152,.2126])
    warm = np.log2((small[:,:,2]+12)/(small[:,:,0]+12))
    return np.array([stars, lit, np.median(sky), np.median(ground),
                     np.log2(np.median(luma[:20])+5), np.log2(np.median(luma[26:])+5),
                     np.median(warm[:20]), np.median(warm[26:]),
                     np.log2(np.percentile(luma[:23], 85)+5), lights.mean(), runs.sum(), open_sky, roads])


def classify(track, override="auto"):
    stars, lamps, sky, ground = track.T[:4]
    dark = sky < 80
    stellar = (stars >= 6) & dark & (track[:,11] > .37)
    urban = (lamps >= 26) & (ground < 125) & (track[:,10] > 350)
    if track.shape[1]>12:
        urban |= (lamps>=32) & (ground<125) & (track[:,12]>=2)
    required = max(2, int(np.ceil(.10*len(track))))
    # Repeated structured city lights outrank compact highlights in the sky.
    if np.sum(urban) >= max(2, int(np.ceil(.06*len(track)))) or np.median(track[:,10]) > 2600:
        route = "city"
    elif np.sum(stellar) >= required and np.median(stars[stellar]) >= 8:
        route = "stars"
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


def fit(base, target):
    """Estimate the marginal tone prior in SDR display space."""
    # Refuse mismatched frames even when their filenames happen to match.
    a = cv2.cvtColor(base,cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(target,cv2.COLOR_BGR2GRAY)
    if min(a.std(), b.std()) > .012 and np.corrcoef(a.ravel(),b.ravel())[0,1] < .55:
        raise ValueError("同名参考图与原片的明暗结构不符，请检查对应帧和裁切")
    # Marginal quantiles retain contrast in the tails even with slight misalignment.
    quantiles = np.r_[0,.002,.005,.01,.02,np.linspace(.04,.96,47),.98,.99,.995,.998,1]
    table = []
    for c in range(3):
        x,y = np.quantile(base[:,:,c],quantiles),np.quantile(target[:,:,c],quantiles)
        x,ids = np.unique(x,return_index=True)
        if len(x)<3:
            raise ValueError("参考原片有效色阶不足，无法可靠拟合")
        axis = np.linspace(0,1,65536)
        curve = np.interp(axis,x,y[ids])
        # Outside anchor support, fade toward identity at black and white.
        curve[axis<x[0]] = axis[axis<x[0]]*y[ids[0]]/max(x[0],1e-6)
        curve[axis>x[-1]] = 1-(1-axis[axis>x[-1]])*(1-y[ids[-1]])/max(1-x[-1],1e-6)
        table.append(curve.astype("f")*65535)
    return np.asarray(table)


def fit_cube(base,target,table,n=17,audit=None):
    """Fit smooth cross-channel residuals in display BGR using trilinear weights."""
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    axis = np.linspace(0,65535,n).round().astype(int)
    prior = np.stack(np.meshgrid(*(v[axis]/65535 for v in table),indexing="ij"),axis=-1)
    # Refine small framing offsets for training only. Exclude unsupported borders.
    gray = lambda x: cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)
    mask = np.ones(base.shape[:2],np.uint8)
    try:
        cc,M = cv2.findTransformECC(gray(base),gray(target),np.eye(2,3,dtype="f"),
                                    cv2.MOTION_AFFINE,(3,40,1e-5),None,5)
        h,w = mask.shape
        corners = np.float32([[0,0],[w,0],[0,h],[w,h]])
        if cc>.65 and np.max(np.abs(corners@M[:,:2].T+M[:,2]-corners))<.025*min(w,h):
            target = cv2.warpAffine(target,M,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            mask = cv2.warpAffine(mask,M,(w,h),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP)
    except cv2.error:
        pass
    valid = cv2.erode(mask,np.ones((3,3),np.uint8))>0
    x = np.clip(base[valid].astype(float),0,1)*(n-1)
    lo = np.minimum(x.astype(int),n-2)
    frac = x-lo
    indices,weights = [],[]
    for offset in np.ndindex(2,2,2):
        indices.append((lo+offset)@np.array([n*n,n,1]))
        weights.append(np.where(offset,frac,1-frac).prod(axis=1))
    A = sparse.csr_matrix((np.stack(weights,1).ravel(),np.stack(indices,1).ravel(),
                           np.arange(len(x)+1)*8),shape=(len(x),n**3))
    # Penalize neighboring residual differences; unobserved colors retain the prior.
    nodes = np.arange(n**3).reshape(n,n,n)
    left,right = [],[]
    for d in range(3):
        left.extend(np.take(nodes,range(n-1),axis=d).ravel())
        right.extend(np.take(nodes,range(1,n),axis=d).ravel())
    D = sparse.csr_matrix((np.tile([1.,-1.],len(left)),np.column_stack((left,right)).ravel(),
                           np.arange(len(left)+1)*2),shape=(len(left),n**3))
    penalty = 1.5*(D.T@D)+.35*sparse.eye(n**3)
    anchor = prior.reshape(-1,3)
    residual = target[valid]-A@anchor
    weights = np.ones(len(x))
    for _ in range(2):
        weighted = A.multiply(weights[:,None]).T.tocsr()
        delta = spsolve((weighted@A+penalty).tocsc(),weighted@residual)
        weights = np.minimum(1,.045/np.maximum(1e-7,np.linalg.norm(residual-A@delta,axis=1)))
    cube = (anchor+delta).reshape(prior.shape)
    if not np.isfinite(cube).all():
        raise ValueError("参考色彩拟合不稳定")
    cube = np.clip(cube,0,1)
    # Least squares can flatten contrast where many target colors share one input.
    # Re-anchor perceptual lightness quantiles without changing fitted Lab chroma.
    def light(colors):
        return cv2.cvtColor(np.ascontiguousarray(colors.reshape(-1,1,3),dtype="f"),
                            cv2.COLOR_BGR2Lab)[:,0,0]
    percent = [.001,.005,.01,.03,.08,.15,.25,.4,.5,.6,.75,.85,.92,.97,.99,.995,.999]
    actual = np.quantile(light(A@cube.reshape(-1,3)),percent)
    wanted = np.quantile(light(target[valid]),percent)
    knots,idx = np.unique(actual,return_index=True)
    lab = cv2.cvtColor(cube.reshape(n*n,n,3).astype("f"),cv2.COLOR_BGR2Lab)
    interior = (knots>0)&(knots<100)
    if interior.sum()>=3:
        lab[...,0] = np.interp(lab[...,0],np.r_[0,knots[interior],100],
                                np.r_[0,wanted[idx[interior]],100])
        cube = cv2.cvtColor(lab,cv2.COLOR_Lab2BGR).reshape(n,n,n,3)
    return refine_cube(base,target,valid,np.clip(cube,0,1).astype("f"),audit)


def refine_cube(base,target,valid,coarse,audit):
    """Refine supported midtones only. Reserve spatial blocks to choose correction gain."""
    from scipy.ndimage import gaussian_filter,map_coordinates,zoom
    cube = zoom(coarse,(33/len(coarse),)*3+(1,),order=1,prefilter=False)
    yy,xx = np.nonzero(valid)
    coords = base[valid].T.astype("f")*32
    truth = target[valid].astype("f")
    def sample(volume):
        return np.column_stack([map_coordinates(volume[...,c],coords,order=1,
                                mode="nearest",prefilter=False) for c in range(3)])
    start = sample(cube)
    residual = truth-start
    check = (xx//12+3*(yy//12))%7==0
    # Keep the low-resolution solution for highlights, shadows and sparse colors.
    mid = np.clip(4*start.mean(1)*(1-start.mean(1)),0,1)
    confidence = (~check)*mid**2*np.minimum(1,.055/np.maximum(1e-6,np.linalg.norm(residual,axis=1)))
    grid = np.clip(np.rint(coords),0,32).astype(int)
    ids = np.ravel_multi_index(tuple(grid),(33,33,33))
    def scatter(v):
        volume = np.bincount(ids,weights=confidence*v,minlength=33**3).reshape(33,33,33)
        return gaussian_filter(volume,.8)
    denom = scatter(1.)+3.
    correction = np.stack([scatter(residual[:,c])/denom for c in range(3)],axis=-1).astype("f")
    gain = 0.
    if check.sum()>=64:
        detail = sample(correction)[check]
        gain = float(np.clip(np.sum(detail*residual[check])/(np.sum(detail*detail)+1e-8),0,1))
    refined = np.clip(cube+gain*correction,0,1).astype("f")
    refined,tone = _shadow_fit(refined,truth,sample,check)
    refined,bias = _bias_fit(refined,truth,sample,check)
    if audit is not None:
        def rmse(d):
            return round(float(np.sqrt(np.mean(d**2))*255),4)
        audit.append(dict(rmse=rmse(truth-sample(refined)),coarse_rmse=rmse(residual),
                          unit="display BGR 0-255",gain=gain,pixels=len(ids),shadows=tone,bias=bias))
    return refined


def _bias_fit(cube,truth,sample,check):
    """Correct small systematic Lab offsets only when held-out pixels improve."""
    import cv2
    import numpy as np
    if check.sum()<256 or (~check).sum()<256:
        return cube,dict(status="small_sample")
    def lab(a):
        return cv2.cvtColor(np.ascontiguousarray(a.reshape(-1,1,3),dtype="f"),
                            cv2.COLOR_BGR2Lab)[:,0,:]
    pred,ref=lab(sample(cube)),lab(truth)
    delta=np.median((ref-pred)[~check],axis=0)
    delta=np.clip(delta,[-1.5,-1.5,-2.5],[1.5,1.5,2.5])
    def score(p):
        e=np.linalg.norm(p[check]-ref[check],axis=1)
        return float(np.median(e)),float(np.quantile(e,.9))
    baseline=best=score(pred)
    result,chosen=cube,0.
    grid=lab(cube).copy()
    fade=np.minimum(np.clip(grid[:,0]/8,0,1),np.clip((100-grid[:,0])/10,0,1))
    for gain in (.35,.7,1.):
        trial=grid.copy()
        trial+=fade[:,None]*delta[None,:]*gain
        bgr=cv2.cvtColor(trial[:,None,:],cv2.COLOR_Lab2BGR).reshape(cube.shape)
        bgr=np.clip(bgr,0,1).astype("f")
        quality=score(lab(sample(bgr)))
        if quality[0]<best[0] and quality[1]<=baseline[1]+.05:
            result,chosen,best=bgr,gain,quality
    return result,dict(gain=chosen,lab_offset=delta.tolist(),initial=baseline,final=best)


def _shadow_fit(cube,truth,sample,check):
    """Fit a bounded lightness change once per reference, never from playback frames."""
    if check.sum()<256 or (~check).sum()<256:
        return cube,{"status":"small_sample"}
    def lab(bgr):
        return cv2.cvtColor(np.ascontiguousarray(bgr.reshape(-1,1,3),dtype="f"),
                            cv2.COLOR_BGR2Lab)[:,0,:]
    ref = lab(truth)
    pred = lab(sample(cube))
    y,z = pred[~check,0],ref[~check,0]
    pivot = float(np.median(y))
    black = float(np.quantile(y,.01))
    gap = black-float(np.quantile(z,.01))
    ratio = float(np.std(y)/max(.01,float(np.std(z))))
    if pivot-black<4 or np.std(z)<3 or (gap<=.6 and ratio>=.975):
        return cube,{"status":"unchanged","std_ratio":ratio,"black_gap":gap}
    # A soft toe keeps digital black fixed. Keep highlights and chroma bounded.
    grid = lab(cube).copy()
    L = grid[:,0]
    stretch = min(.10,max(0.,.99/max(.1,ratio)-1))
    toe = np.clip((pivot-L)/(pivot-black),0,1)
    toe = toe*toe*(3-2*toe)
    extra = np.clip(gap-(pivot-black)*stretch,0.,3.5)
    delta = np.clip((L-pivot)*stretch-extra*toe,-4.,2.)
    delta *= np.minimum(np.clip(L/6,0,1),np.clip((100-L)/12,0,1))
    ref_check = ref[check]
    def score(out):
        p,t = out[:,0],ref_check[:,0]
        error = np.linalg.norm(out-ref_check,axis=1)
        tail = abs(float(np.quantile(p,.01)-np.quantile(t,.01)))
        contrast = abs(float(p.std()-t.std()))
        return tail+2*contrast,float(np.median(error)),float(np.quantile(error,.9))
    baseline = best = score(pred[check])
    result,chosen = cube,0.
    for gain in (.35,.65,1.):
        adjusted = grid.copy()
        adjusted[:,0] += delta*gain
        trial = cv2.cvtColor(adjusted[:,None,:],cv2.COLOR_Lab2BGR).reshape(cube.shape)
        trial = np.clip(trial,0,1)
        quality = score(lab(sample(trial)[check]))
        if (quality[0]<best[0] and quality[1]<=baseline[1]+.15 and
                quality[2]<=baseline[2]+.3):
            result,chosen,best = trial,gain,quality
    return result,dict(gain=chosen,std_ratio=ratio,black_gap=gap,
                       initial_score=baseline[0],final_score=best[0])


def apply_cube(image,cube):
    from scipy.ndimage import map_coordinates
    # Coordinates are copied before overwriting channels. Bound memory on 4K frames.
    for row in range(0,len(image),96):
        block = image[row:row+96]
        coords = block.transpose(2,0,1).astype("f")*((len(cube)-1)/65535)
        for c in range(3):
            values = map_coordinates(cube[...,c],coords,order=1,mode="nearest",prefilter=False)
            block[...,c] = np.rint(values*65535).astype(np.uint16)
    return image


def read_reference(path):
    from io import BytesIO
    from PIL import Image,ImageOps
    try:
        with Image.open(path) as original:
            embedded = original.info.get("icc_profile")
            tagged = "icc_profile" in original.info or any(
                kind=="APP2" and data.startswith(b"ICC_PROFILE")
                for kind,data in getattr(original,"applist",[]))
            img = ImageOps.exif_transpose(original)
            if tagged:
                if not embedded:
                    raise ValueError("ICC 数据缺失或分段损坏")
                from PIL import ImageCms
                profile = ImageCms.ImageCmsProfile(BytesIO(embedded))
                name = ImageCms.getProfileDescription(profile).strip() or "嵌入配置"
                rgb = ImageCms.profileToProfile(img,profile,ImageCms.createProfile("sRGB"),outputMode="RGB")
                print(f"参考图 ICC 已转换：{name} → sRGB（{path.name}）",file=sys.stderr)
            else:
                if img.mode not in ("RGB","L"):
                    raise ValueError("参考图缺少可用的 RGB 色彩配置")
                name = "未标记，假定 sRGB"
                print(f"参考图 ICC {name}（{path.name}）",file=sys.stderr)
                rgb = img.convert("RGB")
            return cv2.cvtColor(np.asarray(rgb),cv2.COLOR_RGB2BGR),name
    except Exception as exc:
        raise ValueError(f"参考图解码或 ICC 转换失败 {path.name}，{exc}") from exc


def reference_base(src,box,target,grade,i):
    h,w = src.shape[:2]
    x,y,u,v = np.rint(np.array(box)*[w,h,w,h]).astype(int)
    sample = cv2.resize(src[y:v,x:u],target.shape[1::-1],interpolation=cv2.INTER_AREA)
    return grade.apply(sample,i).astype("f")/65535


def reference_crop(src,ref):
    h,w = src.shape[:2]
    ratio = ref.shape[1]/ref.shape[0]
    if abs(ratio*h/w-1)>.25:
        raise ValueError("参考图与源片画幅比例差超过 25%")
    cw,ch = min(w,round(h*ratio)), min(h,round(w/ratio))
    if min(cw,ch)<16:
        raise ValueError("参考图匹配区域太小")
    size = (480,round(480/ratio))
    target = cv2.resize(ref,size,interpolation=cv2.INTER_AREA)
    def edges(g):
        g = cv2.GaussianBlur(g.astype("f"),(5,5),1)
        return cv2.magnitude(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1))
    # Search only the axis freed by aspect crop. Never warp an unrelated view.
    whole = cv2.resize(src,(round(w*480/cw),round(h*size[1]/ch)),interpolation=cv2.INTER_AREA)
    a = edges(np.sqrt(cv2.cvtColor(whole,cv2.COLOR_RGB2GRAY).astype("f")/65535))
    b = edges(cv2.cvtColor(target,cv2.COLOR_BGR2GRAY))
    if min(a.std(),b.std())<1e-5:
        raise ValueError("参考图或原片缺少可对齐的明暗结构")
    _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(a,b,cv2.TM_CCOEFF_NORMED))
    if not np.isfinite(score) or score<.20:
        raise ValueError("参考图与原片轮廓不一致，请核对机位和构图")
    left = min(w-cw,round(x*cw/480))
    top = min(h-ch,round(y*ch/size[1]))
    return [left/w,top/h,(left+cw)/w,(top+ch)/h],target.astype("f")/255


def style_cube(base,target):
    """Unpaired still: a bounded lightness/chroma cast, never a per-pixel regression."""
    def palette(img):
        lab = cv2.cvtColor(img.astype("f"),cv2.COLOR_BGR2Lab).reshape(-1,3)
        useful = lab[(lab[:,0]>12)&(lab[:,0]<90)]
        return np.median(useful if len(useful)>=64 else lab,axis=0)
    shift = np.clip((palette(target)-palette(base))*.25,[-4,-3,-3],[4,3,3])
    axis = np.linspace(0,1,33,dtype="f")
    grid = np.stack(np.meshgrid(axis,axis,axis,indexing="ij"),axis=-1)
    lab = cv2.cvtColor(grid.reshape(-1,33,3),cv2.COLOR_BGR2Lab)
    weight = np.sin(np.pi*lab[...,0]/100)**2
    lab += weight[...,None]*shift.astype("f")
    return cv2.cvtColor(lab,cv2.COLOR_Lab2BGR).reshape(grid.shape),shift.tolist()


class ReferenceGrade:
    def __init__(self, a, files, out):
        frames = sorted(a.matches)
        self.tables = []
        self.cubes = []
        self.detail_gains = []
        metrics = []
        for i in frames:
            src = files[i].linear()
            box,target = a.ref_samples[i]
            base = reference_base(src,box,target,a.grade,i)
            if a.ref_meta[i]["style_only"]:
                cube,shift = style_cube(base,target)
                self.tables.append(np.tile(np.arange(65536,dtype="f"),(3,1)))
                self.cubes.append(cube)
                metrics.append(dict(mode="style_only",lab_shift=shift))
                self.detail_gains.append(np.zeros(2,dtype="f"))
            else:
                self.tables.append(fit(base,target))
                self.cubes.append(fit_cube(base,target,self.tables[-1],audit=metrics))
                if __package__:
                    from .local_detail import fit_detail
                else:
                    from local_detail import fit_detail
                pred=apply_cube(np.rint(base*65535).astype("uint16"),self.cubes[-1])
                gain,detail=fit_detail(pred.astype("f")/65535,target)
                self.detail_gains.append(gain)
                metrics[-1]["local_detail"]=detail
            print(f"调色参考 {a.matches[i].name}，采样 {target.shape[0]*target.shape[1]} 像素",flush=True)
        self.phase = progress(*a.light_track, a.plan["scene"]["selected"], frames,
                              len(files), a.mode=="moving", a.plan["scene"].get("city"))
        np.savetxt(out/"transition.csv", np.c_[np.arange(len(files)),self.phase],
                   header="frame,reference_position",delimiter=",",comments="",fmt=["%d","%.8f"])
        np.savez_compressed(out/"reference_grade.npz",frames=frames,tables=self.tables,
                            phase=self.phase,cubes=self.cubes,detail_gains=self.detail_gains)
        meta = dict(model="trilinear-33",fit_metrics=metrics,domain="SDR display BGR",frames=frames,
                    file="reference_grade.npz",neutral_axis_bgr=[
                        np.round(cube[np.arange(33),np.arange(33),np.arange(33)].astype(float),5).tolist()
                        for cube in self.cubes])
        a.plan["grade"]["reference"] = meta
        (out/"look.json").write_text(json.dumps(dict(a.grade.config,_reference_audit=meta),
                                     ensure_ascii=False,indent=2),encoding="utf8")

    def apply(self, image, i):
        pos = self.phase[i]
        j = int(pos)
        t = pos-j
        cube = self.cubes[j]*(1-t) + self.cubes[min(j+1,len(self.cubes)-1)]*t
        if __package__:
            from .local_detail import apply_detail
        else:
            from local_detail import apply_detail
        gain=self.detail_gains[j]*(1-t)+self.detail_gains[min(j+1,len(self.detail_gains)-1)]*t
        return apply_detail(apply_cube(image,cube),gain)


GROUND_ERROR = "无法在星空素材上定位稳定区域，请指定有连续建筑或山脊的 --roi"


class GroundFrame:
    """Geometry-only proxy. Retain continuous contours, suppress point sources."""
    def __init__(self, source, reader):
        self.source, self.reader = source, reader

    def proxy(self, width=None):
        img = self.reader(self.source)
        h, w = img.shape[:2]
        pw = min(960,w)
        g = cv2.resize(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),
                       (pw,round(h*pw/w)),interpolation=cv2.INTER_AREA)
        clean = cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
        clean = cv2.GaussianBlur(clean,(5,5),1)
        edges = cv2.Canny(clean,8,22,L2gradient=True)
        _,labels,stats,_ = cv2.connectedComponentsWithStats(edges)
        x,y,bw,bh,size = stats.T
        keep = (size >= 40) & (bw >= 20) & (y+bh > len(g)*.35)
        keep[0] = False
        self.contour_count = int(keep.sum())
        mask = np.uint8(keep[labels])
        ys,xs = np.nonzero(mask)
        if len(xs)<80 or np.ptp(xs)<.18*pw:
            raise ValueError(GROUND_ERROR)
        # Feather support around real contours without introducing a hard ROI edge.
        support = cv2.GaussianBlur(cv2.dilate(mask,np.ones((19,19),np.uint8)).astype('f'),(0,0),4)
        detail = clean.astype('f') - cv2.GaussianBlur(clean,(0,0),5)
        view = np.clip(128+support*detail*5,0,255).astype('uint8')
        ow = width or w
        return cv2.cvtColor(cv2.resize(view,(ow,round(h*ow/w))),cv2.COLOR_GRAY2BGR)
